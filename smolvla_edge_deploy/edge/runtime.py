#!/usr/bin/env python3
"""
SmolVLA edge runtime — pick_banana_gripper (7-dim actions incl. AG95 gripper).
Target: Linux on RTX 4060 laptop.  Python 3.10+, onnxruntime-gpu (or TRT engines).

Data flow per control tick:
  cam1/cam2  [1,3,480,640] float32 in [0,1]   (BGR->RGB, uint8->/255, HWC->CHW done here)
  state      [1,7] float32 raw (6 joint rad + gripper 1=closed/0=open)
    -> G1: KV cache (16 layers, each [1,241,5,64])           (run ONCE per tick)
    -> 10x G2: x_t += -0.1 * v_t,  t = 1.0 - 0.1*i           (denoise loop)
    -> unnormalize first 7 dims  ->  action_chunk [50,7]
  dispatch: first row of chunk to the robot; optionally re-infer every tick.

Preprocessing of images (resize_with_pad to 512, pad on top/left, *2-1) and state
normalization ((x-mean)/(std+1e-8), pad to 32) are BAKED into the G1 ONNX graph,
so only frame->[0,1] conversion happens here.

Self-test replays the exact inputs/weights validated on the training server
(stored in norm.npz) and asserts the chunk matches within tolerance -> proves the
ONNX/TRT runtime is faithful before first real use.
"""
import json
import os
import time
from pathlib import Path

import numpy as np


class SmolVLARuntime:
    N_LAYERS = 16
    PREFIX_LEN = 241
    KV_DIM = (5, 64)
    CHUNK = 50
    MAX_ACTION_DIM = 32
    ACTION_DIM = 7
    NUM_STEPS = 10
    DT = -1.0 / NUM_STEPS

    def __init__(
        self,
        models_dir,
        provider="cuda",
        engines_dir=None,
        trt_fp16=False,
        verbose=True,
    ):
        self.models_dir = Path(models_dir)
        self.cfg = json.loads((self.models_dir / "deploy_config.json").read_text())
        z = np.load(self.models_dir / "norm.npz")
        self.state_mean = z["state_mean"].astype(np.float32)     # [7]
        self.state_std = z["state_std"].astype(np.float32)
        self.action_mean = z["action_mean"].astype(np.float32)
        self.action_std = z["action_std"].astype(np.float32)
        self.ref = {k: z[k] for k in ("state_ref", "img1_ref", "img2_ref",
                                      "noise_ref", "ref_chunk")}

        import onnxruntime as ort
        self.ort = ort
        self.sess_opts = ort.SessionOptions()
        self.sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # TensorRT is supplied through ONNX Runtime's TensorRT EP.  The EP
        # creates and reuses its own compatible engine cache for these ONNX
        # graphs; raw TensorRT plan files are not passed to InferenceSession.
        self._load_ort(provider, engines_dir=engines_dir, trt_fp16=trt_fp16)
        self._rtc = self.rtc_support()
        if verbose:
            self._info()

    @staticmethod
    def default_trt_engine_cache_dir(models_dir, *, trt_fp16):
        """Return the precision-specific ORT TensorRT cache for one model."""
        precision = "fp16" if trt_fp16 else "fp32"
        return Path(models_dir) / "engines" / f"ort_trt_{precision}"

    def _load_ort(self, provider, *, engines_dir=None, trt_fp16=False):
        provs = self.ort.get_available_providers()
        if provider == "tensorrt":
            provider = "trt"
        if provider == "cuda" and "CUDAExecutionProvider" in provs:
            p = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}),
                 "CPUExecutionProvider"]
        elif provider == "trt" and "TensorrtExecutionProvider" in provs:
            cache_dir = Path(engines_dir) if engines_dir else self.default_trt_engine_cache_dir(
                self.models_dir, trt_fp16=trt_fp16
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.trt_engine_cache_dir = cache_dir
            p = [
                ("TensorrtExecutionProvider", {
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(cache_dir),
                    "trt_fp16_enable": bool(trt_fp16),
                }),
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}),
                "CPUExecutionProvider",
            ]
        else:
            p = ["CPUExecutionProvider"]
            print(f"[runtime] {provider} unavailable ({provs}); falling back to CPU")
        self.sess_g1 = self.ort.InferenceSession(str(self.models_dir / "g1_prefix.onnx"),
                                                 self.sess_opts, providers=p)
        self.sess_g2 = self.ort.InferenceSession(str(self.models_dir / "g2_denoise.onnx"),
                                                 self.sess_opts, providers=p)

    def require_provider(self, provider_name):
        """Fail closed unless both ONNX graphs selected the requested provider."""
        for graph_name, session in (("G1", self.sess_g1), ("G2", self.sess_g2)):
            actual = session.get_providers()
            if provider_name not in actual:
                raise RuntimeError(
                    f"required provider {provider_name} was not selected for "
                    f"{graph_name}; got {actual}"
                )

    def g1_input_names(self):
        return [item.name for item in self.sess_g1.get_inputs()]

    def g2_input_names(self):
        return [item.name for item in self.sess_g2.get_inputs()]

    def rtc_support(self):
        from .rtc_compat import detect_rtc_support
        return detect_rtc_support(self.g2_input_names(), self.g1_input_names())

    # ---------------- inference core ----------------
    def encode_prefix(self, img_cam1, img_cam2, state):
        """img_cam1/2: [1,3,480,640] float32 [0,1]; state: [1,7] raw.
        Returns flat list of 33 arrays: kv_key_0..15, kv_val_0..15, prefix_pad_masks."""
        return self.sess_g1.run(None, {"img_cam1": img_cam1, "img_cam2": img_cam2, "state": state})

    def denoise_step(self, x_t, t, kv, rtc_feed=None):
        """x_t [1,50,32], t scalar, kv flat (32 arrays) -> v_t [1,50,32]."""
        feed = {"x_t": x_t, "timestep": np.array([t], dtype=np.float32)}
        for l in range(self.N_LAYERS):
            feed[f"kv_key_{l}"] = kv[l]
            feed[f"kv_val_{l}"] = kv[self.N_LAYERS + l]
        if rtc_feed:
            feed.update(rtc_feed)
        elif self._rtc.get("model_rtc"):
            feed["prev_chunk_left_over"] = np.zeros(
                (1, self.CHUNK, self.MAX_ACTION_DIM), dtype=np.float32)
            feed["prev_chunk_mask"] = np.zeros((1, self.CHUNK), dtype=np.float32)
        return self.sess_g2.run(["v_t"], feed)[0]

    def compute_action_chunk(self, img_cam1, img_cam2, state, noise=None):
        """Full chunk [50,7] in RAW units (joint rad + gripper [0,1], 1=closed).
        noise: optional [1,50,32] standard-normal; if None, drawn fresh each call."""
        img1 = self._frame(img_cam1)
        img2 = self._frame(img_cam2)
        state = np.asarray(state, dtype=np.float32).reshape(1, -1)[:, : self.ACTION_DIM]
        kv = self.encode_prefix(img1, img2, state)
        if noise is None:
            noise = np.random.randn(1, self.CHUNK, self.MAX_ACTION_DIM).astype(np.float32)
        x_t = np.asarray(noise, dtype=np.float32)
        for i in range(self.NUM_STEPS):
            v_t = self.denoise_step(x_t, 1.0 + i * self.DT, kv)
            x_t = x_t + self.DT * v_t
        return x_t[0, :, : self.ACTION_DIM] * self.action_std + self.action_mean

    def compute_action_chunk_full(
        self, img_cam1, img_cam2, state, noise=None, *,
        prev_chunk_left_over=None, inference_delay=0,
        guidance_weight=None, execution_horizon=10,
    ):
        """Return normalized [50,32] and raw [50,7] actions.

        RTC inputs are supplied only when the loaded ONNX graph advertises the
        required pair.  Legacy models therefore keep their original behavior.
        """
        img1 = self._frame(img_cam1)
        img2 = self._frame(img_cam2)
        state = np.asarray(state, dtype=np.float32).reshape(1, -1)[:, : self.ACTION_DIM]
        kv = self.encode_prefix(img1, img2, state)
        if noise is None:
            noise = np.random.randn(1, self.CHUNK, self.MAX_ACTION_DIM).astype(np.float32)
        x_t = np.asarray(noise, dtype=np.float32)
        rtc_feed = {}
        if self._rtc.get("model_rtc"):
            prefix = None if prev_chunk_left_over is None else np.asarray(
                prev_chunk_left_over, dtype=np.float32)
            padded = np.zeros((1, self.CHUNK, self.MAX_ACTION_DIM), dtype=np.float32)
            prefix_len = 0 if prefix is None else min(len(prefix), self.CHUNK)
            if prefix_len:
                padded[0, :prefix_len, :min(prefix.shape[1], self.MAX_ACTION_DIM)] = \
                    prefix[:prefix_len, :self.MAX_ACTION_DIM]
            from .rtc_compat import build_prefix_mask
            rtc_feed["prev_chunk_left_over"] = padded
            rtc_feed["prev_chunk_mask"] = build_prefix_mask(
                prefix_len, inference_delay, execution_horizon, self.CHUNK
            )[None]
            if self._rtc.get("inference_delay"):
                rtc_feed["inference_delay"] = np.array([inference_delay], dtype=np.int64)
            if self._rtc.get("guidance_weight"):
                rtc_feed["guidance_weight"] = np.array(
                    [10.0 if guidance_weight is None else guidance_weight], dtype=np.float32
                )
            if self._rtc.get("execution_horizon"):
                rtc_feed["execution_horizon"] = np.array(
                    [execution_horizon], dtype=np.int64
                )
        for i in range(self.NUM_STEPS):
            v_t = self.denoise_step(x_t, 1.0 + i * self.DT, kv, rtc_feed)
            x_t = x_t + self.DT * v_t
        normalized = x_t[0].copy()
        raw = normalized[:, :self.ACTION_DIM] * self.action_std + self.action_mean
        return normalized, raw

    def _frame(self, img):
        """Raw camera frame -> [1,3,480,640] float32 [0,1].
        Accepts HWC uint8 (BGR or RGB per cfg) or [B,C,H,W] float/uint8."""
        cfg = self.cfg
        arr = np.asarray(img)
        if arr.ndim == 3:                      # HWC
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32) / 255.0
            if cfg.get("camera_bgr", False):
                arr = arr[:, :, ::-1].copy()   # BGR->RGB
            arr = np.transpose(arr, (2, 0, 1))  # -> CHW
            arr = arr[None]                     # -> [1,3,H,W]
        elif arr.ndim == 4:                    # already [B,C,H,W]
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32) / 255.0
        else:
            raise ValueError(f"bad frame rank {arr.ndim} (want 3=HWC or 4=BCWH)")
        return arr.astype(np.float32)

    # ---------------- warmup / self-test ----------------
    def warmup(self):
        """Warm both graphs (allocation + kernel select) and time one full inference."""
        img = np.zeros((1, 3, 480, 640), dtype=np.float32)
        st = np.zeros((1, 7), dtype=np.float32)
        for _ in range(2):
            self.encode_prefix(img, img, st)
        kv = self.encode_prefix(img, img, st)
        x_t = np.random.randn(1, self.CHUNK, self.MAX_ACTION_DIM).astype(np.float32)
        for i in range(self.NUM_STEPS):
            self.denoise_step(x_t, 1.0 + i * self.DT, kv)
        print("[runtime] warmup done")

    def self_test(self, tol=2e-2):
        """Replay server-validated inputs; assert chunk matches reference.
        tol generous: CUDA EP / TRT may use TF32/FP16. Server-validated CPU fp32 tol ~3e-5."""
        self.warmup()
        t0 = time.perf_counter()
        chunk = self.compute_action_chunk(self.ref["img1_ref"], self.ref["img2_ref"],
                                          self.ref["state_ref"], noise=self.ref["noise_ref"])
        elapsed = time.perf_counter() - t0
        # ref_chunk is in normalized space; unnormalize before comparing
        ref = self.ref["ref_chunk"][0, :, : self.ACTION_DIM]
        ref = ref * self.action_std + self.action_mean
        err = float(np.abs(chunk - ref).max())
        print(f"[runtime] self_test: one chunk in {elapsed*1000:.0f} ms, "
              f"max|chunk-ref| = {err:.2e} (tol {tol})")
        if err > tol:
            print("[runtime] WARNING: self_test exceeded tolerance — check precision mode")
            return False
        print("[runtime] self_test PASS")
        return True

    def _info(self):
        provs = getattr(self.sess_g1, "get_providers", lambda: [])()
        print(f"[runtime] G1 providers: {provs}")
        print(f"[runtime] task: {self.cfg.get('task')} | chunk={self.CHUNK} "
              f"steps={self.NUM_STEPS} action_dim={self.ACTION_DIM} "
              f"model_mode={'rtc' if self._rtc.get('model_rtc') else 'legacy'}")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    _HERE = Path(__file__).resolve().parent.parent  # package root (edge/..)
    ap.add_argument("--models", default=None)
    ap.add_argument("--config", default=None,
                    help="YAML containing models: <onnx directory>")
    ap.add_argument("--provider", default=None, choices=["cuda", "tensorrt", "trt", "cpu"])
    ap.add_argument("--engines", default=None)
    precision_group = ap.add_mutually_exclusive_group()
    precision_group.add_argument("--trt-fp16", action="store_true", dest="trt_fp16")
    precision_group.add_argument("--trt-fp32", action="store_false", dest="trt_fp16")
    ap.set_defaults(trt_fp16=None)
    ap.add_argument("--run", action="store_true", help="print one action chunk")
    args = ap.parse_args(argv)
    models = args.models
    config = {}
    if args.config is not None:
        import yaml
        config_path = Path(args.config).resolve()
        config = yaml.safe_load(config_path.read_text()) or {}
        if models is None:
            models = config.get("models")
            if models and not Path(models).is_absolute():
                models = str((config_path.parent / models).resolve())
    inference_config = config.get("inference", {})
    if not isinstance(inference_config, dict):
        raise ValueError("config inference must be a mapping")
    provider = args.provider or str(inference_config.get("provider", "cuda")).lower()
    if provider == "tensorrt":
        provider = "trt"
    engines_dir = args.engines
    if engines_dir is None:
        engines_dir = inference_config.get("trt_engine_cache_dir")
    trt_fp16 = (
        bool(inference_config.get("trt_fp16", False))
        if args.trt_fp16 is None else args.trt_fp16
    )
    if models is None:
        models = str(_HERE / "onnx")
    env = {}
    if args.config is not None:
        env = config.get("environment", {})
    from .environment import cuda_child_environment, temporary_environment
    child_base = dict(os.environ)
    child_base.update({str(k): os.path.expandvars(str(v)) for k, v in env.items()})
    with temporary_environment(cuda_child_environment(child_base)):
        rt = SmolVLARuntime(
            models, provider=provider, engines_dir=engines_dir, trt_fp16=trt_fp16
        )
        if provider == "cuda":
            rt.require_provider("CUDAExecutionProvider")
        elif provider == "trt":
            rt.require_provider("TensorrtExecutionProvider")
        ok = rt.self_test()
    if args.run and ok:
        img = np.random.rand(1, 3, 480, 640).astype(np.float32)
        st = np.random.rand(1, 7).astype(np.float32)
        act = rt.compute_action_chunk(img, img, st)
        print("[demo] action[0,:3] rad:", np.round(act[0, :3], 3).tolist(),
              " gripper[0]:", round(float(act[0, 6]), 3))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
