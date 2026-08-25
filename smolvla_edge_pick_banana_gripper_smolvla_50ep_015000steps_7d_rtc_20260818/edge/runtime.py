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

    def __init__(self, models_dir, provider="cuda", engines_dir=None, verbose=True):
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

        # Prefer prebuilt TRT engines (fastest) if provided and provider=trt.
        self.use_trt = (provider == "trt")
        if self.use_trt and engines_dir:
            self._load_trt(engines_dir)
        else:
            self._load_ort(provider)
        self._sup = self.rtc_support()
        if verbose:
            self._info()

    def _load_ort(self, provider):
        provs = self.ort.get_available_providers()
        if provider == "cuda" and "CUDAExecutionProvider" in provs:
            p = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}),
                 "CPUExecutionProvider"]
        elif provider == "tensorrt" and "TensorrtExecutionProvider" in provs:
            p = ["TensorrtExecutionProvider", "CPUExecutionProvider"]
        else:
            p = ["CPUExecutionProvider"]
            print(f"[runtime] {provider} unavailable ({provs}); falling back to CPU")
        self.sess_g1 = self.ort.InferenceSession(str(self.models_dir / "g1_prefix.onnx"),
                                                 self.sess_opts, providers=p)
        self.sess_g2 = self.ort.InferenceSession(str(self.models_dir / "g2_denoise.onnx"),
                                                 self.sess_opts, providers=p)

    def _load_trt(self, engines_dir):
        import tensorrt as trt
        import ctypes
        import onnxruntime as ort
        g1 = Path(engines_dir) / "g1.engine"
        g2 = Path(engines_dir) / "g2.engine"
        if not (g1.exists() and g2.exists()):
            raise FileNotFoundError(f"TRT engines missing in {engines_dir} (run build_engines.py)")
        # ORT TensorrtExecutionProvider pointed at our engines
        ep = ("TensorrtExecutionProvider", {
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(engines_dir),
        })
        self.sess_g1 = ort.InferenceSession(str(self.models_dir / "g1_prefix.onnx"),
                                            self.sess_opts, providers=[ep, "CPUExecutionProvider"])
        self.sess_g2 = ort.InferenceSession(str(self.models_dir / "g2_denoise.onnx"),
                                            self.sess_opts, providers=[ep, "CPUExecutionProvider"])

    # ---------------- inference core ----------------
    def encode_prefix(self, img_cam1, img_cam2, state):
        """img_cam1/2: [1,3,480,640] float32 [0,1]; state: [1,7] raw.
        Returns flat list of 33 arrays: kv_key_0..15, kv_val_0..15, prefix_pad_masks."""
        return self.sess_g1.run(None, {"img_cam1": img_cam1, "img_cam2": img_cam2, "state": state})

    # ---------------- RTC capability ----------------
    def g1_input_names(self):
        return [i.name for i in self.sess_g1.get_inputs()]

    def g2_input_names(self):
        return [i.name for i in self.sess_g2.get_inputs()]

    def rtc_support(self):
        """Which RTC inputs the LOADED ONNX models actually accept.

        Read from the real session signatures — never faked.  Cached at init."""
        try:
            from .rtc_compat import detect_rtc_support
        except ImportError:  # `python edge/runtime.py` (plain script)
            from rtc_compat import detect_rtc_support
        self._sup = detect_rtc_support(self.g2_input_names(), self.g1_input_names())
        return self._sup

    def denoise_step(self, x_t, t, kv, rtc_feed=None):
        """x_t [1,50,32], t scalar, kv flat (32 arrays) -> v_t [1,50,32].
        rtc_feed: extra G2 inputs (e.g. prev_chunk_left_over/prev_chunk_mask)
        forwarded verbatim.  When the model exposes RTC inputs but rtc_feed is
        empty (legacy plain-chunk / warmup path), feeds guidance-off values
        (zeroed mask) so a plain chunk results — exactly lerobot's very first
        inference with no previous chunk."""
        feed = {"x_t": x_t, "timestep": np.array([t], dtype=np.float32)}
        for l in range(self.N_LAYERS):
            feed[f"kv_key_{l}"] = kv[l]
            feed[f"kv_val_{l}"] = kv[self.N_LAYERS + l]
        if rtc_feed:
            feed.update(rtc_feed)
        elif self._rtc_required():
            feed.update(self._rtc_off_feed())
        return self.sess_g2.run(["v_t"], feed)[0]

    def _rtc_required(self) -> bool:
        return bool(self._sup.get("model_rtc"))

    def _rtc_off_feed(self) -> dict:
        """Guidance-off values for every RTC input the model exposes."""
        sup = self._sup
        feed = {}
        if sup.get("prev_chunk_left_over"):
            feed["prev_chunk_left_over"] = np.zeros(
                (1, self.CHUNK, self.MAX_ACTION_DIM), dtype=np.float32)
        if sup.get("prev_chunk_mask"):
            feed["prev_chunk_mask"] = np.zeros((1, self.CHUNK), dtype=np.float32)
        if sup.get("inference_delay"):
            feed["inference_delay"] = np.array([0], dtype=np.int64)
        if sup.get("guidance_weight"):
            feed["guidance_weight"] = np.array([0.0], dtype=np.float32)
        if sup.get("execution_horizon"):
            feed["execution_horizon"] = np.array([10], dtype=np.int64)
        return feed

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

    def compute_action_chunk_full(self, img_cam1, img_cam2, state, noise=None,
                                  inference_delay=0, prev_chunk_left_over=None,
                                  guidance_weight=None, execution_horizon=None):
        """RTC-aware chunk computation.

        Returns (normalized [50,32], raw [50,7]).  The normalized output is the
        RTC prefix source (``original_queue``): it lives in the same space the
        denoiser works in, so the next chunk's guidance can be conditioned on it.

        RTC inputs are forwarded to G2 ONLY if the loaded model exposes matching
        session inputs (see :meth:`rtc_support`).  A plain model ignores them; the
        shipped RTC model consumes ``prev_chunk_left_over`` + ``prev_chunk_mask``
        (mask all-zeros when there is no previous chunk => guidance off => plain
        chunk, identical to the first inference in lerobot).  The caller should
        still check ``rtc_support()["model_rtc"]`` before promising guidance.
        """
        img1 = self._frame(img_cam1)
        img2 = self._frame(img_cam2)
        state = np.asarray(state, dtype=np.float32).reshape(1, -1)[:, : self.ACTION_DIM]
        kv = self.encode_prefix(img1, img2, state)
        if noise is None:
            noise = np.random.randn(1, self.CHUNK, self.MAX_ACTION_DIM).astype(np.float32)
        x_t = np.asarray(noise, dtype=np.float32)

        sup = self._sup
        rtc_feed = {}
        if sup["model_rtc"]:
            p = np.asarray(prev_chunk_left_over, dtype=np.float32) \
                if prev_chunk_left_over is not None else None
            prefix_len = 0 if p is None else p.shape[0]
            padded = np.zeros((1, self.CHUNK, self.MAX_ACTION_DIM), dtype=np.float32)
            if p is not None:
                padded[0, : prefix_len, : p.shape[1]] = p
            rtc_feed["prev_chunk_left_over"] = padded
            if sup["inference_delay"]:
                rtc_feed["inference_delay"] = np.array([int(inference_delay)], dtype=np.int64)
            if sup["prev_chunk_mask"]:
                try:
                    from .rtc_compat import build_prefix_mask
                except ImportError:
                    from rtc_compat import build_prefix_mask
                mask = build_prefix_mask(prefix_len, inference_delay,
                                         execution_horizon or 10, self.CHUNK)
                rtc_feed["prev_chunk_mask"] = mask[None].astype(np.float32)
            if sup["guidance_weight"]:
                w = float(guidance_weight) if guidance_weight is not None else -1.0
                rtc_feed["guidance_weight"] = np.array([w], dtype=np.float32)
            if sup["execution_horizon"]:
                rtc_feed["execution_horizon"] = np.array(
                    [int(execution_horizon or 10)], dtype=np.int64)

        for i in range(self.NUM_STEPS):
            v_t = self.denoise_step(x_t, 1.0 + i * self.DT, kv, rtc_feed=rtc_feed)
            x_t = x_t + self.DT * v_t

        norm = x_t[0].copy()  # [50,32] normalized
        raw = norm[:, : self.ACTION_DIM] * self.action_std + self.action_mean
        return norm, raw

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
              f"steps={self.NUM_STEPS} action_dim={self.ACTION_DIM}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    _HERE = Path(__file__).resolve().parent.parent  # package root (edge/..)
    ap.add_argument("--models", default=str(_HERE / "onnx"))
    ap.add_argument("--provider", default="cuda", choices=["cuda", "tensorrt", "trt", "cpu"])
    ap.add_argument("--engines", default=None)
    ap.add_argument("--run", action="store_true", help="print one action chunk")
    args = ap.parse_args()
    rt = SmolVLARuntime(args.models, provider=args.provider, engines_dir=args.engines)
    ok = rt.self_test()
    if args.run and ok:
        img = np.random.rand(1, 3, 480, 640).astype(np.float32)
        st = np.random.rand(1, 7).astype(np.float32)
        act = rt.compute_action_chunk(img, img, st)
        print("[demo] action[0,:3] rad:", np.round(act[0, :3], 3).tolist(),
              " gripper[0]:", round(float(act[0, 6]), 3))
