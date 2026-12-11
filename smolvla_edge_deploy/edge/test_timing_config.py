from pathlib import Path

from smolvla_edge_deploy.edge.autonomy import load_run_config


def test_default_timing_preserves_50hz_inference():
    assert load_run_config(None)["execution_points"] == 1


def test_yaml_two_hz_derives_25_points(tmp_path):
    path = Path(tmp_path) / "timing.yaml"
    path.write_text("timing:\n  control_hz: 50\n  inference_hz: 2\n")
    config = load_run_config(path)
    assert config["execution_points"] == 25
    assert config["inference_hz"] == 2.0


def test_yaml_can_select_models(tmp_path):
    path = Path(tmp_path) / "timing.yaml"
    path.write_text("models: models/rtc/onnx\ntiming:\n  inference_hz: 2\n")
    assert load_run_config(path)["models"] == "models/rtc/onnx"


def test_yaml_loads_environment_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CUDA_ROOT", "/opt/cuda")
    path = Path(tmp_path) / "timing.yaml"
    path.write_text("environment:\n  LD_LIBRARY_PATH: ${TEST_CUDA_ROOT}/lib\n")
    assert load_run_config(path)["environment"] == {"LD_LIBRARY_PATH": "/opt/cuda/lib"}


def test_yaml_loads_trt_runtime_options(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_ROOT", "/models/fixed_task/onnx")
    path = Path(tmp_path) / "timing.yaml"
    path.write_text(
        "inference:\n"
        "  provider: trt\n"
        "  trt_fp16: true\n"
        "  trt_engine_cache_dir: ${MODEL_ROOT}/engines/ort_trt_fp16\n"
    )
    config = load_run_config(path)
    assert config["runtime_provider"] == "trt"
    assert config["trt_fp16"] is True
    assert config["trt_engine_cache_dir"] == (
        "/models/fixed_task/onnx/engines/ort_trt_fp16"
    )


def test_yaml_rejects_inconsistent_frequency_and_points(tmp_path):
    path = Path(tmp_path) / "timing.yaml"
    path.write_text("inference_hz: 2\nexecution_points: 10\n")
    try:
        load_run_config(path)
    except ValueError as exc:
        assert "disagree" in str(exc)
    else:
        raise AssertionError("inconsistent timing config must be rejected")
