import subprocess
import sys
from pathlib import Path

import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper

from samexporter import sam2_onnx

ROOT = Path(__file__).resolve().parents[1]
CPU = "CPUExecutionProvider"
COREML = "CoreMLExecutionProvider"


class FakeSession:
    def __init__(self, path, providers, active=None, **kwargs):
        self.path = path
        self.providers = providers
        self.kwargs = kwargs
        self.active = active or [
            provider[0] if isinstance(provider, tuple) else provider
            for provider in providers
        ]

    def get_providers(self):
        return self.active

    def get_inputs(self):
        value = type("Value", (), {"name": "image", "shape": [1, 3, 1024, 1024]})
        return [value]

    def get_outputs(self):
        return []


@pytest.fixture
def sessions(monkeypatch):
    created = []

    def create(path, providers, **kwargs):
        session = FakeSession(path, providers, **kwargs)
        created.append(session)
        return session

    monkeypatch.setattr(
        sam2_onnx.onnxruntime, "get_available_providers", lambda: [COREML, CPU]
    )
    monkeypatch.setattr(sam2_onnx.onnxruntime, "InferenceSession", create)
    return created


def test_default_keeps_all_available_providers_and_runtime_fallback(sessions):
    sam2_onnx.create_session("model.onnx")
    assert sessions[0].providers == [COREML, CPU]
    assert sessions[0].kwargs == {}


def test_explicit_devices_disable_session_fallback(sessions):
    options = {
        "ModelFormat": "NeuralNetwork",
        "MLComputeUnits": "CPUAndGPU",
        "ModelCacheDirectory": "/tmp/coreml-cache",
    }
    sam2_onnx.create_session("cpu.onnx", "cpu")
    sam2_onnx.create_session("coreml.onnx", "coreml", options)
    assert sessions[0].providers == [CPU]
    assert sessions[1].providers == [(COREML, options), CPU]
    assert all(session.kwargs["enable_fallback"] == 0 for session in sessions)


def test_components_are_placed_independently(sessions):
    options = {"ModelFormat": "NeuralNetwork"}
    sam2_onnx.SegmentAnything2ONNX(
        "encoder.onnx",
        "decoder.onnx",
        encoder_device="cpu",
        decoder_device="coreml",
        decoder_coreml_options=options,
    )
    assert [(s.path, s.providers) for s in sessions] == [
        ("encoder.onnx", [CPU]),
        (
            "decoder.onnx",
            [
                (
                    COREML,
                    {"ModelFormat": "NeuralNetwork", "MLComputeUnits": "CPUAndGPU"},
                ),
                CPU,
            ],
        ),
    ]


def test_default_placement_uses_coreml_encoder_and_cpu_decoder(sessions):
    sam2_onnx.SegmentAnything2ONNX("encoder.onnx", "decoder.onnx")
    assert [(s.providers, s.kwargs) for s in sessions] == [
        ([(COREML, sam2_onnx.DEFAULT_COREML_OPTIONS), CPU], {"enable_fallback": 0}),
        ([CPU], {"enable_fallback": 0}),
    ]


def test_default_placement_without_coreml_keeps_all_providers(monkeypatch, sessions):
    monkeypatch.setattr(
        sam2_onnx.onnxruntime, "get_available_providers", lambda: ["CUDA", CPU]
    )
    sam2_onnx.SegmentAnything2ONNX("encoder.onnx", "decoder.onnx")
    assert [(s.providers, s.kwargs) for s in sessions] == [(["CUDA", CPU], {})] * 2


@pytest.mark.parametrize(
    ("device", "options", "error", "message"),
    [
        ("cuda", None, RuntimeError, "requires CUDAExecutionProvider"),
        ("gpu", None, ValueError, "Unknown device"),
        ("cpu", {"ModelFormat": "MLProgram"}, ValueError, "require device='coreml'"),
        (None, {"ModelFormat": "MLProgram"}, ValueError, "require device='coreml'"),
        ("coreml", {"ModelFormat": "Bad"}, ValueError, "Invalid CoreML"),
        ("coreml", {"Unknown": "x"}, ValueError, "Unsupported CoreML option"),
        ("coreml", {"ModelCacheDirectory": ""}, ValueError, "non-empty string"),
    ],
)
def test_invalid_requests_fail_before_session_creation(
    sessions, device, options, error, message
):
    with pytest.raises(error, match=message):
        sam2_onnx.create_session("model.onnx", device, options)
    assert sessions == []


def test_inactive_requested_provider_is_an_error(monkeypatch, sessions):
    monkeypatch.setattr(
        sam2_onnx.onnxruntime,
        "InferenceSession",
        lambda path, providers, **kwargs: FakeSession(path, providers, [CPU]),
    )
    with pytest.raises(RuntimeError, match="is not active"):
        sam2_onnx.create_session("model.onnx", "coreml")


@pytest.mark.parametrize(
    "arguments",
    [
        ["--sam_variant", "sam", "--encoder_device", "cpu"],
        ["--sam_variant", "sam2", "--coreml_model_format", "MLProgram"],
    ],
)
def test_inference_cli_rejects_invalid_placement(arguments):
    result = subprocess.run(
        [sys.executable, "-m", "samexporter.inference", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "error:" in result.stderr


@pytest.mark.skipif(
    COREML not in onnxruntime.get_available_providers(),
    reason="requires CoreMLExecutionProvider",
)
def test_real_coreml_session_is_active(tmp_path):
    value = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "relu",
        [value],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = tmp_path / "relu.onnx"
    onnx.save(model, path)
    session = sam2_onnx.create_session(
        str(path), "coreml", {"ModelFormat": "NeuralNetwork"}
    )
    assert session.get_providers()[0] == COREML
