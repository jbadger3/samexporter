import importlib.util
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from samexporter import sam2_onnx

spec = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).resolve().parents[1] / "benchmark.py"
)
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = benchmark
spec.loader.exec_module(benchmark)


@pytest.fixture
def benchmark_inputs(tmp_path):
    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    image = tensor("image", [1, 3, 8, 8])
    features = ["high_res_feats_0", "high_res_feats_1", "image_embed"]
    encoder = helper.make_graph(
        [helper.make_node("Identity", ["image"], [name]) for name in features],
        "encoder",
        [image],
        [tensor(name, [1, 3, 8, 8]) for name in features],
    )
    decoder = helper.make_graph(
        [
            helper.make_node("Identity", ["image_embed"], ["masks"]),
            helper.make_node(
                "ReduceMean", ["image_embed"], ["scores"], axes=[2, 3], keepdims=0
            ),
        ],
        "decoder",
        [
            tensor("image_embed", [1, 3, 8, 8]),
            tensor("high_res_feats_0", [1, 3, 8, 8]),
            tensor("high_res_feats_1", [1, 3, 8, 8]),
            tensor("point_coords", [1, "num_points", 2]),
            tensor("point_labels", [1, "num_points"]),
            tensor("mask_input", [1, 1, 2, 2]),
            tensor("has_mask_input", [1]),
        ],
        [tensor("masks", [1, 3, 8, 8]), tensor("scores", [1, 3])],
    )
    paths = []
    for name, graph in (("encoder", encoder), ("decoder", decoder)):
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        path = tmp_path / f"{name}.onnx"
        onnx.save(model, path)
        paths.append(path)
    image_path = tmp_path / "image.png"
    assert cv2.imwrite(str(image_path), np.full((10, 20, 3), 128, dtype=np.uint8))
    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps([{"type": "point", "data": [3, 4], "label": 1}]))
    return [
        "--model",
        "sam2_hiera_tiny",
        "--encoder",
        str(paths[0]),
        "--decoder",
        str(paths[1]),
        "--case",
        str(image_path),
        str(prompt),
        "--warmups",
        "0",
        "--repetitions",
        "1",
    ]


def test_cpu_benchmark_records_results_and_correctness(tmp_path, benchmark_inputs):
    output = tmp_path / "result.json"
    assert (
        benchmark.main(benchmark_inputs + ["--compare-cpu", "--output", str(output)])
        == 0
    )
    result = json.loads(output.read_text())
    assert result["status"] == "ok"
    assert result["models"]["decoder"]["inputs"][3]["shape"] == [1, "num_points", 2]
    assert result["executed_nodes_by_provider"]["encoder"]["CPUExecutionProvider"] > 0
    assert result["cases"][0]["correctness"]["cpu"]["passed"]
    assert len(result["cases"][0]["warm_ms"]["round_trip_ms"]["samples"]) == 1
    assert result["cases"][0]["first_ms"]["decoder_ms"] >= 0


def test_missing_provider_records_error_without_silent_fallback(
    tmp_path, benchmark_inputs, monkeypatch
):
    monkeypatch.setattr(
        benchmark.ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    output = tmp_path / "error.json"
    code = benchmark.main(
        benchmark_inputs + ["--decoder-device", "coreml", "--output", str(output)]
    )
    result = json.loads(output.read_text())
    assert code == 1
    assert result["status"] == "error"
    assert "requires CoreMLExecutionProvider" in result["error"]


def test_accelerator_with_no_executed_nodes_is_not_success(
    tmp_path, benchmark_inputs, monkeypatch
):
    monkeypatch.setitem(benchmark.EXECUTION_PROVIDERS, "coreml", "CPUExecutionProvider")
    monkeypatch.setattr(
        sam2_onnx, "resolve_providers", lambda *args: ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(
        benchmark,
        "profile_counts",
        lambda *args: {"encoder": {"CPUExecutionProvider": 1}, "decoder": {"other": 1}},
    )
    output = tmp_path / "fallback.json"
    code = benchmark.main(
        benchmark_inputs + ["--decoder-device", "coreml", "--output", str(output)]
    )
    result = json.loads(output.read_text())
    assert code == 1
    assert result["status"] == "fallback"
    assert "decoder" in result["placement_error"]


def test_repeated_decoder_preparation_does_not_mutate_prompt(benchmark_inputs):
    args = benchmark.parse_args(benchmark_inputs + ["--no-profile"])
    case = benchmark.load_cases(args.case)[0]
    runner = benchmark.Runner(
        args.encoder, args.decoder, {"encoder": "cpu", "decoder": "cpu"}, args
    )
    _, features, _ = runner.run(case)
    first = runner.decoder_inputs(case, features)
    second = runner.decoder_inputs(case, features)
    np.testing.assert_array_equal(first["point_coords"], second["point_coords"])
    assert case.prompt[0]["data"] == [3, 4]


def test_comparison_checks_selected_mask_and_empty_union():
    args = benchmark.parse_args(["--model", "sam2_hiera_tiny"])
    features = [np.zeros((1, 1), dtype=np.float32) for _ in range(3)]
    masks = np.full((1, 3, 2, 2), -1, dtype=np.float32)
    scores = np.array([[0.5, 0.1, 0.2]], dtype=np.float32)
    comparison = benchmark.compare_outputs(
        features, [masks, scores], features, [masks, scores], args
    )
    assert comparison["passed"]
    assert comparison["mask_iou"] == 1.0
    other_scores = np.array([[0.1, 0.5, 0.2]], dtype=np.float32)
    comparison = benchmark.compare_outputs(
        features, [masks, scores], features, [masks, other_scores], args
    )
    assert not comparison["passed"]
    assert comparison["reference_mask_index"] != comparison["mask_index"]


def test_comparison_accepts_score_ties_and_compares_tied_mask():
    args = benchmark.parse_args(["--model", "sam2_hiera_tiny"])
    features = [np.zeros((1, 1), dtype=np.float32) for _ in range(3)]
    masks = np.full((1, 3, 2, 2), -1, dtype=np.float32)
    masks[0, 1] = 1
    scores = np.zeros((1, 3), dtype=np.float32)
    tied_scores = np.array([[0.0, 2e-9, 0.0]], dtype=np.float32)
    comparison = benchmark.compare_outputs(
        features, [masks, scores], features, [masks, tied_scores], args
    )
    assert comparison["score_tie"]
    assert comparison["mask_iou"] == 1.0
    assert comparison["passed"]


def test_compare_cpu_uses_reference_models(tmp_path, benchmark_inputs):
    decoder = Path(benchmark_inputs[benchmark_inputs.index("--decoder") + 1])
    model = onnx.load(decoder)
    model.graph.node[0].op_type = "Neg"
    reference = tmp_path / "reference_decoder.onnx"
    onnx.save(model, reference)
    output = tmp_path / "result.json"
    arguments = ["--compare-cpu", "--reference-decoder", str(reference)]

    assert benchmark.main(benchmark_inputs + arguments + ["--output", str(output)])

    result = json.loads(output.read_text())
    assert result["status"] == "incorrect"
    assert result["reference_models"]["decoder"]["path"] == str(reference.resolve())
    assert not result["cases"][0]["correctness"]["cpu"]["mask_logits"]["allclose"]


def test_coreml_options_and_reference_arguments():
    args = benchmark.parse_args(
        [
            "--model",
            "sam2_hiera_tiny",
            "--coreml-option",
            "ModelCacheDirectory=/tmp/cache",
            "--coreml-option",
            "SpecializationStrategy=FastPrediction",
        ]
    )
    assert benchmark.coreml_options(args) == {
        "ModelFormat": "MLProgram",
        "MLComputeUnits": "CPUAndGPU",
        "ModelCacheDirectory": "/tmp/cache",
        "SpecializationStrategy": "FastPrediction",
    }
    for arguments in (
        ["--coreml-option", "ModelCacheDirectory"],
        ["--reference-encoder", "encoder.onnx"],
    ):
        with pytest.raises(SystemExit):
            benchmark.parse_args(["--model", "sam2_hiera_tiny", *arguments])


def test_capture_stderr_records_info_but_reemits_only_other_lines(capfd):
    info = "[I:onnxruntime:, x.cc:1 GetCapability] number of partitions\n"
    warning = "[W:onnxruntime:, x.cc:2 Merge] warning\n"
    with benchmark.capture_stderr() as log:
        os.write(2, (info + warning).encode())
    assert log["text"] == info + warning
    assert capfd.readouterr().err == warning
