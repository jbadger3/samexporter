#!/usr/bin/env python3
"""Benchmark SAM2 ONNX exports and optionally compare them with CPU or PyTorch."""

import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from samexporter.sam2_onnx import (
    COREML_OPTION_VALUES,
    EXECUTION_PROVIDERS,
    SAM2ImageDecoder,
    SAM2ImageEncoder,
    prompt_to_points,
)

ROOT = Path(__file__).resolve().parent
MODELS = tuple(
    f"{generation}_hiera_{size}"
    for generation in ("sam2", "sam2.1")
    for size in ("tiny", "small", "base_plus", "large")
)
COREML_CAPABILITY = re.compile(
    r"number of partitions supported by CoreML: (\d+) "
    r"number of nodes in the graph: (\d+) "
    r"number of nodes supported by CoreML: (\d+)"
)
DECODER_INPUTS = (
    "image_embed",
    "high_res_feats_0",
    "high_res_feats_1",
    "point_coords",
    "point_labels",
    "mask_input",
    "has_mask_input",
)


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative_float(value):
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return number


def key_value(value):
    key, separator, option = value.partition("=")
    if not separator or not key or not option:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {value!r}")
    return key, option


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--encoder", type=Path, help="Override the encoder ONNX path")
    parser.add_argument("--decoder", type=Path, help="Override the decoder ONNX path")
    parser.add_argument(
        "--checkpoint", type=Path, help="Override the PyTorch checkpoint"
    )
    parser.add_argument("--backend", choices=EXECUTION_PROVIDERS, default="cpu")
    parser.add_argument("--encoder-device", choices=EXECUTION_PROVIDERS)
    parser.add_argument("--decoder-device", choices=EXECUTION_PROVIDERS)
    parser.add_argument(
        "--coreml-format",
        choices=COREML_OPTION_VALUES["ModelFormat"],
        default="MLProgram",
    )
    parser.add_argument(
        "--coreml-compute-units",
        choices=COREML_OPTION_VALUES["MLComputeUnits"],
        default="CPUAndGPU",
    )
    parser.add_argument(
        "--coreml-option",
        action="append",
        type=key_value,
        default=[],
        metavar="KEY=VALUE",
        help="Additional CoreML provider option; may be repeated",
    )
    parser.add_argument(
        "--case",
        action="append",
        nargs=2,
        metavar=("IMAGE", "PROMPT_JSON"),
        help="Image and prompt pair; repeat for multiple cases",
    )
    parser.add_argument("--warmups", type=nonnegative_int, default=1)
    parser.add_argument("--repetitions", type=positive_int, default=3)
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--compare-cpu", action="store_true")
    parser.add_argument(
        "--reference-encoder",
        type=Path,
        help="Encoder for --compare-cpu (default: the benchmarked encoder)",
    )
    parser.add_argument(
        "--reference-decoder",
        type=Path,
        help="Decoder for --compare-cpu (default: the benchmarked decoder)",
    )
    parser.add_argument("--compare-pytorch", action="store_true")
    parser.add_argument("--rtol", type=nonnegative_float, default=1e-3)
    parser.add_argument("--atol", type=nonnegative_float, default=1e-3)
    parser.add_argument("--min-mask-iou", type=nonnegative_float, default=0.99)
    parser.add_argument("--output", type=Path, help="New JSON file; never overwritten")
    args = parser.parse_args(argv)
    if args.min_mask_iou > 1:
        parser.error("--min-mask-iou must not exceed 1")
    if (args.reference_encoder or args.reference_decoder) and not args.compare_cpu:
        parser.error("--reference-encoder/--reference-decoder require --compare-cpu")
    return args


def file_info(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def model_info(path):
    onnx.checker.check_model(str(path))
    model = onnx.load(str(path), load_external_data=False)

    def describe(value):
        tensor = value.type.tensor_type
        dims = [
            dim.dim_value if dim.HasField("dim_value") else dim.dim_param or "?"
            for dim in tensor.shape.dim
        ]
        return {"name": value.name, "shape": dims, "element_type": tensor.elem_type}

    return {
        **file_info(path),
        "ir_version": model.ir_version,
        "opsets": {
            entry.domain or "ai.onnx": entry.version for entry in model.opset_import
        },
        "inputs": [describe(value) for value in model.graph.input],
        "outputs": [describe(value) for value in model.graph.output],
        "operators": dict(
            sorted(Counter(node.op_type for node in model.graph.node).items())
        ),
    }


@dataclass
class Case:
    image_path: Path
    prompt_path: Path
    image: np.ndarray
    prompt: list


def load_cases(paths):
    cases = []
    for image_path, prompt_path in paths:
        image_path, prompt_path = Path(image_path), Path(prompt_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        with prompt_path.open() as file:
            prompt = json.load(file)
        if not isinstance(prompt, list):
            raise ValueError(f"Prompt must be a list: {prompt_path}")
        points, labels = prompt_to_points(prompt)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
            raise ValueError(
                f"Prompt must contain at least one valid point or box: {prompt_path}"
            )
        if labels.shape != (points.shape[0],):
            raise ValueError(f"Point/label mismatch: {prompt_path}")
        cases.append(Case(image_path, prompt_path, image, prompt))
    return cases


@contextlib.contextmanager
def capture_stderr():
    """Capture native stderr, where ONNX Runtime logs CoreML capability, and
    re-emit everything except ONNX Runtime INFO lines."""
    captured = {"text": ""}
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as temporary:
        os.dup2(temporary.fileno(), 2)
        try:
            yield captured
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            temporary.seek(0)
            captured["text"] = temporary.read().decode(errors="replace")
            sys.stderr.write(
                "".join(
                    line
                    for line in captured["text"].splitlines(keepends=True)
                    if ":onnxruntime:" not in line or "[I:onnxruntime:" not in line
                )
            )
            sys.stderr.flush()


def coreml_capability(log):
    matches = COREML_CAPABILITY.findall(log)
    if len(matches) != 1:
        return None
    partitions, graph_nodes, supported_nodes = map(int, matches[0])
    return {
        "partitions": partitions,
        "graph_nodes": graph_nodes,
        "supported_nodes": supported_nodes,
    }


def coreml_options(args):
    return {
        "ModelFormat": args.coreml_format,
        "MLComputeUnits": args.coreml_compute_units,
        **dict(args.coreml_option),
    }


class Runner:
    def __init__(self, encoder_path, decoder_path, devices, args, profile_dir=None):
        self.sessions = {}
        self.load_ms = {}
        self.coreml_capability = {}

        def options(name):
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = args.threads
            if devices[name] == "coreml":
                # CoreML logs full-graph support at INFO and partial support at
                # WARNING; INFO is needed to record capability in both cases.
                session_options.log_severity_level = 1
            if profile_dir is not None:
                session_options.enable_profiling = True
                session_options.profile_file_prefix = str(profile_dir / name)
            return {
                "device": devices[name],
                "coreml_options": (
                    coreml_options(args) if devices[name] == "coreml" else None
                ),
                "session_options": session_options,
            }

        with capture_stderr() as log:
            start = time.perf_counter()
            self.encoder = SAM2ImageEncoder(str(encoder_path), **options("encoder"))
            self.load_ms["encoder"] = (time.perf_counter() - start) * 1000
        if devices["encoder"] == "coreml":
            self.coreml_capability["encoder"] = coreml_capability(log["text"])
        shape = self.encoder.input_shape
        if len(shape) != 4 or any(not isinstance(x, int) or x <= 0 for x in shape[2:]):
            raise ValueError(f"Encoder requires fixed image dimensions, got {shape}")
        with capture_stderr() as log:
            start = time.perf_counter()
            self.decoder = SAM2ImageDecoder(
                str(decoder_path), tuple(shape[2:]), **options("decoder")
            )
            self.load_ms["decoder"] = (time.perf_counter() - start) * 1000
        if devices["decoder"] == "coreml":
            self.coreml_capability["decoder"] = coreml_capability(log["text"])
        self.sessions = {
            "encoder": self.encoder.session,
            "decoder": self.decoder.session,
        }
        unexpected = set(self.decoder.input_names) - set(DECODER_INPUTS)
        if unexpected:
            raise ValueError(f"Unsupported decoder inputs: {sorted(unexpected)}")

    def decoder_inputs(self, case, features):
        self.decoder.set_image_size(case.image.shape[:2])
        points, labels = prompt_to_points(case.prompt)
        values = self.decoder.prepare_inputs(
            features[2], features[0], features[1], points, labels
        )
        return dict(zip(DECODER_INPUTS, values))

    def run(self, case):
        start = time.perf_counter()
        image = self.encoder.prepare_input(case.image)
        preprocess_ms = (time.perf_counter() - start) * 1000
        t = time.perf_counter()
        features = self.sessions["encoder"].run(
            self.encoder.output_names, {self.encoder.input_names[0]: image}
        )
        encoder_ms = (time.perf_counter() - t) * 1000
        if len(features) != 3:
            raise ValueError(f"Expected three encoder outputs, got {len(features)}")
        t = time.perf_counter()
        inputs = self.decoder_inputs(case, features)
        preprocess_ms += (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        outputs = self.sessions["decoder"].run(
            self.decoder.output_names,
            {name: inputs[name] for name in self.decoder.input_names},
        )
        decoder_ms = (time.perf_counter() - t) * 1000
        if len(outputs) != 2 or any(
            not np.isfinite(x).all() for x in (*features, *outputs)
        ):
            raise ValueError("Invalid or non-finite SAM2 features, masks, or scores")
        t = time.perf_counter()
        self.decoder.process_output(outputs)
        postprocess_ms = (time.perf_counter() - t) * 1000
        timings = {
            "preprocess_ms": preprocess_ms,
            "encoder_ms": encoder_ms,
            "decoder_ms": decoder_ms,
            "postprocess_ms": postprocess_ms,
            "round_trip_ms": (time.perf_counter() - start) * 1000,
        }
        return timings, features, outputs


def stats(reference, actual, rtol, atol):
    if reference.shape != actual.shape:
        raise ValueError(f"Output shape mismatch: {reference.shape} != {actual.shape}")
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError("Cannot compare non-finite outputs")
    difference = np.abs(reference.astype(np.float64) - actual.astype(np.float64))
    return {
        "shape": list(reference.shape),
        "max_abs": float(difference.max(initial=0)),
        "mean_abs": float(difference.mean()) if difference.size else 0.0,
        "allclose": bool(np.allclose(actual, reference, rtol=rtol, atol=atol)),
    }


def compare_outputs(reference_features, reference_outputs, features, outputs, args):
    comparison = {
        f"feature_{i}": stats(reference_features[i], features[i], args.rtol, args.atol)
        for i in range(3)
    }
    comparison["mask_logits"] = stats(
        reference_outputs[0], outputs[0], args.rtol, args.atol
    )
    comparison["scores"] = stats(reference_outputs[1], outputs[1], args.rtol, args.atol)
    ref_index = int(np.argmax(reference_outputs[1][0]))
    index = int(np.argmax(outputs[1][0]))
    ref_scores = reference_outputs[1][0]
    # Degenerate prompts can give near-equal scores, so argmax picks arbitrarily.
    score_tie = index != ref_index and bool(
        np.isclose(
            ref_scores[index], ref_scores[ref_index], rtol=args.rtol, atol=args.atol
        )
    )
    ref_mask = reference_outputs[0][0, index if score_tie else ref_index] > 0
    mask = outputs[0][0, index] > 0
    union = np.count_nonzero(ref_mask | mask)
    iou = float(np.count_nonzero(ref_mask & mask) / union) if union else 1.0
    comparison.update(
        reference_mask_index=ref_index,
        mask_index=index,
        score_tie=score_tie,
        mask_iou=iou,
    )
    comparison["passed"] = (
        all(
            comparison[key]["allclose"]
            for key in ("feature_0", "feature_1", "feature_2", "mask_logits", "scores")
        )
        and (ref_index == index or score_tie)
        and iou >= args.min_mask_iou
    )
    return comparison


def pytorch_reference(model_name, checkpoint, runner, cases, threads):
    import torch
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from sam2.build_sam import build_sam2

    from samexporter.export_sam2 import SAM2ImageDecoder as TorchDecoder
    from samexporter.export_sam2 import SAM2ImageEncoder as TorchEncoder

    torch.set_num_threads(threads)
    generation, size = model_name.split("_hiera_")
    suffix = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}[size]
    config = f"{generation}_hiera_{suffix}.yaml"
    if generation == "sam2.1":
        config = f"sam2.1/{config}"
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str((ROOT / "samexporter" / "sam2_configs").resolve()),
        version_base="1.2",
    ):
        model = build_sam2(config, str(checkpoint), device="cpu")
    encoder = TorchEncoder(model).eval()
    decoder = TorchDecoder(model, multimask_output=True).eval()
    results = []
    with torch.inference_mode():
        for case in cases:
            image = runner.encoder.prepare_input(case.image)
            features = [
                value.cpu().numpy() for value in encoder(torch.from_numpy(image))
            ]
            inputs = runner.decoder_inputs(case, features)
            tensors = [torch.from_numpy(inputs[name]) for name in DECODER_INPUTS]
            outputs = [value.cpu().numpy() for value in decoder(*tensors)]
            results.append((features, outputs))
    return torch.__version__, results


def profile_counts(encoder_path, decoder_path, devices, args, case):
    with tempfile.TemporaryDirectory(prefix="sam2-benchmark-profile-") as directory:
        runner = Runner(encoder_path, decoder_path, devices, args, Path(directory))
        runner.run(case)
        counts = {}
        for name, session in runner.sessions.items():
            with open(session.end_profiling()) as file:
                events = json.load(file)
            nodes = {
                (event["name"], event["args"]["provider"])
                for event in events
                if event.get("cat") == "Node" and event.get("args", {}).get("provider")
            }
            if not nodes:
                raise RuntimeError(
                    f"No provider-assigned executed nodes found for {name}"
                )
            counts[name] = dict(
                sorted(Counter(provider for _, provider in nodes).items())
            )
        return counts


def hardware_info():
    cpu = platform.processor() or platform.machine()
    memory = None
    if platform.system() == "Darwin":
        for key, command in (
            ("cpu", "machdep.cpu.brand_string"),
            ("memory", "hw.memsize"),
        ):
            try:
                value = subprocess.check_output(
                    ["sysctl", "-n", command], text=True, timeout=5
                ).strip()
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Warning: could not read {command}: {error}", file=sys.stderr)
                continue
            if key == "cpu":
                cpu = value
            elif value.isdigit():
                memory = int(value)
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "memory_bytes": memory}


def main(argv=None):
    args = parse_args(argv)
    timestamp = datetime.now(UTC)
    output = (
        args.output
        or ROOT / "benchmarks" / f"sam2_{args.model}_{timestamp:%Y%m%dT%H%M%S_%fZ}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder_path = args.encoder or ROOT / "output_models" / f"{args.model}.encoder.onnx"
    decoder_path = args.decoder or ROOT / "output_models" / f"{args.model}.decoder.onnx"
    checkpoint = args.checkpoint or ROOT / "original_models" / f"{args.model}.pt"
    devices = {
        "encoder": args.encoder_device or args.backend,
        "decoder": args.decoder_device or args.backend,
    }
    result = {
        "timestamp_utc": timestamp.isoformat(),
        "command": sys.argv if argv is None else ["benchmark.py", *argv],
        "model": args.model,
        "platform": platform.platform(),
        "hardware": hardware_info(),
        "python": platform.python_version(),
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "numpy_version": np.__version__,
        "available_providers": ort.get_available_providers(),
        "devices": devices,
        "coreml_options": (
            coreml_options(args) if "coreml" in devices.values() else None
        ),
        "threads": args.threads,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "tolerances": {
            "rtol": args.rtol,
            "atol": args.atol,
            "min_mask_iou": args.min_mask_iou,
        },
        "placement_verified": False,
        "status": "error",
    }
    with output.open("x") as file:
        try:
            paths = args.case or [
                (ROOT / "images/truck.jpg", ROOT / "images/truck_point.json")
            ]
            cases = load_cases(paths)
            result["models"] = {
                "encoder": model_info(encoder_path),
                "decoder": model_info(decoder_path),
            }
            result["cases"] = [
                {
                    "image": file_info(case.image_path),
                    "prompt": file_info(case.prompt_path),
                }
                for case in cases
            ]
            runner = Runner(encoder_path, decoder_path, devices, args)
            result["load_ms"] = runner.load_ms
            result["session_providers"] = {
                name: session.get_providers()
                for name, session in runner.sessions.items()
            }
            if runner.coreml_capability:
                result["coreml_capability"] = runner.coreml_capability
            for index, case in enumerate(cases):
                result["cases"][index]["first_ms"] = runner.run(case)[0]
            for _ in range(args.warmups):
                for case in cases:
                    runner.run(case)
            for index, case in enumerate(cases):
                samples = [runner.run(case)[0] for _ in range(args.repetitions)]
                result["cases"][index]["warm_ms"] = {
                    key: {
                        "mean": statistics.mean(sample[key] for sample in samples),
                        "median": statistics.median(sample[key] for sample in samples),
                        "samples": [sample[key] for sample in samples],
                    }
                    for key in samples[0]
                }
            unassigned = []
            if not args.no_profile:
                result["executed_nodes_by_provider"] = profile_counts(
                    encoder_path, decoder_path, devices, args, cases[0]
                )
                result["placement_verified"] = True
                unassigned = [
                    name
                    for name, device in devices.items()
                    if device != "cpu"
                    and not result["executed_nodes_by_provider"][name].get(
                        EXECUTION_PROVIDERS[device]
                    )
                ]
                if unassigned:
                    result["placement_error"] = (
                        f"Requested accelerator executed no nodes for: {', '.join(unassigned)}"
                    )
            references = {}
            if args.compare_cpu:
                reference_paths = (
                    args.reference_encoder or encoder_path,
                    args.reference_decoder or decoder_path,
                )
                result["reference_models"] = {
                    "encoder": file_info(reference_paths[0]),
                    "decoder": file_info(reference_paths[1]),
                }
                cpu = Runner(*reference_paths, dict.fromkeys(devices, "cpu"), args)
                references["cpu"] = [cpu.run(case)[1:] for case in cases]
            if args.compare_pytorch:
                if devices != {"encoder": "cpu", "decoder": "cpu"}:
                    raise ValueError(
                        "--compare-pytorch requires both components on CPU"
                    )
                result["checkpoint"] = file_info(checkpoint)
                result["torch_version"], references["pytorch"] = pytorch_reference(
                    args.model, checkpoint, runner, cases, args.threads
                )
            correct = True
            for index, case in enumerate(cases):
                if references:
                    _, features, outputs = runner.run(case)
                    comparisons = {}
                    for name, values in references.items():
                        comparison = compare_outputs(
                            *values[index], features, outputs, args
                        )
                        comparisons[name] = comparison
                        correct &= comparison["passed"]
                    result["cases"][index]["correctness"] = comparisons
            result["status"] = (
                "fallback" if unassigned else "ok" if correct else "incorrect"
            )
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            result["traceback"] = traceback.format_exc()
            print(result["error"], file=sys.stderr)
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Benchmark results: {output} ({result['status']})")
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
