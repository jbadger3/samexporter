"""Export-time and post-export graph transforms for running SAM2 on CoreML.

Adapted from https://github.com/jbadger3/sam3-to-onnx. Each transform preserves
model outputs; see SAM2_COREML_OPTIMIZATION.md for measurements.
"""

import contextlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import numpy_helper


def window_partition_5d(x: torch.Tensor, window_size: int):
    """Rank-5 equivalent of ``sam2.modeling.backbones.utils.window_partition``.

    The original reshapes through a rank-6 tensor, which CoreML rejects, so the
    Hiera encoder is split into many CoreML partitions with CPU fallback.
    Folding the batch and window-row dimensions keeps every tensor at rank 5.
    """
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.reshape(
        B * (Hp // window_size), window_size, Wp // window_size, window_size, C
    )
    windows = x.permute(0, 2, 1, 3, 4).reshape(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition_5d(windows: torch.Tensor, window_size: int, pad_hw, hw):
    """Rank-5 equivalent of ``sam2.modeling.backbones.utils.window_unpartition``."""
    Hp, Wp = pad_hw
    H, W = hw
    C = windows.shape[-1]
    x = windows.reshape(-1, Wp // window_size, window_size, window_size, C)
    x = x.permute(0, 2, 1, 3, 4).reshape(-1, Hp, Wp, C)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :]
    return x


@contextlib.contextmanager
def rank5_hiera_windows():
    """Temporarily make Hiera blocks use the rank-5 window functions."""
    from sam2.modeling.backbones import hieradet

    original = hieradet.window_partition, hieradet.window_unpartition
    hieradet.window_partition = window_partition_5d
    hieradet.window_unpartition = window_unpartition_5d
    try:
        yield
    finally:
        hieradet.window_partition, hieradet.window_unpartition = original


def transpose_gemm_weights(model: onnx.ModelProto) -> int:
    """Store constant Gemm weights transposed so nodes use ``transB=1``.

    ONNX Runtime's basic optimization fuses constant MatMul+Add pairs into Gemm
    nodes with ``transB=0``, a weight layout CoreML compiles slowly. Weights
    shared with other consumers are copied rather than transposed in place.
    """
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    protected = {value.name for value in (*graph.input, *graph.output)}
    names = protected | set(initializers)
    uses = {}
    candidates = {}
    has_subgraphs = False
    for node in graph.node:
        names.update(node.output)
        for index, name in enumerate(node.input):
            uses.setdefault(name, []).append((node, index))
        has_subgraphs |= any(
            attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for attr in node.attribute
        )
        if node.domain not in ("", "ai.onnx") or node.op_type != "Gemm":
            continue
        trans_b = next((a for a in node.attribute if a.name == "transB"), None)
        if trans_b is not None and trans_b.i != 0:
            continue
        weight = initializers.get(node.input[1])
        if weight is not None and len(weight.dims) == 2:
            candidates.setdefault(weight.name, []).append(node)

    count = 0
    for name, nodes in candidates.items():
        weight = initializers[name]
        exclusive = (
            not has_subgraphs
            and name not in protected
            and len(uses[name]) == len(nodes)
            and all(index == 1 for _, index in uses[name])
        )
        new_name = name
        if not exclusive:
            new_name = f"{name}_transposed"
            suffix = 1
            while new_name in names:
                new_name = f"{name}_transposed_{suffix}"
                suffix += 1
            names.add(new_name)
        transposed = numpy_helper.from_array(
            np.ascontiguousarray(numpy_helper.to_array(weight).T), new_name
        )
        if exclusive:
            weight.CopyFrom(transposed)
        else:
            graph.initializer.append(transposed)
        for node in nodes:
            node.input[1] = new_name
            attr = next((a for a in node.attribute if a.name == "transB"), None)
            if attr is None:
                node.attribute.append(onnx.helper.make_attribute("transB", 1))
            else:
                attr.i = 1
            count += 1
    return count


def optimize_for_coreml(
    input_path, output_path, dimension_overrides: dict[str, int] | None = None
) -> dict[str, int]:
    """Apply ONNX Runtime basic optimization offline, then transpose Gemm weights.

    Free dimensions given in ``dimension_overrides`` are fixed first; every
    input must be static afterwards because CoreML MLProgram cannot compile
    dynamic shapes. Basic optimizations (constant folding, MatMul+Add to Gemm,
    redundant node elimination) only use standard ONNX operators.
    """
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    with tempfile.TemporaryDirectory(prefix="sam2-coreml-") as directory:
        optimized = Path(directory) / "optimized.onnx"
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(optimized)
        for name, value in (dimension_overrides or {}).items():
            options.add_free_dimension_override_by_name(name, value)
        session = ort.InferenceSession(
            str(input_path), options, providers=["CPUExecutionProvider"]
        )
        dynamic = [
            (value.name, value.shape)
            for value in session.get_inputs()
            if any(not isinstance(dim, int) for dim in value.shape)
        ]
        if dynamic:
            raise ValueError(f"Inputs remain dynamic after overrides: {dynamic}")
        del session
        model = onnx.load(str(optimized))
    nodes_before = len(model.graph.node)
    gemm = transpose_gemm_weights(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    return {"nodes": nodes_before, "transposed_gemm": gemm}


def detach_initializer_outputs(model: onnx.ModelProto) -> int:
    """Give graph outputs that are bare initializers an Identity producer.

    ``convert_float_to_float16(keep_io_types=True)`` otherwise creates a
    self-referencing Cast for such outputs.
    """
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    names = set(initializers)
    names.update(n for node in model.graph.node for n in (*node.input, *node.output))
    count = 0
    for output in model.graph.output:
        tensor = initializers.get(output.name)
        if tensor is None:
            continue
        renamed = f"{output.name}_constant"
        suffix = 1
        while renamed in names:
            renamed = f"{output.name}_constant_{suffix}"
            suffix += 1
        names.add(renamed)
        for node in model.graph.node:
            for index, name in enumerate(node.input):
                if name == output.name:
                    node.input[index] = renamed
        tensor.name = renamed
        model.graph.node.append(
            onnx.helper.make_node("Identity", [renamed], [output.name])
        )
        count += 1
    return count


def convert_to_float16(input_path, output_path) -> None:
    """Convert a model to float16 everywhere, keeping float32 inputs/outputs.

    No fusion or operator block list is used, so the topology is unchanged
    apart from casts at the graph boundary; mixed-precision recipes leave
    float32 islands that fragment CoreML partitions.
    """
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    model = onnx.load(str(input_path))
    detach_initializer_outputs(model)
    model = convert_float_to_float16(model, keep_io_types=True, op_block_list=[])
    OnnxModel.graph_topological_sort(model.graph)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
