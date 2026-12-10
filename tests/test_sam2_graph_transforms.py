import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper, numpy_helper

torch = pytest.importorskip("torch")
pytest.importorskip("sam2")

from sam2.modeling.backbones import hieradet, utils  # noqa: E402

from samexporter import sam2_graph_transforms as transforms  # noqa: E402


@pytest.mark.parametrize(
    ("shape", "window_size"),
    [((2, 64, 64, 8), 8), ((1, 64, 64, 8), 14), ((2, 30, 45, 4), 7)],
)
def test_rank5_windows_match_sam2(shape, window_size):
    x = torch.randn(shape)
    expected, pad_hw = utils.window_partition(x, window_size)
    windows, actual_pad_hw = transforms.window_partition_5d(x, window_size)
    assert actual_pad_hw == pad_hw
    assert torch.equal(windows, expected)
    hw = shape[1:3]
    assert torch.equal(
        transforms.window_unpartition_5d(windows, window_size, pad_hw, hw),
        utils.window_unpartition(expected, window_size, pad_hw, hw),
    )


def test_rank5_hiera_windows_restores_originals():
    original = hieradet.window_partition, hieradet.window_unpartition
    with pytest.raises(RuntimeError), transforms.rank5_hiera_windows():
        assert hieradet.window_partition is transforms.window_partition_5d
        raise RuntimeError
    assert (hieradet.window_partition, hieradet.window_unpartition) == original


def run(model, feed):
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session.run(None, feed)


def gemm_model():
    rng = np.random.default_rng(0)
    weights = {
        name: numpy_helper.from_array(rng.standard_normal((4, 3), np.float32), name)
        for name in ("exclusive", "shared")
    }
    nodes = [
        helper.make_node("Gemm", ["x", "exclusive"], ["a"]),
        helper.make_node("Gemm", ["x", "shared"], ["b"], transB=0),
        helper.make_node("MatMul", ["x", "shared"], ["c"]),
    ]
    graph = helper.make_graph(
        nodes,
        "gemm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, 3])
            for name in "abc"
        ],
        list(weights.values()),
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_transpose_gemm_weights_preserves_outputs_and_shared_weights():
    model = gemm_model()
    feed = {"x": np.random.default_rng(1).standard_normal((2, 4), np.float32)}
    expected = run(model, feed)

    assert transforms.transpose_gemm_weights(model) == 2

    for node in model.graph.node[:2]:
        assert helper.get_attribute_value(node.attribute[0]) == 1
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    assert list(initializers["exclusive"].dims) == [3, 4]
    assert list(initializers["shared"].dims) == [4, 3]
    assert model.graph.node[1].input[1] == "shared_transposed"
    assert model.graph.node[2].input[1] == "shared"
    onnx.checker.check_model(model)
    for actual, reference in zip(run(model, feed), expected):
        np.testing.assert_array_equal(actual, reference)


def dynamic_model():
    weight = numpy_helper.from_array(np.ones((4, 3), np.float32), "weight")
    bias = numpy_helper.from_array(np.ones(3, np.float32), "bias")
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "weight"], ["product"]),
            helper.make_node("Add", ["product", "bias"], ["y"]),
        ],
        "dynamic",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["rows", 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["rows", 3])],
        [weight, bias],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_optimize_for_coreml_requires_static_inputs(tmp_path):
    source = tmp_path / "dynamic.onnx"
    onnx.save(dynamic_model(), source)

    with pytest.raises(ValueError, match="remain dynamic"):
        transforms.optimize_for_coreml(source, tmp_path / "out.onnx")

    output = tmp_path / "static.onnx"
    result = transforms.optimize_for_coreml(source, output, {"rows": 2})
    assert result["transposed_gemm"] == 1
    model = onnx.load(output)
    assert [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim] == [
        2,
        4,
    ]
    feed = {"x": np.arange(8, dtype=np.float32).reshape(2, 4)}
    np.testing.assert_array_equal(run(model, feed)[0], run(dynamic_model(), feed)[0])
    with pytest.raises(FileExistsError):
        transforms.optimize_for_coreml(source, output, {"rows": 2})


def test_convert_to_float16_keeps_float32_io_and_constant_outputs(tmp_path):
    constant = numpy_helper.from_array(np.full(3, 0.5, np.float32), "constant")
    graph = helper.make_graph(
        [helper.make_node("Mul", ["x", "x"], ["y"])],
        "fp16",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [3]),
            helper.make_tensor_value_info("constant", TensorProto.FLOAT, [3]),
        ],
        [constant],
    )
    source = tmp_path / "fp32.onnx"
    output = tmp_path / "fp16.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), source
    )

    transforms.convert_to_float16(source, output)

    model = onnx.load(output)
    onnx.checker.check_model(model)
    assert {
        value.type.tensor_type.elem_type
        for value in (*model.graph.input, *model.graph.output)
    } == {TensorProto.FLOAT}
    assert {tensor.data_type for tensor in model.graph.initializer} == {
        TensorProto.FLOAT16
    }
    y, constant_output = run(model, {"x": np.array([1, 2, 3], np.float32)})
    np.testing.assert_array_equal(y, [1, 4, 9])
    np.testing.assert_array_equal(constant_output, [0.5, 0.5, 0.5])


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_postprocess_encoder_rewrites_in_place(tmp_path, precision):
    from samexporter.export_sam2 import postprocess_encoder

    model = dynamic_model()
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
    path = tmp_path / "encoder.onnx"
    onnx.save(model, path)
    feed = {"x": np.arange(8, dtype=np.float32).reshape(2, 4)}

    postprocess_encoder(path, precision=precision)

    result = onnx.load(path)
    assert [n.op_type for n in result.graph.node if n.op_type == "Gemm"] == ["Gemm"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["encoder.onnx"]
    np.testing.assert_allclose(run(result, feed)[0], run(model, feed)[0], rtol=1e-3)
