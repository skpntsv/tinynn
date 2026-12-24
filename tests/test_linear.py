import numpy as np
import pytest

from tinynn import nn


def test_linear_single_example():
    layer = nn.Linear(2, 1)
    weight, bias = layer.parameters()
    assert weight is layer.weight
    assert bias is layer.bias
    weight.data[:] = [[3, 4]]
    bias.data[:] = [1]

    y = layer.forward(np.array([[1.0, 2.0]]))
    dx = layer.backward(np.array([[2.0]]))

    np.testing.assert_array_equal(y, [[12]])
    np.testing.assert_array_equal(dx, [[6, 8]])
    np.testing.assert_array_equal(weight.grad, [[2, 4]])
    np.testing.assert_array_equal(bias.grad, [2])


def test_backward_avoids_integer_overflow():
    layer = nn.Linear(1, 1)
    layer.forward(np.array([[100]], dtype=np.int8))
    layer.backward(np.array([[2]], dtype=np.int8))

    np.testing.assert_array_equal(layer.weight.grad, [[200]])


def test_backward_replaces_gradients_using_latest_input():
    layer = nn.Linear(2, 1)
    layer.forward(np.ones((3, 2)))
    layer.backward(np.ones((3, 1)))

    layer.forward(np.array([[2.0, 5.0]]))
    layer.backward(np.array([[-1.0]]))

    np.testing.assert_array_equal(layer.weight.grad, [[-2, -5]])
    np.testing.assert_array_equal(layer.bias.grad, [-1])


def test_initialization_uses_one_random_stream_across_layers():
    rng = np.random.RandomState(42)
    reference = np.random.RandomState(42)
    for inputs, outputs in [(2, 3), (3, 1)]:
        layer = nn.Linear(inputs, outputs, rng=rng)
        limit = np.sqrt(6 / (inputs + outputs))
        weights = reference.uniform(-limit, limit, (inputs, outputs))
        bias = reference.uniform(-limit, limit, outputs)
        np.testing.assert_array_equal(layer.weight.data, weights.T)
        np.testing.assert_array_equal(layer.bias.data, bias)


def test_linear_gradients_match_central_differences():
    rng = np.random.default_rng(42)
    layer = nn.Linear(3, 2, rng=rng)
    x = rng.normal(size=(4, 3))
    dy = rng.normal(size=(4, 2))
    layer.forward(x)
    dx = layer.backward(dy)

    def objective():
        return np.sum(layer.forward(x) * dy)

    step = 1e-5
    for data, grad in [
        (x, dx),
        (layer.weight.data, layer.weight.grad),
        (layer.bias.data, layer.bias.grad),
    ]:
        numerical = np.empty_like(data)
        for index in np.ndindex(data.shape):
            original = data[index]
            data[index] = original + step
            plus = objective()
            data[index] = original - step
            minus = objective()
            data[index] = original
            numerical[index] = (plus - minus) / (2 * step)
        np.testing.assert_allclose(grad, numerical, rtol=1e-7, atol=1e-9)


def test_backward_requires_forward():
    layer = nn.Linear(2, 1)
    with pytest.raises(RuntimeError, match="forward"):
        layer.backward(np.ones((1, 1)))


def test_shapes_must_match_the_batch_and_features():
    layer = nn.Linear(2, 1)
    with pytest.raises(ValueError):
        layer.forward(np.ones(2))
    with pytest.raises(ValueError):
        layer.forward(np.ones((3, 4)))

    layer.forward(np.ones((3, 2)))
    with pytest.raises(ValueError):
        layer.backward(np.ones(3))
    with pytest.raises(ValueError):
        layer.backward(np.ones((3, 2)))
    with pytest.raises(ValueError):
        layer.backward(np.ones((1, 1)))
