import numpy as np
import pytest

from tinynn import nn


@pytest.mark.parametrize(
    "activation, expected, slope",
    [
        (nn.Sigmoid, [0.0, 0.5, 1.0], 0.25),
        (nn.Tanh, [-1.0, 0.0, 1.0], 1.0),
    ],
)
def test_saturation_and_slope_at_zero(activation, expected, slope):
    layer = activation()
    with np.errstate(over="raise", invalid="raise"):
        y = layer.forward(np.array([[-1000, 0, 1000]]))
        dx = layer.backward(np.ones_like(y))

    np.testing.assert_allclose(y, [expected])
    np.testing.assert_allclose(dx, [[0.0, slope, 0.0]])
    assert layer.parameters() == ()


def test_sigmoid_handles_the_smallest_signed_integer():
    y = nn.Sigmoid().forward(np.array([[-128]], dtype=np.int8))
    np.testing.assert_allclose(y, [[np.exp(-128.0)]], atol=0)


def test_tanh_preserves_small_gradients_for_integer_inputs():
    layer = nn.Tanh()
    layer.forward(np.array([[5]], dtype=np.int8))
    dx = layer.backward(np.ones((1, 1)))
    np.testing.assert_allclose(dx, [[1 / np.cosh(5.0) ** 2]])


@pytest.mark.parametrize("activation", [nn.Sigmoid, nn.Tanh])
def test_activation_gradient_matches_central_differences(activation):
    layer = activation()
    x = np.array([[-2.0, -0.5], [0.25, 1.0]])
    dy = np.array([[0.5, -2.0], [3.0, 1.5]])
    layer.forward(x)
    dx = layer.backward(dy)

    step = 1e-5
    numerical = np.empty_like(x)
    for index in np.ndindex(x.shape):
        delta = np.zeros_like(x)
        delta[index] = step
        plus = np.sum(layer.forward(x + delta) * dy)
        minus = np.sum(layer.forward(x - delta) * dy)
        numerical[index] = (plus - minus) / (2 * step)
    np.testing.assert_allclose(dx, numerical, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("activation", [nn.ReLU, nn.Sigmoid, nn.Tanh])
def test_activation_requires_forward_and_matching_shapes(activation):
    layer = activation()
    with pytest.raises(RuntimeError, match="forward"):
        layer.backward(np.ones((2, 1)))
    with pytest.raises(ValueError):
        layer.forward(np.ones(2))

    layer.forward(np.ones((2, 1)))
    with pytest.raises(ValueError):
        layer.backward(np.ones(2))
