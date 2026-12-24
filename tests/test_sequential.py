import numpy as np
import pytest

from tinynn import nn
from tinynn.losses import MSELoss

from .gradients import assert_gradient


def test_relu_uses_zero_slope_at_zero():
    layer = nn.ReLU()
    y = layer.forward(np.array([[-2.0, 0.0, 3.0]]))
    dx = layer.backward(np.ones_like(y))

    np.testing.assert_array_equal(y, [[0, 0, 3]])
    np.testing.assert_array_equal(dx, [[0, 0, 1]])
    assert layer.parameters() == ()


def test_sequential_requires_distinct_layers():
    with pytest.raises(ValueError):
        nn.Sequential()
    layer = nn.Linear(2, 2)
    with pytest.raises(ValueError):
        nn.Sequential(layer, nn.Tanh(), layer)


def test_sequential_rejects_reuse_across_nested_blocks():
    layer = nn.Linear(2, 2)
    with pytest.raises(ValueError):
        nn.Sequential(nn.Sequential(layer), layer)

    activation = nn.ReLU()
    left = nn.Sequential(nn.Sequential(activation))
    right = nn.Sequential(layer, activation)
    with pytest.raises(ValueError):
        nn.Sequential(left, right)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("activation", [nn.ReLU, nn.Sigmoid, nn.Tanh])
def test_network_gradients_match_central_differences(activation, nested):
    hidden = nn.Linear(2, 3)
    hidden.weight.data[:] = [[1, 0], [0, 1], [1, -1]]
    hidden.bias.data[:] = [0.5, 0.5, -0.5]
    output = nn.Linear(3, 1)
    output.weight.data[:] = [[0.5, -1, 2]]
    output.bias.data[:] = [0.25]
    if nested:
        model = nn.Sequential(nn.Sequential(hidden, activation()), output)
    else:
        model = nn.Sequential(hidden, activation(), output)
    assert model.parameters() == (*hidden.parameters(), *output.parameters())

    x = np.array([[1.0, -2.0], [-1.0, 1.0]])
    target = np.array([[2.0], [-0.5]])
    criterion = MSELoss()

    def objective():
        return criterion.forward(model.forward(x), target)

    objective()
    dx = model.backward(criterion.backward())
    assert_gradient(objective, x, dx)
    for param in model.parameters():
        assert_gradient(objective, param.data, param.grad)
