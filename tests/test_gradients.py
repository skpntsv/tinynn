import numpy as np
import pytest

from tinynn import nn
from tinynn.losses import MSELoss


def test_mse():
    loss = MSELoss()
    prediction = np.array([[3.0], [1.0]])
    target = np.array([[2.0], [4.0]])
    assert loss.forward(prediction, target) == 5
    np.testing.assert_array_equal(loss.backward(), [[1], [-3]])
    with pytest.raises(ValueError):
        loss.forward(prediction, target.ravel())


def assert_gradient(objective, data, grad):
    """Compare a manual gradient with central differences of a scalar loss."""
    step = 1e-5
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


def test_network_gradients():
    rng = np.random.default_rng(42)
    model = nn.Sequential(
        nn.Linear(2, 4, rng=rng),
        nn.ReLU(),
        nn.Linear(4, 3, rng=rng),
        nn.Tanh(),
        nn.Linear(3, 1, rng=rng),
        nn.Sigmoid(),
    )
    x = np.array([[-1.0, 2.0], [1.0, -2.0]])
    target = np.array([[0.0], [1.0]])
    loss = MSELoss()

    def objective():
        return loss.forward(model.forward(x), target)

    objective()
    dx = model.backward(loss.backward())
    assert_gradient(objective, x, dx)
    for param in model.parameters():
        assert_gradient(objective, param.data, param.grad)


def test_rejects_repeated_layer_in_nested_block():
    layer = nn.Linear(2, 2)
    with pytest.raises(ValueError):
        nn.Sequential(nn.Sequential(layer), layer)
