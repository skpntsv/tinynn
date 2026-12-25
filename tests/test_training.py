import numpy as np
import pytest

from tinynn import nn, optim
from tinynn.losses import MSELoss


def test_linear_draws_weights_in_layer_order_with_zero_bias():
    rng = np.random.default_rng(7000)
    expected = np.random.default_rng(7000)
    for inputs, outputs in [(1, 2), (2, 3), (3, 1)]:
        layer = nn.Linear(inputs, outputs, rng=rng)
        weights = expected.uniform(-1, 1, (inputs, outputs))
        np.testing.assert_array_equal(layer.weight.data, weights.T)
        np.testing.assert_array_equal(layer.bias.data, np.zeros(outputs))


def test_fit_takes_one_full_mse_step():
    layer = nn.Linear(1, 1)
    layer.weight.data.fill(1)
    model = nn.Sequential(layer)
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    x = np.array([[1.0], [2.0]])
    y = np.array([[2.0], [4.0]])
    history = model.fit(x, y, MSELoss(), optimizer, epochs=1)

    # Errors -1 and -2 give dw = -5 and db = -3.
    np.testing.assert_allclose(layer.weight.data, [[1.5]])
    np.testing.assert_allclose(layer.bias.data, [0.3])
    assert [epoch for epoch, _ in history] == [0, 1]
    initial_weight, initial_bias = history[0][1]
    np.testing.assert_array_equal(initial_weight, [[1]])
    np.testing.assert_array_equal(initial_bias, [0])


def test_adam_corrects_both_moments():
    param = nn.Parameter(np.array([1.0]))
    optimizer = optim.Adam([param], lr=0.1, beta1=0.5, beta2=0.5)
    param.grad[:] = 1
    optimizer.step()
    assert param.data.item() == pytest.approx(0.9)

    param.grad[:] = -1
    optimizer.step()
    # The corrected moments are -1/3 and 1.
    assert param.data.item() == pytest.approx(0.9 + 0.1 / 3)


def test_fit_learns_a_line_and_records_parameter_copies():
    model = nn.Sequential(nn.Linear(1, 1, rng=np.random.default_rng(42)))
    x = np.array([[-1.0], [0.0], [1.0]])
    y = 2 * x + 1
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    history = model.fit(x, y, MSELoss(), optimizer, epochs=200)

    assert [epoch for epoch, _ in history] == [0, 100, 200]
    np.testing.assert_allclose(model.forward(x), y)
    for saved, param in zip(history[-1][1], model.parameters(), strict=True):
        np.testing.assert_array_equal(saved, param.data)
        assert not np.shares_memory(saved, param.data)
