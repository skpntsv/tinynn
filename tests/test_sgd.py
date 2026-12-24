import numpy as np
import pytest

from tinynn import nn, optim
from tinynn.losses import MSELoss


def test_sgd_step():
    parameter = nn.Parameter(np.array([2.0]))
    parameter.grad[:] = 3
    optimizer = optim.SGD([parameter], lr=0.1)
    optimizer.step()

    np.testing.assert_allclose(parameter.data, [1.7])
    np.testing.assert_array_equal(parameter.grad, [3])


def test_sgd_learns_a_line():
    x = np.array([[-1.0], [0.0], [1.0]])
    target = 2 * x + 1
    model = nn.Linear(1, 1)
    model.weight.data.fill(0)
    model.bias.data.fill(0)
    criterion = MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    for _ in range(100):
        criterion.forward(model.forward(x), target)
        model.backward(criterion.backward())
        optimizer.step()

    np.testing.assert_allclose(model.weight.data, [[2]], atol=1e-4)
    np.testing.assert_allclose(model.bias.data, [1], atol=1e-4)


def test_sgd_requires_positive_learning_rate():
    with pytest.raises(ValueError):
        optim.SGD(nn.Linear(1, 1).parameters(), lr=-0.1)
