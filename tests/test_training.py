import numpy as np
import pytest

from experiments.regression import fit, metrics, train_predict
from tinynn import nn, optim


def test_sgd_with_partial_batch():
    model = nn.Linear(1, 1)
    model.weight.data.fill(0)
    model.bias.data.fill(0)
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    x = np.full((3, 1), 2.0)
    y = np.ones((3, 1))
    history = fit(
        model, optimizer, x, y, epochs=1, batch_size=2, rng=np.random.default_rng(42)
    )

    # Two identical samples give loss 0.5, the last gives 0.125 after one step.
    assert history == pytest.approx([(2 * 0.5 + 0.125) / 3])
    np.testing.assert_allclose(model.weight.data, [[0.3]])
    np.testing.assert_allclose(model.bias.data, [0.15])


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


def test_regression_learns_a_line():
    x = np.arange(1.0, 10.0)[:, None]
    y = 2 * x + 1
    prediction, history = train_predict(
        x[::2], y[::2], x[1::2], (8,), 0.02, epochs=100, batch_size=3
    )
    assert len(history) == 100
    assert metrics(y[1::2], prediction)["RMSE"] < 0.05
