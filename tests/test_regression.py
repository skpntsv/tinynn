from unittest.mock import Mock

import numpy as np
import pytest

from experiments.regression import fit
from tinynn import nn, optim

from .gradients import assert_gradient


def test_fit_shuffles_pairs_and_keeps_the_last_batch():
    x = np.arange(5.0)[:, None]
    y = 2 * x + 1
    layer = nn.Linear(1, 1)
    layer.weight.data.fill(2)
    layer.bias.data.fill(1)
    model = Mock(wraps=layer)
    optimizer = Mock()

    history = fit(
        model, optimizer, x, y, epochs=2, batch_size=2, rng=np.random.RandomState(42)
    )

    assert history == [0, 0]
    assert optimizer.step.call_count == 6
    batches = [call.args[0] for call in model.forward.call_args_list]
    assert [len(batch) for batch in batches] == [2, 2, 1, 2, 2, 1]
    first, second = np.vstack(batches[:3]), np.vstack(batches[3:])
    np.testing.assert_array_equal(np.sort(first, axis=0), x)
    np.testing.assert_array_equal(np.sort(second, axis=0), x)
    assert not np.array_equal(first, second)


def test_epoch_loss_weights_batches_by_sample_count():
    x = np.arange(5.0)[:, None]
    model = nn.Linear(1, 1)
    model.weight.data.fill(0)
    model.bias.data.fill(0)
    history = fit(
        model, Mock(), x, x, epochs=1, batch_size=2, rng=np.random.default_rng(42)
    )
    assert history == [0.5 * (0 + 1 + 4 + 9 + 16) / 5]


@pytest.mark.parametrize("size", [1, 2])
def test_fit_differentiates_half_mse(size):
    x = np.array([[2.0], [-1.0]])[:size]
    y = np.array([[1.0], [3.0]])[:size]
    model = nn.Linear(1, 1)
    model.weight.data.fill(1)
    model.bias.data.fill(1)
    history = fit(
        model, Mock(), x, y, epochs=1, batch_size=2, rng=np.random.default_rng(42)
    )

    def objective():
        return 0.5 * np.mean((model.forward(x) - y) ** 2)

    assert history == [objective()]
    if size == 1:
        assert history == [2]
        np.testing.assert_array_equal(model.weight.grad, [[4]])
        np.testing.assert_array_equal(model.bias.grad, [2])
    for param in model.parameters():
        assert_gradient(objective, param.data, param.grad)


def test_fit_is_reproducible_with_a_fixed_seed():
    def run():
        rng = np.random.RandomState(42)
        x = np.arange(5.0)[:, None]
        model = nn.Linear(1, 1, rng=rng)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        return fit(model, optimizer, x, 2 * x + 1, epochs=5, batch_size=2, rng=rng)

    history = run()
    assert history == run()
    assert len(history) == 5
    assert history[-1] < history[0]


@pytest.mark.parametrize(
    "rows, targets, epochs, batch",
    [(0, 0, 1, 2), (3, 4, 1, 2), (3, 3, 0, 2), (3, 3, 1, -1)],
)
def test_fit_rejects_invalid_batches(rows, targets, epochs, batch):
    with pytest.raises(ValueError):
        fit(
            nn.Linear(1, 1),
            Mock(),
            np.ones((rows, 1)),
            np.ones((targets, 1)),
            epochs=epochs,
            batch_size=batch,
            rng=np.random.default_rng(42),
        )
