import numpy as np
import pytest

from tinynn import nn, optim


def test_adam_corrects_both_moments():
    param = nn.Parameter(np.array([1.0]))
    optimizer = optim.Adam([param], lr=0.1, beta1=0.5, beta2=0.5)

    param.grad[:] = 1
    optimizer.step()
    first = 1 - 0.1 / (1 + 1e-8)
    assert param.data.item() == pytest.approx(first)

    param.grad[:] = -1
    optimizer.step()
    # m = -1/4 and v = 3/4, so the corrected moments are -1/3 and 1.
    assert param.data.item() == pytest.approx(first + 0.1 / (3 * (1 + 1e-8)))
    np.testing.assert_array_equal(param.grad, [-1])


def test_adam_tracks_separate_moments_with_one_step_number():
    a = nn.Parameter(np.zeros(1))
    b = nn.Parameter(np.zeros(1))
    optimizer = optim.Adam([a, b], lr=1, beta1=0.5, beta2=0.25, eps=0.1)

    a.grad[:] = 2
    optimizer.step()
    np.testing.assert_allclose(a.data, [-2 / 2.1])
    np.testing.assert_array_equal(b.data, [0])

    a.grad[:] = 0
    b.grad[:] = -3
    optimizer.step()
    np.testing.assert_allclose(a.data, [-2 / 2.1 - (2 / 3) / (np.sqrt(0.8) + 0.1)])
    np.testing.assert_allclose(b.data, [2 / (np.sqrt(7.2) + 0.1)])


@pytest.mark.parametrize(
    "options", [{"lr": 0}, {"beta1": 1}, {"beta2": -0.1}, {"eps": 0}]
)
def test_adam_rejects_invalid_hyperparameters(options):
    with pytest.raises(ValueError):
        optim.Adam(nn.Linear(1, 1).parameters(), **options)
