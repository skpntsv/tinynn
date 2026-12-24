import numpy as np
import pytest

from tinynn.losses import MSELoss


def test_mse_value_and_gradient():
    criterion = MSELoss()
    prediction = np.array([[3.0], [1.0]])
    target = np.array([[2.0], [4.0]])

    assert criterion.forward(prediction, target) == 5
    np.testing.assert_array_equal(criterion.backward(), [[1], [-3]])

    assert criterion.forward(target, target) == 0
    np.testing.assert_array_equal(criterion.backward(), np.zeros_like(target))


def test_mse_avoids_integer_overflow():
    criterion = MSELoss()
    prediction = np.array([[100]], dtype=np.int8)
    target = np.array([[-100]], dtype=np.int8)

    assert criterion.forward(prediction, target) == 40000
    np.testing.assert_array_equal(criterion.backward(), [[400]])


def test_mse_rejects_broadcasting():
    with pytest.raises(ValueError):
        MSELoss().forward(np.ones((2, 1)), np.ones(2))


@pytest.mark.parametrize("shape", [(2,), (0, 1), (2, 0)])
def test_mse_requires_nonempty_matrices(shape):
    with pytest.raises(ValueError):
        MSELoss().forward(np.ones(shape), np.ones(shape))


def test_backward_requires_forward():
    with pytest.raises(RuntimeError, match="forward"):
        MSELoss().backward()


def test_mse_gradient_for_multiple_outputs():
    criterion = MSELoss()
    prediction = np.array([[2.0, 1.0], [0.0, 2.0], [4.0, -1.0]])
    target = np.array([[1.0, 2.0], [0.0, 0.0], [1.0, 1.0]])

    assert criterion.forward(prediction, target) == pytest.approx(19 / 6)
    gradient = criterion.backward()

    step = 1e-5
    numerical = np.empty_like(prediction)
    for index in np.ndindex(prediction.shape):
        delta = np.zeros_like(prediction)
        delta[index] = step
        plus = criterion.forward(prediction + delta, target)
        minus = criterion.forward(prediction - delta, target)
        numerical[index] = (plus - minus) / (2 * step)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-7, atol=1e-9)
