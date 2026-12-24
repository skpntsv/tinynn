import numpy as np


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
