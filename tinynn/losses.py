import numpy as np


class MSELoss:
    """Mean squared error over all samples and outputs."""

    def __init__(self):
        self._error = None

    def forward(self, prediction: np.ndarray, target: np.ndarray) -> float:
        if prediction.shape != target.shape:
            raise ValueError(
                f"Expected target shape {prediction.shape}, got {target.shape}"
            )
        if prediction.ndim != 2 or prediction.size == 0:
            raise ValueError("Expected nonempty arrays of shape (batch, outputs)")

        # Use floating-point subtraction to avoid integer overflow.
        self._error = np.subtract(prediction, target, dtype=float)
        return float(np.mean(self._error**2))

    def backward(self) -> np.ndarray:
        if self._error is None:
            raise RuntimeError("Call forward before backward")
        return 2 * self._error / self._error.size
