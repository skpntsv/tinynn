import numpy as np


class Parameter:
    """A trainable array and the gradient from the latest backward pass."""

    def __init__(self, data: np.ndarray):
        self.data = data
        self.grad = np.zeros_like(data)


class Linear:
    """Apply y = x @ weight.T + bias to a batch of rows."""

    def __init__(self, in_features: int, out_features: int, *, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        # Draw in input order, then store one row per output neuron.
        weights = rng.uniform(-1, 1, (in_features, out_features))
        self.weight = Parameter(weights.T)
        self.bias = Parameter(np.zeros(out_features))
        self._x = None

    def parameters(self) -> tuple[Parameter, Parameter]:
        return self.weight, self.bias

    def forward(self, x: np.ndarray) -> np.ndarray:
        in_features = self.weight.data.shape[1]
        if x.ndim != 2 or x.shape[1] != in_features:
            raise ValueError(f"Expected x of shape (batch, {in_features}), got {x.shape}")

        self._x = x
        return x @ self.weight.data.T + self.bias.data

    def backward(self, dy: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("Call forward before backward")
        expected = (self._x.shape[0], self.weight.data.shape[0])
        if dy.shape != expected:
            raise ValueError(f"Expected dy of shape {expected}, got {dy.shape}")

        # Promote integer gradients before the products and sums can overflow.
        dy = dy.astype(self.weight.data.dtype, copy=False)
        self.weight.grad[:] = dy.T @ self._x
        self.bias.grad[:] = dy.sum(axis=0)
        return dy @ self.weight.data


class _Activation:
    def __init__(self):
        self._output = None

    def parameters(self) -> tuple[()]:
        return ()

    def _check_input(self, x: np.ndarray) -> None:
        if x.ndim != 2:
            raise ValueError(f"Expected x of shape (batch, features), got {x.shape}")

    def _output_for_backward(self, dy: np.ndarray) -> np.ndarray:
        if self._output is None:
            raise RuntimeError("Call forward before backward")
        if dy.shape != self._output.shape:
            raise ValueError(
                f"Expected dy of shape {self._output.shape}, got {dy.shape}"
            )
        return self._output


class Sigmoid(_Activation):
    """Apply the logistic sigmoid to each element."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._check_input(x)

        # A nonpositive exponent keeps the exponential bounded by 1.
        x = x.astype(float, copy=False)
        z = np.exp(-np.abs(x))
        self._output = np.where(x < 0, z, 1.0) / (1.0 + z)
        return self._output

    def backward(self, dy: np.ndarray) -> np.ndarray:
        y = self._output_for_backward(dy)
        return dy * y * (1 - y)


class Tanh(_Activation):
    """Apply the hyperbolic tangent to each element."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._check_input(x)
        self._output = np.tanh(x, dtype=float)
        return self._output

    def backward(self, dy: np.ndarray) -> np.ndarray:
        y = self._output_for_backward(dy)
        return dy * (1 - y**2)


class ReLU(_Activation):
    """Keep positive values and use a zero derivative at zero."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._check_input(x)
        self._output = np.maximum(x, 0)
        return self._output

    def backward(self, dy: np.ndarray) -> np.ndarray:
        y = self._output_for_backward(dy)
        return dy * (y > 0)


class Sequential:
    """Chain layers and propagate gradients in reverse order."""

    def __init__(self, *layers):
        if not layers:
            raise ValueError("Expected at least one layer")
        self.layers = layers

        # A second use would overwrite the first forward pass's cache.
        seen = set()
        pending = list(layers)
        while pending:
            layer = pending.pop()
            if id(layer) in seen:
                raise ValueError("Use a separate layer instance at each position")
            seen.add(id(layer))
            if isinstance(layer, Sequential):
                pending.extend(layer.layers)

    def parameters(self) -> tuple[Parameter, ...]:
        return tuple(param for layer in self.layers for param in layer.parameters())

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dy: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            dy = layer.backward(dy)
        return dy

    def fit(self, x, y, criterion, optimizer, *, epochs: int, history_every: int = 100):
        """Take one full-batch step per epoch and return (epoch, parameters) snapshots."""
        if epochs <= 0 or history_every <= 0:
            raise ValueError("Epoch count and snapshot interval must be positive")

        def snapshot():
            return tuple(param.data.copy() for param in self.parameters())

        history = [(0, snapshot())]
        for epoch in range(1, epochs + 1):
            prediction = self.forward(x)
            criterion.forward(prediction, y)
            self.backward(criterion.backward())
            optimizer.step()
            if epoch % history_every == 0 or epoch == epochs:
                history.append((epoch, snapshot()))
        return history
