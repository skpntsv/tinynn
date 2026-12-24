from collections.abc import Iterable

from .nn import Parameter


class SGD:
    """Take a step opposite to the current gradient."""

    def __init__(self, parameters: Iterable[Parameter], lr: float = 0.01):
        if lr <= 0:
            raise ValueError("Learning rate must be positive")
        self.parameters = tuple(parameters)
        self.lr = lr

    def step(self) -> None:
        for param in self.parameters:
            param.data -= self.lr * param.grad
