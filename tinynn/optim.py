from collections.abc import Iterable

import numpy as np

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


class Adam:
    """Scale updates using moving averages of gradients and squared gradients."""

    def __init__(
        self,
        parameters: Iterable[Parameter],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        if lr <= 0 or eps <= 0:
            raise ValueError("Learning rate and epsilon must be positive")
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("Both beta values must be in [0, 1)")
        self.parameters = tuple(parameters)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]

    def step(self) -> None:
        self.t += 1
        for param, m, v in zip(self.parameters, self.m, self.v):
            m *= self.beta1
            m += (1 - self.beta1) * param.grad
            v *= self.beta2
            v += (1 - self.beta2) * param.grad**2

            # Correct the bias from starting both averages at zero.
            m_hat = m / (1 - self.beta1**self.t)
            v_hat = v / (1 - self.beta2**self.t)
            param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
