from copy import deepcopy

import numpy as np

from tinynn import nn
from tinynn.losses import MSELoss


def build_model(hidden_sizes, seed):
    """Build a scalar regressor using one random stream for all layers."""
    rng = np.random.default_rng(seed)
    layers = []
    inputs = 1
    for width in hidden_sizes:
        layers.append(nn.Linear(inputs, width, rng=rng))
        layers.append(nn.Tanh())
        inputs = width
    layers.append(nn.Linear(inputs, 1, rng=rng))
    return nn.Sequential(*layers)


def mse_curve(model, history, x, y, mean, scale):
    """Evaluate snapshots in original units while preserving the trained model."""
    probe = deepcopy(model)
    parameters = probe.parameters()
    criterion = MSELoss()
    target = ((y - mean) / scale).reshape(-1, 1)
    errors = []
    for _, snapshot in history:
        for param, values in zip(parameters, snapshot, strict=True):
            param.data[:] = values
        errors.append(criterion.forward(probe.forward(x), target) * scale**2)
    return errors
