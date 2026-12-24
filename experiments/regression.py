import numpy as np

from tinynn import nn, optim
from tinynn.losses import MSELoss


def fit(model, optimizer, x, y, *, epochs, batch_size, rng) -> list[float]:
    """Train on shuffled mini-batches and record the mean half-MSE per epoch."""
    if len(x) == 0 or len(x) != len(y):
        raise ValueError("Expected the same positive number of inputs and targets")
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("Epoch count and batch size must be positive")

    criterion = MSELoss()
    indices = np.arange(len(x))
    history = []
    for _ in range(epochs):
        rng.shuffle(indices)
        total_loss = 0.0
        for start in range(0, len(x), batch_size):
            batch = indices[start : start + batch_size]
            prediction = model.forward(x[batch])
            loss = 0.5 * criterion.forward(prediction, y[batch])
            model.backward(0.5 * criterion.backward())
            optimizer.step()
            total_loss += loss * len(batch)
        history.append(total_loss / len(x))
    return history


def train_predict(x_train, y_train, x_eval, hidden_sizes, lr, *, epochs, batch_size):
    """Fit a fresh network and return predictions in the original target units."""
    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0)
    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    if np.any(x_std == 0) or np.any(y_std == 0):
        raise ValueError("Standardization requires nonconstant training columns")

    rng = np.random.RandomState(42)
    layers = []
    inputs = x_train.shape[1]
    for width in hidden_sizes:
        layers.append(nn.Linear(inputs, width, rng=rng))
        layers.append(nn.ReLU())
        inputs = width
    layers.append(nn.Linear(inputs, 1, rng=rng))
    model = nn.Sequential(*layers)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = fit(
        model,
        optimizer,
        (x_train - x_mean) / x_std,
        (y_train - y_mean) / y_std,
        epochs=epochs,
        batch_size=batch_size,
        rng=rng,
    )
    prediction = model.forward((x_eval - x_mean) / x_std)
    return prediction * y_std + y_mean, history


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Evaluate housing prices in their original units, with MAPE as a fraction."""
    if target.shape != prediction.shape:
        raise ValueError("Expected predictions and targets of the same shape")
    error = prediction - target
    mse = np.mean(error**2)
    return {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(np.mean(np.abs(error))),
        "MAPE": float(np.mean(np.abs(error / target))),
        "R2": float(1 - mse / np.var(target)),
    }
