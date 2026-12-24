import numpy as np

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
