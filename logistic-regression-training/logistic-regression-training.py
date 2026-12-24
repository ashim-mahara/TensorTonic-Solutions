import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))


def calculate_bce_loss(y_hat: np.array, y: np.array):
    return -(np.sum(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)  )) / y.shape[0]

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    num_examples = X.shape[0]
    num_features = X.shape[1]
    W = np.zeros(num_features)
    b = 0.0
    
    for i in range(steps):
        y_hat = _sigmoid(X @ W + b)

        #loss = calculate_bce_loss(y_hat, y)
        
        grad_w = (X.T @ (y_hat - y)) / num_examples
        grad_b = np.mean(y_hat - y)

        W = W - lr * grad_w
        b = b - lr * grad_b
        
    return W, b
