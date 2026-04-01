import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

def sigmoid(z):
    """Numerically stable sigmoid activation."""
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def forward(X, W1, b1, W2, b2):
    """
    forward pass for computing predictions
    """
    Z1    = X @ W1 + b1       # (n, hidden_size) — linear transform
    A1    = np.tanh(Z1)       # (n, hidden_size) — tanh squashes to (-1, +1)
    Z2    = A1 @ W2 + b2      # (n, 1)           — output pre-activation
    y_hat = sigmoid(Z2)       # (n, 1)           — probability of even digit
    cache = (Z1, A1, Z2)
    return y_hat, cache


def compute_loss(y_true, y_hat):
    """
    Binary cross-entropy loss.
    """
    eps   = 1e-7
    y_hat = np.clip(y_hat, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_hat) + (1 - y_true) * np.log(1 - y_hat))


def backward(X, y, y_hat, cache, W2):
    """
    computes gradeints for all 4 parameters using backprop
    """
    Z1, A1, Z2 = cache
    n = X.shape[0]

    delta2 = y_hat - y                           # (n, 1)
    dW2    = (1 / n) * (A1.T @ delta2)           # (hidden_size, 1)
    db2    = (1 / n) * np.sum(delta2, axis=0)    # (1,)

    delta1 = (delta2 @ W2.T) * (1 - A1 ** 2)    # (n, hidden_size)
    dW1    = (1 / n) * (X.T @ delta1)            # (784, hidden_size)
    db1    = (1 / n) * np.sum(delta1, axis=0)    # (hidden_size,)

    return {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}


def train(X, y, hidden_size=64, learning_rate=0.1, iterations=1000):
    """
    Training the neural network.
    """
    W1 = np.random.randn(784, hidden_size).astype(np.float32) * 0.01
    b1 = np.zeros(hidden_size, dtype=np.float32)
    W2 = np.random.randn(hidden_size, 1).astype(np.float32) * 0.01
    b2 = np.zeros(1, dtype=np.float32)

    losses = []

    for _ in range(iterations):
        y_hat, cache = forward(X, W1, b1, W2, b2)
        losses.append(float(compute_loss(y, y_hat)))

        grads = backward(X, y, y_hat, cache, W2)

        W1 -= learning_rate * grads['dW1']
        b1 -= learning_rate * grads['db1']
        W2 -= learning_rate * grads['dW2']
        b2 -= learning_rate * grads['db2']

    return W1, b1, W2, b2, losses


def gradient_check(X, y, W1, b1, W2, b2, param_name, i, j, epsilon=1e-7):
    """
    Comparing analytical gradient to numerical gradient for one element.
    """
    W1 = W1.astype(np.float64)
    b1 = b1.astype(np.float64)
    W2 = W2.astype(np.float64)
    b2 = b2.astype(np.float64)
    X  = X.astype(np.float64)
    y  = y.astype(np.float64)
    params   = {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}
    param    = params[param_name]
    y_hat, cache = forward(X, W1, b1, W2, b2)
    grads        = backward(X, y, y_hat, cache, W2)
    grad_map     = {'W1': grads['dW1'], 'b1': grads['db1'],
                    'W2': grads['dW2'], 'b2': grads['db2']}

    analytical = float(grad_map[param_name][i] if j is None else grad_map[param_name][i, j])

    if j is None:
        param[i] += epsilon
        loss_plus = compute_loss(y, forward(X, W1, b1, W2, b2)[0])
        param[i] -= 2 * epsilon
        loss_minus = compute_loss(y, forward(X, W1, b1, W2, b2)[0])
        param[i] += epsilon  # restore — skipping this corrupts the weights
    else:
        param[i, j] += epsilon
        loss_plus = compute_loss(y, forward(X, W1, b1, W2, b2)[0])
        param[i, j] -= 2 * epsilon
        loss_minus = compute_loss(y, forward(X, W1, b1, W2, b2)[0])
        param[i, j] += epsilon  # restore

    numerical  = (loss_plus - loss_minus) / (2 * epsilon)
    difference = abs(analytical - numerical)

    return analytical, numerical, difference


if __name__ == "__main__":
    import resource
    import platform
    import time

    def get_peak_memory_mb():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if platform.system() == 'Darwin':
            return usage.ru_maxrss / (1024 * 1024)
        return usage.ru_maxrss / 1024

    # load and preprocess MNIST
    print("loading MNIST... (first time takes 1-2 min, cached after that)")
    mnist    = fetch_openml('mnist_784', version=1, as_frame=False)
    X_all    = mnist.data.astype(np.float32) / 255.0      # normalize to [0,1]
    y_digits = mnist.target.astype(int)

    # binary labels: even = 1, odd = 0  —  shape (n,1) not (n,)
    y_all = (y_digits % 2 == 0).astype(np.float32).reshape(-1, 1)

    # spec says first 60k train, last 10k test, no shuffling
    X_train, X_test = X_all[:60000], X_all[60000:]
    y_train, y_test = y_all[:60000], y_all[60000:]

    print(f"train: {X_train.shape}   test: {X_test.shape}")
    print(f"label shape: {y_train.shape}   <- must be (60000, 1)")

    # gradient check on 100 samples 
    print("\n--- gradient check ---")
    X_gc, y_gc = X_train[:100], y_train[:100]

    np.random.seed(42)
    W1_gc = np.random.randn(784, 64).astype(np.float32) * 0.01
    b1_gc = np.zeros(64, dtype=np.float32)
    W2_gc = np.random.randn(64, 1).astype(np.float32) * 0.01
    b2_gc = np.zeros(1, dtype=np.float32)

    checks = [
        ('W1', 100, 30),
        ('W1', 500, 50),
        ('W2',  30,  0),
        ('b1',  10,  None),
    ]

    gc_diffs = {}
    print(f"{'param':<14}  {'analytical':>14}  {'numerical':>14}  {'|diff|':>12}")
    print("-" * 58)
    for pname, i, j in checks:
        a, n, d = gradient_check(X_gc, y_gc, W1_gc, b1_gc, W2_gc, b2_gc, pname, i, j)
        label   = f"{pname}[{i},{j}]"
        print(f"{label:<14}  {a:>14.8f}  {n:>14.8f}  {d:>12.2e}")
        key = f"{pname}_{i}" if j is None else f"{pname}_{i}_{j}"
        gc_diffs[key] = float(d)

    all_passed = all(v < 1e-5 for v in gc_diffs.values())
    print(f"\nall diffs < 1e-5: {all_passed}   <- must be True to pass")

    # train with 3 hidden sizes — spec requires 64, 128, 256
    results    = {}
    loss_curves = {}
    LR          = 0.1
    ITERS       = 1500   

    for hs in [64, 128, 256]:
        print(f"\ntraining hidden={hs}  lr={LR}  iters={ITERS}")
        np.random.seed(0)
        t0 = time.time()

        W1, b1, W2, b2, losses = train(
            X_train, y_train,
            hidden_size=hs,
            learning_rate=LR,
            iterations=ITERS
        )

        elapsed  = time.time() - t0
        peak_mem = get_peak_memory_mb()
        loss_curves[hs] = losses

        yh_train, _ = forward(X_train, W1, b1, W2, b2)
        yh_test,  _ = forward(X_test,  W1, b1, W2, b2)
        train_acc   = float(np.mean((yh_train > 0.5).astype(np.float32) == y_train))
        test_acc    = float(np.mean((yh_test  > 0.5).astype(np.float32) == y_test))

        print(f"  time={elapsed:.1f}s  loss={losses[-1]:.4f}  "
              f"train_acc={train_acc:.4f}  test_acc={test_acc:.4f}  mem={peak_mem:.1f}MB")

        results[str(hs)] = {
            "train_loss":     round(losses[-1], 4),
            "train_acc":      round(train_acc,  4),
            "test_acc":       round(test_acc,   4),
            "peak_memory_mb": round(peak_mem,   1)
        }

    # learning rate comparison at hidden_size=64
    print("\n--- learning rate comparison (hidden=64) ---")
    lr_curves = {}
    for lr in [0.1, 1.0]:
        np.random.seed(0)
        _, _, _, _, ll = train(X_train, y_train, hidden_size=64,
                               learning_rate=lr, iterations=ITERS)
        lr_curves[lr] = ll
        print(f"  lr={lr}  final loss={ll[-1]:.4f}")

    # plots — spec requires labeled axes + titles on all figures
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(lr_curves[0.1], color='steelblue', label='lr = 0.1')
    ax1.plot(lr_curves[1.0], color='tomato',    label='lr = 1.0')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Loss')
    ax1.set_title('Learning Rate Comparison (hidden size = 64)')
    ax1.legend()

    colors = ['seagreen', 'darkorange', 'mediumpurple']
    for hs, c in zip([64, 128, 256], colors):
        ax2.plot(loss_curves[hs], color=c, label=f'hidden = {hs}')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Loss')
    ax2.set_title('Hidden Layer Width Comparison (lr = 0.1)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('learning_curves.png', dpi=150)
    #plt.show()
    print("\nsaved  learning_curves.png")

    output = {
        "learning_rates_tested": [0.1, 1.0],
        "hidden_sizes_tested":   [64, 128, 256],
        "results": results,
        "gradient_check": {
            "W1_100_30": gc_diffs.get("W1_100_30", 0.0),
            "W1_500_50": gc_diffs.get("W1_500_50", 0.0),
            "W2_30_0":   gc_diffs.get("W2_30_0",   0.0),
            "b1_10":     gc_diffs.get("b1_10",     0.0),
        }
    }

    with open('results.json', 'w') as f:
        json.dump(output, f, indent=2)

    print("saved  results.json")
    print("\nready to zip and submit:")
    print("  zip project2_submission.zip neural_network.py results.json report.pdf")