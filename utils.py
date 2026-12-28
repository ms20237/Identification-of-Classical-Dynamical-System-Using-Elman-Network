import numpy as np


def get_lr(ep, epochs, lr0):
    if ep < 0.40 * epochs:
        return lr0
    if ep < 0.75 * epochs:
        return lr0 * 0.4
    return lr0 * 0.1


def plant(u):
    """u: (B,T). returns y of shape (B,T+1); y[:,k+1] is the response to u[:,k]."""
    u = np.atleast_2d(u)
    B, T = u.shape
    y = np.zeros((B, T + 1))
    for k in range(1, T):
        y[:, k + 1] = y[:, k] * y[:, k - 1] * (y[:, k] + 2.5) / (1 + y[:, k] ** 2 + y[:, k - 1] ** 2) + u[:, k]
    return y


def make_sequences(n_seq, T, seed=1):
    rng = np.random.default_rng(seed)
    k = np.arange(T)
    U = []
    for _ in range(n_seq):
        kind = rng.integers(0, 3)
        if kind == 0:
            u = rng.uniform(0.4, 1.4) * np.sin(2 * np.pi * k / rng.uniform(6, 40) + rng.uniform(0, 6.28))
        elif kind == 1:
            u = (rng.uniform(0.2, 0.9) * np.sin(2 * np.pi * k / rng.uniform(6, 40) + rng.uniform(0, 6.28))
                 + rng.uniform(0.2, 0.9) * np.sin(2 * np.pi * k / rng.uniform(6, 40) + rng.uniform(0, 6.28)))
        else:
            u = rng.uniform(-1.2, 1.2, T // 12 + 1).repeat(12)[:T]
        U.append(u)
    U = np.array(U)
    U[0] = np.sin(2 * np.pi * k / 25)          # the exercise input is always in the training set
    return U


def train_data(n_seq=128, T=150):
    U = make_sequences(n_seq, T)
    Y = plant(U)[:, 1:T + 1]
    return U[..., None].astype("float32"), Y[..., None].astype("float32")


def test_inputs():
    k = np.arange(300)
    return {
        "u = sin(2πk/25)  (exercise input)": np.sin(2 * np.pi * k / 25),
        "u = sin(2πk/25) + sin(2πk/10)  (unseen)": np.sin(2 * np.pi * k / 25) + np.sin(2 * np.pi * k / 10),
        "u = 0.8 sin(2πk/17)  (unseen)": 0.8 * np.sin(2 * np.pi * k / 17),
    }


def report(predict, hist, out_png, title):
    """predict(u: (T,)) -> (T,) network output. Prints MSEs and saves the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tests = test_inputs()
    fig, axes = plt.subplots(len(tests) + 1, 1, figsize=(10, 11))
    for ax, (name, u) in zip(axes, tests.items()):
        yt = plant(u)[0, 1:len(u) + 1]
        yh = predict(u)
        mse = float(np.mean((yt - yh) ** 2))
        print(f"{name}:  MSE = {mse:.3e}")
        ax.plot(yt, "k", label="plant y(k+1)")
        ax.plot(yh, "r--", label=title)
        ax.set_title(f"{name}    MSE = {mse:.2e}")
        ax.legend(loc="upper right"); ax.grid(alpha=.3)
    axes[-1].semilogy(hist); axes[-1].grid(alpha=.3)
    axes[-1].set_title("Training error E"); axes[-1].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(out_png, dpi=130)
