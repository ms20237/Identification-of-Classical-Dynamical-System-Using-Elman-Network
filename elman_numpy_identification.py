import os
import argparse

import numpy as np

from elman_numpy import Elman
from utils import plant, make_sequences, get_lr, report

TRAIN_PLOT_PATH = "./plots"


def init():
    parser = argparse.ArgumentParser(description="Train Elman network(numpy implementation)")
    parser.add_argument("--T-train", 
                        type=int, 
                        default=150,
                        help="training sequence length.")
    parser.add_argument("--n-seq", 
                        type=int, 
                        default=128,
                        help="number of training sequences.")
    parser.add_argument("--n-hid", 
                        type=int, 
                        default=24,
                        help="number of hidden units.")
    parser.add_argument("--epochs", 
                        type=int, 
                        default=10000)
    parser.add_argument("--lr",
                        type=float, 
                        default=5e-3,
                        help="initial learning rate (decays at 40%% and 75%% of epochs).")
    parser.add_argument("--seed", 
                        type=int, 
                        default=1,
                        help="seed for the numpy RNG.")
    parser.add_argument("--train-plot-path", 
                        type=str, 
                        default=TRAIN_PLOT_PATH,
                        help="path to save plot result of train.")
    
    return parser.parse_args()


# train
def train(args):
    U = make_sequences(args.n_seq, args.T_train, seed=args.seed)
    Ytar = plant(U)[:, 1:args.T_train + 1][..., None]   # y(k+1) target for input u(k)
    Uin = U[..., None]

    net = Elman(1, args.n_hid, 1)
    log_every = max(1, args.epochs // 10)
    hist = []
    for ep in range(args.epochs):
        lr = get_lr(ep, args.epochs, args.lr)
        hist.append(net.train_step(Uin, Ytar, lr))
        if ep % log_every == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:5d}  E = {hist[-1]:.3e}")
    return net, hist


def run(args):
    net, hist = train(args)

    def predict(u):
        O, _ = net.run(u[None, :, None])
        return O[0, :, 0]

    os.makedirs(args.train_plot_path, exist_ok=True)
    report(predict, hist, f"{args.train_plot_path}/elman_numpy.png", "Elman network")

    # stability of the context weights (|lambda(Wc)| < 1)
    lam = np.abs(np.linalg.eigvals(net.Wc))
    print("max |eig(Wc)| =", lam.max())


if __name__ == "__main__":
    args = init()
    run(args)


