"""
Elman network from scratch in PyTorch:
    net1(k) = Wc @ xc(k) + Wx @ u(k) + b1 ,   xc(k) = o1(k-1),  xc(0) = 0
    o1(k)   = tanh(net1(k))
    o2(k)   = Wy @ o1(k) + b2                 (linear output)
    E       = 1/2 mean (o2 - y_desired)^2
"""
import os
import argparse

import numpy as np
import torch

from utils import plant, make_sequences, get_lr, report

TRAIN_PLOT_PATH = "./plots"


def init():
    parser = argparse.ArgumentParser(description="Train Elman network (PyTorch implementation)")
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
                        help="seed for the weights and training sequences.")
    parser.add_argument("--train-plot-path", 
                        type=str, 
                        default=TRAIN_PLOT_PATH,
                        help="path to save plot result of train.")
    
    return parser.parse_args()


def make_data(args):
    U = make_sequences(args.n_seq, args.T_train, seed=args.seed)
    Y = plant(U)[:, 1:args.T_train + 1]            # y(k+1) target for input u(k)
    return U[..., None].astype("float32"), Y[..., None].astype("float32")


def elman(u, params):
    """u: (B,T,n_in) -> (B,T,n_out). Context layer = previous hidden output."""
    Wx, Wc, b1, Wy, b2 = params
    B, T, _ = u.shape
    xc = torch.zeros(B, Wc.shape[0])                # context initialised to 0
    outs = []
    for k in range(T):
        o1 = torch.tanh(xc @ Wc + u[:, k] @ Wx + b1)
        outs.append(o1 @ Wy + b2)
        xc = o1                                     # z^-1 : feed hidden output back
    return torch.stack(outs, dim=1)


class Adam:
    def __init__(self, ps, b=(0.9, 0.999), eps=1e-8):
        self.ps, self.b, self.eps, self.t = ps, b, eps, 0
        self.m = [torch.zeros_like(p) for p in ps]
        self.v = [torch.zeros_like(p) for p in ps]

    @torch.no_grad()
    def step(self, lr):
        self.t += 1
        for p, m, v in zip(self.ps, self.m, self.v):
            m.mul_(self.b[0]).add_(p.grad, alpha=1 - self.b[0])
            v.mul_(self.b[1]).addcmul_(p.grad, p.grad, value=1 - self.b[1])
            p -= lr * (m / (1 - self.b[0] ** self.t)) / ((v / (1 - self.b[1] ** self.t)).sqrt() + self.eps)
            p.grad = None


def train(args):
    torch.manual_seed(args.seed)
    U, Y = make_data(args)
    U, Y = torch.from_numpy(U), torch.from_numpy(Y)    # (B,T,1)
    n_in, n_hid, n_out = 1, args.n_hid, 1

    Wx = (torch.randn(n_in, n_hid) * 0.5).requires_grad_()
    Wc = (torch.randn(n_hid, n_hid) * 0.6 / n_hid ** 0.5).requires_grad_()
    b1 = torch.zeros(1, n_hid, requires_grad=True)
    Wy = (torch.randn(n_hid, n_out) / n_hid ** 0.5).requires_grad_()
    b2 = torch.zeros(1, n_out, requires_grad=True)
    params = [Wx, Wc, b1, Wy, b2]

    opt = Adam(params)
    log_every = max(1, args.epochs // 10)
    hist = []
    for ep in range(args.epochs):
        lr = get_lr(ep, args.epochs, args.lr)
        loss = 0.5 * ((elman(U, params) - Y) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(lr)
        hist.append(loss.item())
        if ep % log_every == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:5d}  E = {hist[-1]:.3e}", flush=True)
    return params, hist


def run(args):
    params, hist = train(args)

    def predict(u):
        with torch.no_grad():
            x = torch.tensor(u[None, :, None], dtype=torch.float32)
            return elman(x, params)[0, :, 0].numpy()

    os.makedirs(args.train_plot_path, exist_ok=True)
    report(predict, hist, f"{args.train_plot_path}/elman_pytorch.png", "Elman scratch (PyTorch)")
    Wc = params[1].detach().numpy()
    print("max |eig(Wc)| =", np.abs(np.linalg.eigvals(Wc)).max())


if __name__ == "__main__":
    run(init())