"""
Elman network from scratch in TensorFlow:
    net1(k) = Wc @ xc(k) + Wx @ u(k) + b1 ,   xc(k) = o1(k-1),  xc(0) = 0
    o1(k)   = tanh(net1(k))
    o2(k)   = Wy @ o1(k) + b2                 (linear output)
    E       = 1/2 mean (o2 - y_desired)^2
"""
import os
import argparse

import numpy as np
import tensorflow as tf

from utils import plant, make_sequences, get_lr, report

TRAIN_PLOT_PATH = "./plots"


def init():
    parser = argparse.ArgumentParser(description="Train Elman network (TensorFlow implementation)")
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
    Y = plant(U)[:, 1:args.T_train + 1]                             # y(k+1) target for input u(k)
    return U[..., None].astype("float32"), Y[..., None].astype("float32")


def elman(u, params):
    """u: (B,T,n_in) -> (B,T,n_out). Context layer = previous hidden output."""
    Wx, Wc, b1, Wy, b2 = params
    B, T = u.shape[0], u.shape[1]
    xc = tf.zeros([B, Wc.shape[0]])                 # context initialised to 0
    outs = []
    for k in range(T):
        o1 = tf.tanh(xc @ Wc + u[:, k] @ Wx + b1)
        outs.append(o1 @ Wy + b2)
        xc = o1                                     # z^-1 : feed hidden output back
    return tf.stack(outs, axis=1)


def train(args):
    tf.random.set_seed(args.seed)
    U, Y = make_data(args)
    U, Y = tf.constant(U), tf.constant(Y)           # (B,T,1)
    n_in, n_hid, n_out = 1, args.n_hid, 1

    Wx = tf.Variable(tf.random.normal([n_in, n_hid]) * 0.5)
    Wc = tf.Variable(tf.random.normal([n_hid, n_hid]) * 0.6 / n_hid ** 0.5)
    b1 = tf.Variable(tf.zeros([1, n_hid]))
    Wy = tf.Variable(tf.random.normal([n_hid, n_out]) / n_hid ** 0.5)
    b2 = tf.Variable(tf.zeros([1, n_out]))
    params = [Wx, Wc, b1, Wy, b2]

    # Adam
    m = [tf.Variable(tf.zeros_like(p)) for p in params]
    v = [tf.Variable(tf.zeros_like(p)) for p in params]
    t_step = tf.Variable(0.0)

    @tf.function
    def train_step(u, y, lr):
        with tf.GradientTape() as tape:
            loss = 0.5 * tf.reduce_mean(tf.square(elman(u, params) - y))
        grads = tape.gradient(loss, params)
        grads, _ = tf.clip_by_global_norm(grads, 1.0)
        t_step.assign_add(1.0)
        for p, g, mi, vi in zip(params, grads, m, v):
            mi.assign(0.9 * mi + 0.1 * g)
            vi.assign(0.999 * vi + 0.001 * g * g)
            p.assign_sub(lr * (mi / (1 - 0.9 ** t_step)) / (tf.sqrt(vi / (1 - 0.999 ** t_step)) + 1e-8))
        return loss

    log_every = max(1, args.epochs // 10)
    hist = []
    for ep in range(args.epochs):
        lr = get_lr(ep, args.epochs, args.lr)
        hist.append(float(train_step(U, Y, tf.constant(lr, dtype=tf.float32))))
        if ep % log_every == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:5d}  E = {hist[-1]:.3e}", flush=True)
    return params, hist


def run(args):
    params, hist = train(args)

    def predict(u):
        x = tf.constant(u[None, :, None].astype("float32"))
        return elman(x, params).numpy()[0, :, 0]

    os.makedirs(args.train_plot_path, exist_ok=True)
    report(predict, hist, f"{args.train_plot_path}/elman_tensorflow.png", "Elman scratch (TensorFlow)")
    print("max |eig(Wc)| =", np.abs(np.linalg.eigvals(params[1].numpy())).max())


if __name__ == "__main__":
    run(init())