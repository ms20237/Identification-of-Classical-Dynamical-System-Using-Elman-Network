import numpy as np
rng = np.random.default_rng(1)


# Elman network
class Elman:
    def __init__(self, n_in, n_hid, n_out):
        s = 1.0 / np.sqrt(n_hid)
        self.Wx = rng.normal(0, 1.0, (n_in, n_hid)) * 0.5
        self.Wc = rng.normal(0, 1.0, (n_hid, n_hid)) * s * 0.6
        self.b1 = np.zeros((1, n_hid))
        self.Wy = rng.normal(0, 1.0, (n_hid, n_out)) * s
        self.b2 = np.zeros((1, n_out))
        self.P = [self.Wx, self.Wc, self.b1, self.Wy, self.b2]
        self.m = [np.zeros_like(p) for p in self.P]
        self.v = [np.zeros_like(p) for p in self.P]
        self.t = 0
 
    def run(self, U):
        """U: (B,T,n_in). returns O (B,T,n_out) and hidden states H (B,T+1,n_hid), H[:,0]=context=0."""
        B, T, _ = U.shape
        n_hid = self.Wc.shape[0]
        H = np.zeros((B, T + 1, n_hid))
        for k in range(T):
            net1 = U[:, k] @ self.Wx + H[:, k] @ self.Wc + self.b1       # Wc*xc + Wx*x + b1
            H[:, k + 1] = np.tanh(net1)                                  # o1
        O = H[:, 1:] @ self.Wy + self.b2                                 # linear output
        return O, H
 
    def train_step(self, U, Y, lr, clip=1.0):
        B, T, _ = U.shape
        O, H = self.run(U)
        e = O - Y
        N = B * T
        dnet2 = e / N                                   # f2' = 1
        gWy = np.einsum("bth,bto->ho", H[:, 1:], dnet2)
        gb2 = dnet2.sum((0, 1))[None]
        dH_out = dnet2 @ self.Wy.T                      # (B,T,n_hid) dE/do1 from the output at each time
        gWx = np.zeros_like(self.Wx); gWc = np.zeros_like(self.Wc); gb1 = np.zeros_like(self.b1)
        carry = np.zeros((B, self.Wc.shape[0]))         # dE/do1(k) coming back from the future through Wc
        for k in reversed(range(T)):
            do1 = dH_out[:, k] + carry
            dnet1 = do1 * (1 - H[:, k + 1] ** 2)         # f1'(net1)
            gWx += U[:, k].T @ dnet1
            gWc += H[:, k].T @ dnet1                     # xc(k) = o1(k-1)
            gb1 += dnet1.sum(0, keepdims=True)
            carry = dnet1 @ self.Wc.T                    # recursive term  Wc * dx/dWc
        grads = [gWx, gWc, gb1, gWy, gb2]
        gn = np.sqrt(sum((g ** 2).sum() for g in grads))
        if gn > clip:
            grads = [g * clip / gn for g in grads]
        self.t += 1
        for j, (p, g) in enumerate(zip(self.P, grads)):
            self.m[j] = 0.9 * self.m[j] + 0.1 * g
            self.v[j] = 0.999 * self.v[j] + 0.001 * g * g
            p -= lr * (self.m[j] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[j] / (1 - 0.999 ** self.t)) + 1e-8)
        return 0.5 * np.mean(e ** 2)
 
 