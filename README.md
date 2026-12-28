# Identification of a Classical Dynamical System Using an Elman Network

![Python](https://img.shields.io/badge/Python-3-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)

An Elman recurrent neural network learns to imitate a nonlinear discrete-time system from its input signal alone. The same model is written from scratch three times: in **NumPy**, **PyTorch** and **TensorFlow**.

## The plant

The system to be identified is

$$
y(k+1) = \frac{y(k)\,y(k-1)\,\big(y(k)+2.5\big)}{1+y(k)^2+y(k-1)^2} + u(k)
$$

with zero initial conditions. The network receives only `u(k)` and predicts `y(k+1)`. It never sees past plant outputs, so it has to keep the system's memory in its own hidden state.

## The network

$$
\begin{aligned}
o_1(k) &= \tanh\big(W_x\,u(k) + W_c\,o_1(k-1) + b_1\big), \qquad o_1(-1)=0 \\
o_2(k) &= W_y\,o_1(k) + b_2 \\
E &= \tfrac{1}{2}\,\mathrm{mean}\big(o_2 - y_{\text{desired}}\big)^2
\end{aligned}
$$

- 1 input, 24 hidden units (by default), 1 linear output
- The context layer holds the previous hidden output
- Training is full-batch, through the whole sequence, with Adam and gradient norm clipping at 1.0
- The learning rate drops to 40% of its initial value at 40% of the epochs, and to 10% at 75%

The NumPy version computes backpropagation through time by hand. The PyTorch and TensorFlow versions use automatic differentiation, without the built-in RNN layers.

## Project structure

```
.
├── elman_numpy.py                    # Elman class: forward pass, BPTT, Adam
├── elman_numpy_identification.py     # NumPy training and evaluation
├── elman_pytorch_identification.py   # PyTorch training and evaluation
├── elman_tensorflow_identification.py  # TensorFlow training and evaluation
├── utils.py                          # plant, data generation, LR schedule, plotting
└── plots/                            # result figures
```

## Installation

```bash
git clone https://github.com/<your-username>/Identification-of-Classical-Dynamical-System-Using-Elman-Network.git
cd Identification-of-Classical-Dynamical-System-Using-Elman-Network
pip install numpy matplotlib
pip install torch        # for the PyTorch version
pip install tensorflow   # for the TensorFlow version
```

## Usage

```bash
python elman_numpy_identification.py
python elman_pytorch_identification.py
python elman_tensorflow_identification.py
```

Each script prints the training error and test MSEs, saves a figure, and reports the largest eigenvalue magnitude of `Wc` as a stability check on the context weights.

| Argument | Default | Description |
|---|---|---|
| `--T-train` | `150` | Length of each training sequence |
| `--n-seq` | `128` | Number of training sequences |
| `--n-hid` | `24` | Number of hidden units |
| `--epochs` | `10000` | Number of training epochs |
| `--lr` | `0.005` | Initial learning rate |
| `--seed` | `1` | Random seed (see note below) |
| `--train-plot-path` | `./plots` | Folder for the result figure |

In the PyTorch and TensorFlow versions, `--seed` controls both the initial weights and the training data. In the NumPy version it controls only the training data; the weight seed is fixed in `elman_numpy.py`.

Example:

```bash
python elman_pytorch_identification.py --n-hid 32 --epochs 5000 --seed 2
```

Running with the default plot folder overwrites the figures in `plots/`.

## Data

Training inputs are a random mix of single sinusoids, sums of two sinusoids, and piecewise-constant signals. The first training sequence is always `sin(2πk/25)`.

Each model is tested on 300 steps of three inputs:

1. `sin(2πk/25)`, which is part of the training set
2. `sin(2πk/25) + sin(2πk/10)`, not used in training
3. `0.8 sin(2πk/17)`, not used in training

## Results

Test MSE, as shown in the figures in `plots/`:

| Input | NumPy | PyTorch | TensorFlow |
|---|---|---|---|
| `sin(2πk/25)` | 3.91e-4 | 3.65e-4 | 2.10e-4 |
| `sin(2πk/25) + sin(2πk/10)` | 1.11e-2 | 1.74e-2 | 5.39e-3 |
| `0.8 sin(2πk/17)` | 9.19e-4 | 5.64e-4 | 1.32e-3 |

Results differ between versions partly because each library generates different initial weights, so this table is not a ranking of the frameworks.

### NumPy
<img src="./plots/elman_numpy.png" alt="NumPy results" width="600">

### PyTorch
<img src="./plots/elman_pytorch.png" alt="PyTorch results" width="600">

### TensorFlow
<img src="./plots/elman_tensorflow.png" alt="TensorFlow results" width="600">

## License

This project is licensed under the [MIT License](https://choosealicense.com/licenses/mit/).  