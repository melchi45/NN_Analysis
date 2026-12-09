# 1. MLP and back-propagation: the theory behind the classic code

This chapter writes down, as equations, **what the starting point of the repository computes**. That starting point is `classic/include/nn_classic/`, the neural network code of the original MFC application. The later chapters extend it to an LLM, but they keep reusing the same three ingredients: the forward equation, the loss, and the chain rule (back-propagation).

---

## 1.1 A single neuron: weighted sum and activation

A neuron takes an input vector $x \in \mathbb{R}^n$ and computes[^rosenblatt]

$$
z = \sum_{i=1}^{n} w_i x_i + b, \qquad a = f(z)
$$

- $w_i$: weights, $b$: bias
- $f$: the activation (transfer) function. The classic code uses the sigmoid:

$$
\sigma(z) = \frac{1}{1+e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,(1-\sigma(z))
$$

| Equation | Classic code |
|---|---|
| $z=\sum w_i x_i$ | `Feed_Forward_Node::Run()`: sums `Weighted_In_Value()` over the input links |
| $f(z)$ | `BP_Node::Transfer_Function()` = `1/(1+exp(-value))` |
| $w_i$ | `value[WEIGHT]` of a `BP_Link` |

> The classic `BackProp_Network` has no bias node (only the ADALINE network has a `Bias_Node`)[^widrow], so every decision boundary must pass through the origin. The tensor `Linear` layer includes a bias by default.

### What one neuron cannot do
The decision boundary of one neuron, $w^\top x + b = 0$, is a hyperplane (a straight line in 2-D). Data such as `data/cross.dat`, where the two classes are mixed in an X shape, cannot be separated by one neuron. This is why hidden layers are needed.[^minsky][^cybenko]

---

## 1.2 Multi-layer perceptron (MLP)

With $a^{(l)}$ the output of layer $l$ (and $a^{(0)}=x$):

$$
z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = f\!\left(z^{(l)}\right)
$$

$W^{(l)}$ is an (outputs × inputs) matrix. For example, the default iris setting `4,5,3` is

```
4 inputs ──W1(5×4)──▶ 5 hidden (sigmoid) ──W2(3×5)──▶ 3 outputs (sigmoid)
```

The classic code represents this matrix with **one `BP_Link` object per element** and one `BP_Hidden_Node` / `BP_Output_Node` object per neuron. The objects are connected through the `LList` linked list (`BackProp_Network::Create_Network()`).

---

## 1.3 Loss function (MSE)

For a one-hot target vector $t$ (for iris, e.g. `1 0 0`) the classic error is the squared error

$$
L = \frac{1}{2}\sum_k \left(a_k - t_k\right)^2
$$

---

## 1.4 Gradient descent

To reduce the loss, every weight takes a small step against its gradient:

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}
$$

$\eta$ is the learning rate (0.45 by default in the classic dialog).

---

## 1.5 Deriving back-propagation

To apply the chain rule, define the **error signal** of each neuron[^werbos][^rumelhart], $\delta = \partial L / \partial z$.

**Output layer** ($a_k = \sigma(z_k)$):

$$
\delta_k = \frac{\partial L}{\partial a_k}\frac{\partial a_k}{\partial z_k} = (a_k - t_k)\, a_k (1-a_k)
$$

**Hidden layer**: hidden neuron $j$ influences every neuron $k$ of the next layer, so

$$
\delta_j = \Big(\sum_k w_{kj}\,\delta_k\Big)\, a_j (1-a_j)
$$

**Weight gradient**:

$$
\frac{\partial L}{\partial w_{kj}} = \delta_k \, a_j
$$

| Equation | Classic code |
|---|---|
| $\delta_k$ (output layer) | `BP_Output_Node::Compute_Error()`: `value*(1-value)*(target - value)` (stores $-\delta$) |
| $\sum_k w_{kj}\delta_k$ | `BP_Hidden_Node::Compute_Error()`: sums `Weighted_Out_Error()` over the output links |
| $\Delta w = \eta\,\delta\,a$ | `BP_Output_Node::Learn()`: `delta = LEARNING_RATE * error * In_Value()` |
| Backward traversal | `BackProp_Network::Learn()`: `for (i = num_nodes-1; i >= first_hidden_node; i--)` |

The key point is that **the error flows backwards through the same weights that carried the signal forward**. This stays true all the way up to the transformer.

---

## 1.6 Momentum

`BP_Link::Update_Weight()` remembers the previous change:

$$
\Delta w_t = -\eta\, g_t + \mu\, \Delta w_{t-1}, \qquad w \leftarrow w + \Delta w_t
$$

$\mu$ is the momentum term (0.9 by default) and `value[DELTA]` holds $\Delta w_{t-1}$. Momentum damps oscillation in narrow, long valleys[^polyak][^rumelhart] and speeds up progress along them. The tensor version `nn::SGD` uses exactly the same equation (`src/optim.cpp`).

---

## 1.7 Online vs. epoch (batch) training

| Mode | Classic | Update | Tensor version |
|---|---|---|---|
| Online | `BP_Link` | after every pattern | `mlp_train --batch 1` |
| Epoch (batch) | `Epoch_BP_Link` | end of epoch, accumulated change / #patterns | `mlp_train --batch 0` (default, full batch) |
| Mini-batch | – | average gradient of B patterns | `mlp_train --batch 16` |

The original MFC application (`OScopeThread::Run`) used `Epoch_BP_Link`, so the defaults of `mlp_train` are also full batch, lr 0.45 and momentum 0.9. With the same hyper-parameters, online updates diverged (see chapter 6). An averaged mini-batch gradient keeps the meaning of the learning rate independent of the batch size and is the standard for LLM training.[^bengio2012]

---

## 1.8 Limits of the classic structure (why it has to change for an LLM)

| Aspect | Classic | Problem |
|---|---|---|
| Weight storage | one heap object (+ linked-list node) per link | 100 million weights would mean 100 million objects: tens of GB of memory and cache-unfriendly pointer chasing |
| Unit of computation | one neuron at a time | no SIMD, multi-core or GPU parallelism |
| Derivatives | hand-written per node type | hard to add new layers (attention, …) |
| Loss | sigmoid + MSE only | classifying over thousands of tokens needs softmax cross-entropy |
| Data | real-valued patterns | text needs tokenization and embeddings |

The next chapter rewrites the same equations **in matrix form**.

### Classic bugs fixed in stage 1
- `Base_Link::Save()` freed and re-allocated the value array right before writing it, so it saved uninitialized memory
- `Pattern(int,int,int,double*,double*)` allocated the input array twice and leaked memory
- `Pattern::Load()` only skipped `'\n'`, so a CRLF file read on Linux/macOS produced a garbage pattern at the end
- `Base_Node` / `Base_Link` had no virtual destructor (undefined behaviour when deleting derived objects)
- `Base.h` converted from CP949 to UTF-8; portability issues such as `#endif BASE` and missing `std::` fixed

---

### Footnotes

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^rosenblatt]: F. Rosenblatt, "The perceptron: A probabilistic model for information storage and organization in the brain," *Psychological Review* 65(6), 386–408, 1958.
[^widrow]: B. Widrow and M. E. Hoff, "Adaptive switching circuits," *IRE WESCON Convention Record*, Part 4, 96–104, 1960 (ADALINE, delta rule).
[^minsky]: M. Minsky and S. Papert, *Perceptrons*, MIT Press, 1969 (limits of single-layer networks).
[^cybenko]: G. Cybenko, "Approximation by superpositions of a sigmoidal function," *Mathematics of Control, Signals and Systems* 2, 303–314, 1989.
[^werbos]: P. J. Werbos, *Beyond Regression*, PhD thesis, Harvard University, 1974.
[^rumelhart]: D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors," *Nature* 323, 533–536, 1986.
[^polyak]: B. T. Polyak, "Some methods of speeding up the convergence of iteration methods," *USSR Computational Mathematics and Mathematical Physics* 4(5), 1–17, 1964.
[^bengio2012]: Y. Bengio, "Practical recommendations for gradient-based training of deep architectures," arXiv:1206.5533, 2012 (mini-batches, finite-difference gradient checking).
