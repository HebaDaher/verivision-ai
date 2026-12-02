# Mathematics guide

Each concept follows the same five parts: **equation**, **plain-language meaning**, **worked example**,
**where it lives in the code**, and **assumptions / limitations**. All worked examples were checked numerically.

Notation: an input image is $x$, its true class is $y \in \{1,\dots,K\}$ (here $K = 10$), the network outputs a
vector of **logits** $z = f_\theta(x) \in \mathbb{R}^K$ and probabilities $p = \mathrm{softmax}(z)$.

---

## 1. Matrix operations

**Equation.** A fully connected layer computes $h = Wx + b$, where $(Wx)_i = \sum_j W_{ij} x_j$.

**Meaning.** Each output is a weighted sum of all inputs plus a bias. Stacking many such sums in a matrix lets a
GPU compute them in parallel.

**Example.** $W = \begin{bmatrix}1 & 2\\ 0 & -1\end{bmatrix}$, $x = \begin{bmatrix}3\\1\end{bmatrix}$:
$Wx = \begin{bmatrix}1\cdot3 + 2\cdot1\\ 0\cdot3 - 1\cdot1\end{bmatrix} = \begin{bmatrix}5\\-1\end{bmatrix}$.

**Code.** `nn.Linear` layers in `src/models/custom_cnn.py` (e.g. `Linear(2048, 256)` has a $256\times2048$ weight matrix).

**Limitations.** A linear map alone can only represent linear functions; non-linearities (ReLU) are required.

---

## 2. Convolution

**Equation.** For input $X$ and kernel $K$ of size $k\times k$ (deep-learning "convolution" is technically
cross-correlation):
$$ (X * K)_{ij} = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1} X_{i+u,\,j+v}\,K_{u,v} $$
With $C_\text{in}$ input channels the sum also runs over channels, and each output channel has its own kernel.

**Meaning.** A small filter slides over the image and responds strongly where the local pattern matches it
(an edge, a texture). The same filter is reused at every position, so the layer needs few parameters and detects
a pattern wherever it appears.

**Example.** $X = \begin{bmatrix}1&2&0\\0&1&3\\2&1&0\end{bmatrix}$, $K = \begin{bmatrix}1&0\\0&-1\end{bmatrix}$
(no padding, stride 1). Top-left: $1\cdot1 + 2\cdot0 + 0\cdot0 + 1\cdot(-1) = 0$. The full output is
$\begin{bmatrix}0 & -1\\ -1 & 1\end{bmatrix}$.

**Code.** `nn.Conv2d(..., kernel_size=3, padding=1)` in `src/models/custom_cnn.py`. Padding 1 keeps 32×32 maps
at 32×32; `MaxPool2d(2)` then halves them.

**Limitations.** Convolutions are translation-*equivariant* but not rotation- or scale-invariant; pooling only
gives approximate invariance to small shifts.

---

## 3. ReLU activation

**Equation.** $\mathrm{ReLU}(a) = \max(0, a)$, with derivative $1$ for $a>0$ and $0$ for $a<0$.

**Meaning.** Keeps positive signals and silences negative ones. This bend is what lets stacked layers represent
non-linear functions.

**Example.** $\mathrm{ReLU}([-2, 0.5, 3]) = [0, 0.5, 3]$.

**Code.** `nn.ReLU` after every batch-norm layer in the custom CNN; ResNet-18 also uses ReLU.

**Limitations.** Units whose input is always negative receive zero gradient ("dead ReLUs").

---

## 4. Softmax

**Equation.**
$$ p_k = \mathrm{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}} $$

**Meaning.** Turns arbitrary scores into positive numbers that sum to 1. Larger logits get larger shares.

**Example.** $z = [2.0, 1.0, 0.1] \Rightarrow p = [0.659, 0.242, 0.099]$.

**Code.** `src/uncertainty/scores.py::softmax`, which subtracts $\max_k z_k$ first so $e^{z}$ cannot overflow
(this does not change the result because the constant cancels).

**Limitations.** Softmax outputs *look* like probabilities, but nothing in training forces them to match how often
the model is right. That gap is what calibration measures.

---

## 5. Cross-entropy loss

**Equation.** For one example, $\mathcal{L} = -\log p_y$; the training loss is the mean over a mini-batch.

**Meaning.** Penalises the model by how surprised it is by the true class: a confident correct prediction costs
almost nothing; a confident wrong one costs a lot. Minimising it is maximum-likelihood estimation.

**Example.** With $p = [0.659, 0.242, 0.099]$ and true class 1: $\mathcal{L} = -\ln 0.659 = 0.417$ nats.

**Code.** `nn.CrossEntropyLoss` in `src/training/trainer.py` (it applies log-softmax internally). On held-out
data the same quantity is reported as NLL in `src/calibration/metrics.py`.

**Limitations.** Minimising training NLL with high-capacity networks tends to produce over-confident models
(Guo et al., 2017), which is why the loss alone does not guarantee calibration.

---

## 6. Gradient descent

**Equation.** $\theta_{t+1} = \theta_t - \eta\,\nabla_\theta \mathcal{L}(\theta_t)$. SGD with momentum keeps a
velocity $v_{t+1} = \mu v_t + \nabla\mathcal{L}$, $\theta_{t+1} = \theta_t - \eta v_{t+1}$.

**Meaning.** Move the parameters a small step downhill on the loss surface, repeatedly.

**Example.** Minimise $f(w) = (w-3)^2$, $f'(w) = 2(w-3)$, start $w_0 = 0$, $\eta = 0.1$:
$w_1 = 0.6$, $w_2 = 1.08$, $w_3 = 1.464$, approaching the minimum at 3.

**Code.** `build_optimizer` in `src/training/trainer.py` (SGD with Nesterov momentum or AdamW), with a cosine
learning-rate schedule and weight decay.

**Limitations.** Converges to a local minimum or saddle region, not necessarily the global optimum; the result
depends on the learning rate, initialisation and random seed, which is why several seeds are run.

---

## 7. Backpropagation

**Equation.** The chain rule applied layer by layer from the loss backwards. For $a = wx + b$,
$\hat y = \mathrm{ReLU}(a)$, $\mathcal{L} = (\hat y - y)^2$:
$$ \frac{\partial\mathcal{L}}{\partial w} = \frac{\partial\mathcal{L}}{\partial\hat y}\cdot
\frac{\partial\hat y}{\partial a}\cdot\frac{\partial a}{\partial w} = 2(\hat y - y)\cdot\mathbb{1}[a>0]\cdot x $$

**Meaning.** Each parameter's gradient is the product of local derivatives along the path from the parameter to
the loss. Computing them from the output backwards reuses shared terms, so every gradient costs about as much as
one forward pass.

**Example.** $x = 2, w = 0.5, b = 0.5, y = 2$: $a = 1.5$, $\hat y = 1.5$, $\mathcal{L} = 0.25$.
$\partial\mathcal{L}/\partial\hat y = -1$, so $\partial\mathcal{L}/\partial w = -1\cdot1\cdot2 = -2$ and
$\partial\mathcal{L}/\partial b = -1$. Gradient descent therefore *increases* $w$ and $b$, as it should.

**Code.** `loss.backward()` in `src/training/trainer.py`; PyTorch's autograd builds the computation graph during the
forward pass. Grad-CAM (`src/explainability/gradcam.py`) uses the same machinery to get gradients with respect to
feature maps instead of weights.

**Limitations.** Gradients can vanish or explode in deep networks; batch normalisation and residual connections
(ResNet) are standard remedies.

---

## 8. Temperature scaling

**Equation.** $\hat p = \mathrm{softmax}(z / T)$ with a single $T > 0$, fitted by
$$ T^\star = \arg\min_{T>0} \; -\frac{1}{N_\text{cal}}\sum_{i \in \text{cal}} \log \mathrm{softmax}(z_i / T)_{y_i} $$

**Meaning.** $T > 1$ flattens the distribution (less confident); $T < 1$ sharpens it. Dividing every logit by the
same positive number never changes which one is largest, so **accuracy is unchanged**; only confidence moves.

**Example.** $z = [2.0, 1.0, 0.1]$. At $T = 1$, $p = [0.659, 0.242, 0.099]$; at $T = 2$,
$p = [0.502, 0.304, 0.194]$. If class 1 is correct, NLL rises from 0.417 to 0.690, so for this single confident,
correct example a large $T$ hurts. The optimum balances such examples against confident mistakes across the whole
calibration set.

**Code.** `src/calibration/temperature.py::fit_temperature`, a bounded 1-D search over $\log T$ on stored
**calibration-split** logits only (`src/evaluation/posthoc.py`).

**Limitations.** One parameter cannot fix class-specific or input-dependent miscalibration, and calibration fitted on
clean CIFAR-10 does not transfer reliably to shifted data (see the robustness experiments).

---

## 9. Predictive entropy

**Equation.** $H(p) = -\sum_{k=1}^K p_k \log p_k$, ranging from 0 (one-hot) to $\log K$ (uniform).

**Meaning.** A single number describing how spread out the prediction is. Unlike the maximum probability, it
looks at the whole distribution.

**Example.** $p = [0.7, 0.2, 0.1]$: $H = -(0.7\ln0.7 + 0.2\ln0.2 + 0.1\ln0.1) = 0.802$ nats, compared with the
maximum $\ln 3 = 1.099$. For CIFAR-10 the maximum is $\ln 10 \approx 2.303$.

**Code.** `src/uncertainty/scores.py::predictive_entropy`. With MC Dropout, `mc_dropout_statistics` splits the entropy
of the mean prediction into the mean per-pass entropy plus the **mutual information** (disagreement between passes).

**Limitations.** Entropy from one softmax mixes data noise and model ignorance. The MC Dropout decomposition into
"aleatoric-like" and "epistemic-like" parts is an approximation that depends on the dropout rate and on the
Bayesian interpretation of dropout holding.

**Confidence vs uncertainty.** *Confidence* (e.g. max probability) describes how strongly the model backs its
top answer; *uncertainty* describes how much the model does not know. **Aleatoric** uncertainty is noise in the data
itself (a blurry image that could be a cat or a dog); it does not shrink with more data. **Epistemic** uncertainty is
the model's lack of knowledge (an input unlike anything seen in training); more data could reduce it.

---

## 10. Expected Calibration Error (ECE)

**Equation.** Split predictions into $M$ equal-width confidence bins $B_1..B_M$:
$$ \mathrm{ECE} = \sum_{m=1}^M \frac{|B_m|}{N}\,\big|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\big| $$

**Meaning.** If the model says "90% sure" on 100 images, about 90 should be right. ECE is the average gap between
stated confidence and observed accuracy, weighted by how many predictions fall in each bin.

**Example.** 10 predictions: 5 at confidence 0.9 with 3 correct (accuracy 0.6), and 5 at confidence 0.6 with 4 correct
(accuracy 0.8). $\mathrm{ECE} = 0.5\cdot|0.6 - 0.9| + 0.5\cdot|0.8 - 0.6| = 0.25$.

**Code.** `src/calibration/metrics.py` (`expected_calibration_error`, `reliability_bins`) with 15 bins; the reliability
diagram plots $\mathrm{acc}(B_m)$ against $\mathrm{conf}(B_m)$.

**Limitations.** ECE depends on the number and type of bins, is biased with few samples per bin, and only checks the
top-class probability. That is why NLL and Brier score (proper scoring rules) are reported alongside it.
Brier score: $\frac1N\sum_i\sum_k (p_{ik} - \mathbb{1}[y_i = k])^2$; for the softmax example above with true class 1,
$(0.659-1)^2 + 0.242^2 + 0.099^2 = 0.185$.

---

## 11. Grad-CAM

**Equation.** For the score $y^c$ of class $c$ and feature maps $A^k$ ($k = 1..C$) of a convolutional layer:
$$ \alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}}, \qquad
L^c_\text{Grad-CAM} = \mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big) $$

**Meaning.** Each feature map gets a weight equal to how much increasing it would raise the class score on average.
The weighted sum shows where in the image those features fire. ReLU keeps only regions that push the score *up*.

**Example.** Two 2×2 maps $A^1 = \begin{bmatrix}1&0\\0&1\end{bmatrix}$, $A^2 = \begin{bmatrix}0&2\\2&0\end{bmatrix}$
with average gradients $\alpha_1 = 0.5$, $\alpha_2 = -0.25$:
$0.5A^1 - 0.25A^2 = \begin{bmatrix}0.5&-0.5\\-0.5&0.5\end{bmatrix} \xrightarrow{\text{ReLU}}
\begin{bmatrix}0.5&0\\0&0.5\end{bmatrix}$; the diagonal regions support the class.

**Code.** `src/explainability/gradcam.py`. Target layers: last conv of the custom CNN, `layer4[-1]` of ResNet-18,
`features[-1]` of MobileNetV3. The map is upsampled to the input size and scaled to [0, 1].

**Limitations.** Low resolution (4×4 maps on CIFAR-10 for the custom CNN), sensitivity to the chosen layer, and
no causal guarantee: a plausible-looking heatmap does not show the model reasoned correctly.

---

## 12. Selective risk and coverage

**Equation.** With confidence $c(x)$ and threshold $\tau$, accept when $c(x) \ge \tau$:
$$ \text{coverage}(\tau) = \frac{1}{N}\sum_i \mathbb{1}[c(x_i) \ge \tau], \qquad
\text{risk}(\tau) = \frac{\sum_i \mathbb{1}[c(x_i)\ge\tau]\,\mathbb{1}[\hat y_i \ne y_i]}{\sum_i \mathbb{1}[c(x_i)\ge\tau]} $$
AURC is the area under the risk-coverage curve (lower is better).

**Meaning.** The system answers only when confident enough and hands the rest to a human. Coverage is how often it
answers; selective risk is how often those answers are wrong.

**Example.** Confidences $[0.95, 0.9, 0.8, 0.7, 0.6, 0.5]$, correctness $[✓,✓,✓,✗,✓,✗]$. With $\tau = 0.75$:
coverage $3/6 = 0.5$, selective risk $0/3 = 0$. With $\tau = 0$: coverage 1, risk $2/6 = 0.333$.

**Code.** `src/evaluation/selective.py`. The threshold is chosen on the **validation** split
(`threshold_for_target_coverage`) and then applied unchanged to the test set.

**Limitations.** A threshold that achieves some risk on validation data may not achieve it on test or shifted data;
abstention lowers the error rate among accepted predictions but does not eliminate it.

---

## 13. AUROC for OOD detection

**Equation.** With OOD as the positive class and score $s$ (higher = more likely OOD):
$$ \mathrm{AUROC} = P\big(s(x_\text{OOD}) > s(x_\text{ID})\big) $$
(ties count one half). FPR@95%TPR is the fraction of in-distribution images flagged when the threshold catches 95% of
OOD images.

**Meaning.** The chance that a randomly chosen SVHN image looks more uncertain than a randomly chosen CIFAR-10 image.
0.5 is chance; 1.0 is perfect separation.

**Example.** ID scores $[0.1, 0.4, 0.35]$, OOD scores $[0.8, 0.3]$. Of the 6 (OOD, ID) pairs, 0.8 beats all three
and 0.3 beats only 0.1, so $\mathrm{AUROC} = 4/6 = 0.667$.

**Code.** `src/evaluation/ood.py` (scikit-learn `roc_auc_score`, `average_precision_score`). MSP is passed as
$-\text{MSP}$ so that higher always means "more OOD".

**Limitations.** AUROC is threshold-free and says nothing about the operating point actually used; results on SVHN do
not imply detection of other kinds of unfamiliar images.
