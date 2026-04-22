# 🧠 Self-Pruning Neural Network on CIFAR-10

> **Tredence AI Engineering Internship — Case Study Submission**  
> A neural network that learns to remove its own weakest connections *during* training, using learnable sigmoid gates and L1 sparsity regularisation.

---

## 📌 Overview

Standard neural network pruning happens *after* training as a post-processing step. This project takes a different approach — the network prunes itself **on the fly** during training.

Each weight in the network is paired with a learnable **gate score**. A sigmoid function transforms this score into a gate value between 0 and 1. An L1 penalty on all gate values pushes them toward zero, effectively removing unimportant weights from the network without any manual intervention.

```
Total Loss = CrossEntropyLoss  +  λ × Σ sigmoid(gate_scores)
                ↑ task loss            ↑ sparsity penalty
```

---

## 🗂️ Project Structure

```
.
├── self_pruning_network.py   # Full implementation (model + training + eval)
├── README.md                 # This file
└── data/                     # CIFAR-10 dataset (auto-downloaded on first run)
```

---

## ⚙️ How It Works

### 1. `PrunableLinear` — The Custom Layer

A drop-in replacement for `nn.Linear` that adds a learnable `gate_scores` tensor of the same shape as the weight matrix.

```python
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        # Standard weight + bias
        self.weight      = nn.Parameter(...)
        self.bias        = nn.Parameter(...)
        # Learnable gate scores — same shape as weight
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

    def forward(self, x):
        gates          = torch.sigmoid(self.gate_scores)   # ∈ (0, 1)
        pruned_weights = self.weight * gates               # element-wise
        return F.linear(x, pruned_weights, self.bias)
```

Gradients flow correctly through **both** `self.weight` and `self.gate_scores` via autograd — no custom backward pass needed.

### 2. Sparsity Loss

After each forward pass, the L1 norm of all gate values is accumulated across every `PrunableLinear` layer and added to the classification loss:

```python
sparsity_loss = 0
for layer in [model.fc1, model.fc2, model.fc3]:
    sparsity_loss += torch.sum(torch.sigmoid(layer.gate_scores))

loss = cross_entropy_loss + λ * sparsity_loss
```

### 3. Network Architecture

```
Input (32×32×3 = 3072)
        │
  PrunableLinear(3072 → 512) + ReLU + Dropout
        │
  PrunableLinear(512 → 256)  + ReLU + Dropout
        │
  PrunableLinear(256 → 10)
        │
     Softmax (implicit in CrossEntropyLoss)
```

---

## 🚀 Getting Started

### Requirements

```bash
pip install torch torchvision matplotlib numpy
```

### Run

```bash
python self_pruning_network.py
```

CIFAR-10 (~170 MB) is downloaded automatically on first run. Training runs for **3 values of λ** sequentially and prints a results table at the end.

**Expected runtime:** ~5–10 min on CPU · ~1–2 min on GPU per λ value.

---

## 📊 Results

Evaluated on the CIFAR-10 test set after 20 epochs with the Adam optimiser.

| Lambda (λ) | Test Accuracy | Sparsity Level |
|:----------:|:-------------:|:--------------:|
| `1e-5` (Low)    | **57.66%** | 0.32%   |
| `1e-4` (Medium) | **58.26%** | 19.89%  |
| `1e-3` (High)   | **54.24%** | 93.64%  |

**Key insight:** At λ = `1e-3`, the network pruned over **93%** of its weights while losing only ~4% accuracy compared to the low-λ baseline — demonstrating that the vast majority of connections are redundant.

---

## 📈 Gate Value Distribution

Gate value distribution after training with λ = `1e-4`:

![Gate Value Distribution](gate_distribution.png)

The **bimodal shape** is the hallmark of successful L1-driven pruning:

- **Spike at 0** — gates the penalty successfully drove to zero; these weights are effectively inactive.
- **Cluster away from 0** — gates the classification objective "defended"; these are the essential connections.

---

## 💡 Why Does L1 Encourage Sparsity?

| Regulariser | Gradient near zero | Effect |
|:-----------:|:------------------:|:------:|
| **L2** | Shrinks toward zero | Parameters get *small* but never exactly zero |
| **L1** | Constant (±1) | Parameters are driven *exactly* to zero |

Because the L1 gradient doesn't vanish as a gate approaches zero, the optimiser can fully eliminate unimportant weights. A gate is only "saved" if its contribution to reducing the classification loss outweighs the constant L1 penalty — leaving only the most informative connections active.

---

## 🔧 Hyperparameter Guide

| Hyperparameter | Effect |
|----------------|--------|
| Higher **λ** | More sparsity, potentially lower accuracy |
| Lower **λ** | Better accuracy, fewer weights pruned |
| More **epochs** | Gates converge more cleanly to 0 or 1 |
| **Prune threshold** (default `1e-2`) | Gates below this are counted as pruned |

---

## 📝 Submission Notes

- All three case study parts implemented: `PrunableLinear`, sparsity loss, and training/evaluation loop.
- Code is self-contained in a single script with inline comments.
- Results table and gate distribution plot generated automatically on run.

---

*Submitted as part of the Tredence Studio — AI Agents Engineering Internship (2025 Cohort)*
