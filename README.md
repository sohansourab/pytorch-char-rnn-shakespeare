# pytorch-char-rnn-shakespeare

> Character-level text generation on Tiny Shakespeare using Vanilla RNN & LSTM in PyTorch — with full mathematical explanation of BPTT, vanishing gradients, and LSTM gates. Built for Kaggle (GPU T4x2).

---

## Overview

This project builds a **character-level language model** from scratch in PyTorch.
The model is trained on the Tiny Shakespeare dataset and learns to generate
Shakespeare-like text one character at a time.

It is structured as a **Kaggle Notebook** and walks through every phase:
data preprocessing, batch generation, model architecture, training with BPTT,
inference with temperature sampling, and a final upgrade to LSTM — with rigorous
mathematical explanations at each step.

---

## Architecture

```
Raw Text → Tokenize (char-level) → Integer Tensor
    → Batches (x, y shifted by 1)
    → nn.Embedding → nn.RNN / nn.LSTM → nn.Linear (LM Head)
    → Logits → CrossEntropyLoss (train) / Softmax + Multinomial (inference)
```

---

## Project Phases

| Phase | Description |
|-------|-------------|
| Phase 1 | Data Preprocessing — vocab, stoi/itos mappings, tensor encoding |
| Phase 2 | Batch Generation — input/target pairs shifted by 1 character |
| Phase 3 | Vanilla RNN — nn.Embedding + nn.RNN + nn.Linear |
| Phase 4 | Training Loop — BPTT, Adam, CrossEntropyLoss, gradient clipping |
| Phase 5 | Inference — autoregressive sampling with temperature control |
| Phase 6 | LSTM Upgrade — vanishing gradient fix via cell state / gates |

---

## Key Concepts Explained

### RNN Cell (Phase 3)
```
h_t = tanh(W_hx · x_t + W_hh · h_{t-1} + b_h)
y_t = W_hy · h_t + b_y
```

### Vanishing Gradient Problem (Phase 6)
During BPTT, gradients flow backward through T tanh gates:

  ∂L/∂h_t = ∂L/∂h_T · ∏(k=t to T-1) ∂h_{k+1}/∂h_k

Each factor shrinks (|tanh'| ≤ 1), so gradients vanish exponentially with depth.
Vanilla RNNs effectively cannot learn dependencies beyond ~10-20 timesteps.

### LSTM Gates (Phase 6)
The LSTM fixes this with an additive cell state update:

  c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t

The additive (not multiplicative) path keeps gradients alive over hundreds of steps.

| Gate   | Formula                            | Role                        |
|--------|------------------------------------|-----------------------------|
| Forget | σ(W_f · [h_{t-1}, x_t] + b_f)    | What to erase from c_{t-1} |
| Input  | σ(W_i · [h_{t-1}, x_t] + b_i)    | What new info to write      |
| Output | σ(W_o · [h_{t-1}, x_t] + b_o)    | What to expose as h_t       |

---

## Quickstart

### 1. Open in Kaggle
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/)

> **Important:** Set Accelerator to **GPU T4 x2** (not P100) before running.

### 2. Or run locally
```bash
git clone https://github.com/your-username/pytorch-char-rnn-shakespeare.git
cd pytorch-char-rnn-shakespeare
pip install torch requests numpy matplotlib
jupyter notebook char_rnn_shakespeare.ipynb
```

---

## Hyperparameters

| Parameter    | Value | Description                        |
|--------------|----|---------------------------------------|
| block_size   | 128 | Sequence length (context window T)   |
| batch_size   | 64  | Parallel sequences per batch (B)     |
| embed_dim    | 64  | Character embedding dimension        |
| hidden_dim   | 256 | RNN / LSTM hidden state size         |
| num_layers   | 2   | Stacked RNN / LSTM layers            |
| dropout      | 0.2 | Dropout between layers               |
| learning_rate| 3e-4| Adam optimizer LR                    |
| max_iters    | 5000| Total training iterations            |
| grad_clip    | 1.0 | Gradient norm clipping threshold     |

---

## Temperature Sampling

Control creativity at inference time:

| Temperature | Effect                              |
|-------------|-------------------------------------|
| 0.5         | Conservative, repetitive            |
| 1.0         | Balanced (default)                  |
| 1.5         | Creative, chaotic                   |
| → 0.0       | Greedy / deterministic (argmax)     |

---

## Sample Output (LSTM, temp=0.8)

```
O, hear me, noble lord,
That I have seen the sun in heaven,
And from the dark of night I come to thee,
With all the grace of kings and men that be.
```

---

## Requirements

- Python 3.8+
- PyTorch 2.0+
- requests
- numpy
- matplotlib

---

## Dataset

**Tiny Shakespeare** (~1MB, 1M characters)
Source: https://github.com/karpathy/char-rnn

---

## License

MIT License. See LICENSE for details.

---

## Acknowledgements

- Andrej Karpathy — char-rnn and makemore for the foundational ideas
- The PyTorch team for the excellent nn module design
