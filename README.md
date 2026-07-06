# Makemore

A from-scratch exploration of autoregressive character-level language models, following Andrej Karpathy's [makemore series](https://github.com/karpathy/makemore). Built with PyTorch.

## Overview

This repo contains five Jupyter notebooks that progressively build up a character-level language model:

| Notebook | Model | Concepts |
|---|---|---|
| `makemore_part1_bigrams.ipynb` | Bigram model | Counting-based & simple neural bigram |
| `makemore_part2_mlp.ipynb` | MLP | Multi-layer perceptron, embeddings, one-hot encodings |
| `makemore_part3_bn.ipynb` | MLP + BatchNorm | Batch normalization, activations, weight init |
| `makemore_part4_backprop.ipynb` | Manual backprop | Building backpropagation from scratch (micrograd-style) |
| `makemore_part5_cnn1.ipynb` | CNN | 1D convolutional network for character modeling |

## Dataset

The included `names.txt` contains ~32,000 names (popular US baby names from 2023). Each model learns to generate plausible new names by modeling the probability distribution over character sequences.

## Setup

```bash
pip install torch matplotlib jupyter
```

Or using the provided requirements file:

```bash
pip install -r requirements.txt
```

## Usage

Launch Jupyter and open any notebook:

```bash
jupyter notebook
```

Start with `makemore_part1_bigrams.ipynb` and work your way forward.

## Dependencies

- [PyTorch](https://pytorch.org)
- [Matplotlib](https://matplotlib.org)
- [Jupyter](https://jupyter.org)

## Acknowledgements

Inspired by [Andrej Karpathy's makemore](https://github.com/karpathy/makemore) and built while following his [Zero to Hero](https://karpathy.ai/zero-to-hero.html) series.
