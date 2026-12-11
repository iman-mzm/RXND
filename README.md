# Two-Relation Rotational-XOR Neural Distinguishers (RXND)

This repository contains the research implementation accompanying the paper **"Two-Relation Rotational-XOR Neural Distinguishers for Lightweight Block Ciphers"** by Iman Mirzaali Mazandarani, Nasour Bagheri, and Sadegh Sadeghi.

## Overview

The proposed framework combines:

- Two-relation Rotational-XOR (RX) learning in the related-key setting.
- Compact, cipher-specific RX feature extraction.
- A computationally efficient, rotation-aware neural architecture.
- Multi-pair input representation.
- Experimental evaluation across multiple lightweight block cipher families.

## Supported Ciphers

| Family | Variants |
|---|---|
| SIMON | SIMON32/64, SIMON48/72, SIMON48/96, SIMON64/128, SIMON96/96, SIMON128/256 |
| SIMECK | SIMECK32, SIMECK48, SIMECK64 |
| SAND | SAND-64, SAND-128 |

## Repository Structure

Each cipher-specific directory contains the corresponding cipher implementation, data-generation routines, neural network architecture, training scripts, and evaluation scripts.

| File | Description |
|---|---|
| `main.py` | Experimental configuration |
| `train.py` | Model training |
| `network.py` | Neural network architectures |
| `*_rx.py` | Cipher implementation and RX data generation |
| `eval.py` | Model evaluation |

Additional experimental results and figures are provided in the corresponding directories.

## Experimental Environment

- Python 3.9.19
- TensorFlow 2.10
- NumPy
- Matplotlib
- Pandas
- Ubuntu 20.04.4 LTS
- NVIDIA GeForce RTX 3090

## Citation

If you use this repository in your research, please cite the accompanying paper:

Iman Mirzaali Mazandarani, Nasour Bagheri, and Sadegh Sadeghi, "Two-Relation Rotational-XOR Neural Distinguishers for Lightweight Block Ciphers."
