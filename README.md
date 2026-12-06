# Federated Fraud Detection & Adversarial Security (Non-IID)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Horizontal Federated Learning (FL)** benchmark for **financial fraud detection** under strict **Non-IID** data partitioning across banking institutions, evaluating **7 federated aggregation algorithms** and a **3 × 3 adversarial attack/defense security matrix**.

---

## Problem Statement

Financial institutions cannot pool raw transaction logs due to privacy regulations (GDPR, banking secrecy), yet fraud patterns are heavily siloed across channels (e-commerce, point-of-sale, services).

Using the **Sparkov Credit Card Fraud dataset** (~1.85M transactions), we simulate 3 banks with **zero overlap in fraud types** (strict Non-IID) while keeping a unified global test set (555,719 transactions):

| Partition | Total Transactions | Normal (0) | Fraud A (`*_net`) | Fraud B (`*_pos`) | Fraud C (Other) | Fraud Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Client 1 (Bank A)** | 432,485 | 429,723 | 2,762 | 0 | 0 | 0.64% |
| **Client 2 (Bank B)** | 432,559 | 429,723 | 0 | 2,836 | 0 | 0.66% |
| **Client 3 (Bank C)** | 431,631 | 429,723 | 0 | 0 | 1,908 | 0.44% |
| **Global Test Set** | 555,719 | 553,574 | 814 | 770 | 561 | 0.39% |

---

## Key Results

### 1. Baselines vs. 7 Federated Aggregators (25 Rounds, Heterogeneous Epochs $E=[1, 2, 3]$)

| Method | Time (s) | PR-AUC | ROC-AUC | F1-Score | Global Recall | Rec A | Rec B | Rec C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Centralized (Upper Bound) | 75.0 | 0.8245 | 0.9963 | 0.6059 | 86.5% | 98.5% | 91.8% | 61.9% |
| Client 1 Only (Fraud A) | 23.2 | 0.3639 | 0.7829 | 0.4032 | 39.4% | 99.5% | 4.4% | 0.2% |
| Client 2 Only (Fraud B) | 22.1 | 0.3548 | 0.8749 | 0.3385 | 34.9% | 1.4% | 95.7% | 0.0% |
| Client 3 Only (Fraud C) | 21.7 | 0.1364 | 0.8125 | 0.1279 | 20.8% | 0.0% | 0.0% | 79.5% |
| **FedAvg** | 153.7 | 0.7257 | 0.9944 | 0.7076 | 71.7% | 78.7% | 85.3% | 42.6% |
| **FedProx** ($\mu=0.01$) | 160.0 | 0.7610 | 0.9950 | 0.7280 | 73.8% | 83.7% | 87.3% | 41.0% |
| **FedNova** | 188.6 | 0.7550 | 0.9934 | 0.7191 | 76.8% | 97.5% | 83.6% | 37.3% |
| **Hybrid (FedProx + FedNova)** | 199.2 | 0.7496 | 0.9932 | 0.7008 | 77.0% | 98.4% | 84.3% | 35.8% |
| **FedMA** | 191.1 | 0.7438 | 0.9944 | 0.7277 | 69.3% | 76.0% | 83.6% | 39.8% |
| **FedAvgM** ($\beta=0.5$) | 191.6 | 0.7839 | **0.9961** | **0.7490** | 71.7% | 76.9% | 87.0% | 43.0% |
| **SCAFFOLD** | 195.9 | **0.7874** | 0.9955 | 0.5212 | **86.2%** | 99.6% | 94.0% | 56.1% |

> **Takeaway:** Isolated banks fail completely on unseen fraud channels (0–4% recall). Federated Learning recovers cross-channel generalization, with **SCAFFOLD** (0.7874 PR-AUC, 86.2% recall) and **FedAvgM** (0.7839 PR-AUC, 0.7490 F1) approaching the centralized upper bound without sharing raw customer data.

![Non-IID vs Federated Learning](results/figures/fig1_noniid_vs_fl.svg)
![Aggregators Convergence](results/figures/fig2_convergence_aggregators.svg)

---

### 2. Adversarial Security Matrix (3 Attacks × 3 Defenses, Malicious Client 1)

| Attack | Defense | PR-AUC | ROC-AUC | F1-Score | Recall | Backdoor ASR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| None (Clean Baseline) | None | 0.7330 | 0.9944 | 0.7181 | 67.4% | — |
| **Label Flipping** | None | 0.3685 | 0.9552 | 0.1092 | 58.3% | — |
| **Label Flipping** | Gradient Clipping | 0.4231 | 0.9684 | 0.3465 | 44.4% | — |
| **Backdoor** | None | 0.7396 | 0.9938 | 0.7333 | 71.8% | 87.83% |
| **Backdoor** | Gradient Clipping | 0.7049 | 0.9922 | 0.6979 | 65.2% | 94.05% |
| **Backdoor** | Coordinate Median | 0.6362 | 0.9799 | 0.5548 | 41.8% | 99.38% |
| **Model Poisoning** ($\alpha=15$) | None | 0.0039 | 0.5000 | 0.0077 | 100.0% | — |
| **Model Poisoning** ($\alpha=15$) | **Krum ($k=1$)** | **0.3622** | **0.8830** | 0.3107 | 34.8% | — |
| **Model Poisoning** ($\alpha=15$) | Coordinate Median | 0.3365 | 0.6973 | 0.1144 | 48.8% | — |

> **Key Security Insight:** Standard Byzantine-robust aggregators (Krum, Median) mitigate loud **Model Poisoning** attacks, but struggle against **stealthy Backdoor triggers** under extreme Non-IID partitioning (where Krum can mistakenly reject honest minority clients).

![Attacks vs Defenses](results/figures/fig4_attacks_defenses_prauc.svg)

---

## Repository Structure

```text
federated-fraud-detection-security/
├── src/
│   ├── preprocessing.py      # Leakage-free feature engineering & strict Non-IID split
│   ├── model.py              # Fraud MLP architecture & weighted BCE loss
│   ├── fl_engine.py          # Federated training loop & client/server simulation
│   ├── aggregators.py        # FedAvg, FedProx, FedNova, Hybrid, FedMA, FedAvgM, SCAFFOLD
│   ├── attacks.py            # Label Flipping, Backdoor Trigger, Model Poisoning
│   ├── defenses.py           # Gradient Clipping, Krum, Coordinate-wise Median
│   └── metrics.py            # PR-AUC, ROC-AUC, F1, per-channel Recall, Backdoor ASR
├── experiments/
│   ├── exp01_baselines.py    # Centralized & isolated client baselines
│   ├── exp02_aggregators.py  # 7-aggregator benchmark under heterogeneous epochs
│   ├── exp03_attacks_defenses.py # 13-scenario adversarial security matrix
│   └── exp04_generate_figures.py # Publication-ready SVG chart generation
├── results/
│   ├── baselines.json
│   ├── aggregators.json
│   ├── attacks_defenses.json
│   └── figures/              # Generated SVG plots
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the Dataset
Download the [Sparkov Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (`fraudTrain.csv` and `fraudTest.csv`) and place `Dataset.zip` at the repository root (or extract the CSVs into `data/`).

### 3. Run the Pipeline
```bash
python src/preprocessing.py
python experiments/exp01_baselines.py
python experiments/exp02_aggregators.py
python experiments/exp03_attacks_defenses.py
python experiments/exp04_generate_figures.py
```

---

## Author
**Yahya Azough** — Master in Machine Learning & Multimedia Intelligence (MLAIM)
