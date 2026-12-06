"""
Étape 4 : Comparaison rigoureuse des 7 méthodes d'agrégation FL
(FedAvg, FedProx, FedNova, Hybride FedProx+FedNova, FedMA, FedAvgM, SCAFFOLD)
en régime Non-IID strict (1 seul type de fraude par client) + hétérogénéité locale E=[1,2,3].
"""

import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from fl_engine import run_federated_learning
from model import load_processed_data

ROUNDS = 25
LOCAL_EPOCHS = {1: 1, 2: 2, 3: 3}
BATCH_SIZE = 2048
LR = 0.05
POS_WEIGHT = 20.0
MU = 0.01
BETA_M = 0.5
SEED = 42

METHODS = [
    ("fedavg", "FedAvg"),
    ("fedprox", "FedProx"),
    ("fednova", "FedNova"),
    ("hybrid", "FedProx+FedNova"),
    ("fedma", "FedMA"),
    ("fedavgm", "FedAvgM"),
    ("scaffold", "SCAFFOLD"),
]


def main():
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Chargement des données prétraitées...")
    data = load_processed_data(PROJECT_DIR)

    runs = {}
    for key, label in METHODS:
        res = run_federated_learning(
            data=data,
            method=key,
            rounds=ROUNDS,
            local_epochs=LOCAL_EPOCHS,
            batch_size=BATCH_SIZE,
            lr=LR,
            pos_weight=POS_WEIGHT,
            mu=MU,
            beta_m=BETA_M,
            seed=SEED,
            eval_every=1,
            verbose=True,
        )
        res["label"] = label
        runs[key] = res

    out_path = results_dir / "aggregators.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "rounds": ROUNDS,
                    "local_epochs": LOCAL_EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "lr": LR,
                    "pos_weight": POS_WEIGHT,
                    "mu": MU,
                    "beta_m": BETA_M,
                    "seed": SEED,
                },
                "runs": runs,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nRésultats sauvegardés dans {out_path}")


if __name__ == "__main__":
    main()
