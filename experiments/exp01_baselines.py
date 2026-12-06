"""
Étape 3 : Baselines centralisée et locales isolées (Client 1, Client 2, Client 3).

Objectif scientifique :
1. Établir la borne supérieure (modèle centralisé entraîné sur toutes les données).
2. Démontrer empiriquement l'impact du régime Non-IID : chaque client entraîné seul
   détecte très bien SON propre type de fraude (A, B ou C) mais échoue sur les types
   de fraude absents de ses données locales.
3. Utiliser exactement les mêmes hyperparamètres (MLP, SGD, lr, pos_weight, batch_size)
   que ceux utilisés ensuite en Federated Learning pour une comparaison équitable.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from model import build_fraud_mlp, load_processed_data, predict_proba, set_global_seed, weighted_bce_loss
from metrics import evaluate_predictions
import tensorflow as tf

# Hyperparamètres communs (identiques pour Baselines et FL)
SEED = 42
EPOCHS = 25
BATCH_SIZE = 2048
LR = 0.05
POS_WEIGHT = 20.0


def train_standalone(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    ftype_te: np.ndarray,
    name: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    pos_weight: float = POS_WEIGHT,
    seed: int = SEED,
) -> dict:
    t0 = time.time()
    set_global_seed(seed)
    model = build_fraud_mlp(input_dim=X_tr.shape[1], seed=seed)
    optimizer = tf.keras.optimizers.SGD(learning_rate=lr)

    @tf.function
    def train_step(xb, yb):
        with tf.GradientTape() as tape:
            preds = model(xb, training=True)
            loss = weighted_bce_loss(yb, preds, pos_weight=pos_weight)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    rng = np.random.default_rng(seed)
    n = len(X_tr)
    history = []

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = tf.convert_to_tensor(X_tr[idx], dtype=tf.float32)
            yb = tf.convert_to_tensor(y_tr[idx], dtype=tf.float32)
            loss = train_step(xb, yb)
            epoch_loss += float(loss.numpy())
            n_batches += 1

        if ep in (1, 5, 10, 15, 20, epochs):
            probs = predict_proba(model, X_te)
            m = evaluate_predictions(y_te, probs, ftype=ftype_te)
            m["epoch"] = ep
            m["train_loss"] = round(epoch_loss / n_batches, 5)
            history.append(m)

    elapsed = round(time.time() - t0, 2)
    final_metrics = history[-1]
    print(
        f"[{name:16s}] {elapsed:5.1f}s | PR-AUC={final_metrics['pr_auc']:.4f} "
        f"| ROC-AUC={final_metrics['roc_auc']:.4f} | F1={final_metrics['f1']:.4f} "
        f"| Rec={final_metrics['recall']:.4f} "
        f"(A={final_metrics['recall_A']:.3f}, B={final_metrics['recall_B']:.3f}, C={final_metrics['recall_C']:.3f})"
    )
    return {
        "name": name,
        "elapsed_sec": elapsed,
        "final": final_metrics,
        "history": history,
    }


def main():
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Chargement des données prétraitées...")
    data = load_processed_data(PROJECT_DIR)
    X_te, y_te, ftype_te = data["X_test"], data["y_test"], data["ftype_test"]

    runs = {}
    runs["centralized"] = train_standalone(
        data["X_train"], data["y_train"], X_te, y_te, ftype_te, name="Centralise"
    )
    for cid in [1, 2, 3]:
        c = data["clients"][cid]
        runs[f"local_client_{cid}"] = train_standalone(
            c["X"], c["y"], X_te, y_te, ftype_te, name=f"Local Client {cid}"
        )

    out_path = results_dir / "baselines.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "seed": SEED,
                    "epochs": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "lr": LR,
                    "pos_weight": POS_WEIGHT,
                    "architecture": "Dense(64,relu)->Dense(32,relu)->Dense(1,sigmoid)",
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
