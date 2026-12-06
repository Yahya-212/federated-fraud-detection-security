"""
Moteur générique de Federated Learning horizontal (1 serveur + 3 clients).

Supporte :
- Les 7 méthodes d'agrégation : fedavg, fedprox, fednova, hybrid, fedma, fedavgm, scaffold
- Les hooks pour l'Étape 5 (attaques côté client malveillant + défenses côté serveur)
- Suivi complet par round : métriques globales, Recall A/B/C, temps d'entraînement.
"""

import time
from typing import Callable

import numpy as np

from model import build_fraud_mlp, predict_proba, set_global_seed, weighted_bce_loss
import tensorflow as tf

from aggregators import (
    aggregate_fedavg,
    aggregate_fedavgm,
    aggregate_fedma,
    aggregate_fednova,
)
from metrics import evaluate_predictions


@tf.function
def _sgd_step(model, xb, yb, lr_t, pos_weight_t, mu_t, global_tensors, c_diff_tensors, use_prox, use_scaffold):
    with tf.GradientTape() as tape:
        preds = model(xb, training=True)
        loss = weighted_bce_loss(yb, preds, pos_weight=pos_weight_t)
        if use_prox:
            prox = tf.add_n(
                [
                    tf.reduce_sum(tf.square(w - wg))
                    for w, wg in zip(model.trainable_variables, global_tensors)
                ]
            )
            loss = loss + 0.5 * mu_t * prox
    grads = tape.gradient(loss, model.trainable_variables)
    if use_scaffold:
        for var, g, cd in zip(model.trainable_variables, grads, c_diff_tensors):
            var.assign_sub(lr_t * (g + cd))
    else:
        for var, g in zip(model.trainable_variables, grads):
            var.assign_sub(lr_t * g)


def _train_client_local(
    model: tf.keras.Model,
    global_weights_np: list[np.ndarray],
    X_c: np.ndarray,
    y_c: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    pos_weight: float,
    rng: np.random.Generator,
    mu: float = 0.0,
    c_global: list[np.ndarray] | None = None,
    c_local: list[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], int]:
    """Entraîne un client en local et retourne (nouveaux poids, nb étapes SGD)."""
    model.set_weights(global_weights_np)
    global_tensors = [tf.convert_to_tensor(w, dtype=tf.float32) for w in global_weights_np]
    use_prox = mu > 0.0
    use_scaffold = c_global is not None and c_local is not None
    if use_scaffold:
        c_diff_tensors = [
            tf.convert_to_tensor(cg - cl, dtype=tf.float32) for cg, cl in zip(c_global, c_local)
        ]
    else:
        c_diff_tensors = global_tensors  # Placeholder non utilisé quand use_scaffold=False

    lr_t = tf.constant(lr, dtype=tf.float32)
    pw_t = tf.constant(pos_weight, dtype=tf.float32)
    mu_t = tf.constant(mu, dtype=tf.float32)

    n = len(X_c)
    steps = 0
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = tf.convert_to_tensor(X_c[idx], dtype=tf.float32)
            yb = tf.convert_to_tensor(y_c[idx], dtype=tf.float32)
            _sgd_step(model, xb, yb, lr_t, pw_t, mu_t, global_tensors, c_diff_tensors, use_prox, use_scaffold)
            steps += 1

    return model.get_weights(), steps


def run_federated_learning(
    data: dict,
    method: str = "fedavg",
    rounds: int = 25,
    local_epochs: dict[int, int] | None = None,
    batch_size: int = 2048,
    lr: float = 0.05,
    pos_weight: float = 20.0,
    mu: float = 0.01,
    beta_m: float = 0.5,
    seed: int = 42,
    eval_every: int = 1,
    malicious_client_id: int | None = None,
    data_attack_fn: Callable | None = None,
    model_attack_fn: Callable | None = None,
    defense_fn: Callable | None = None,
    extra_eval_fn: Callable | None = None,
    verbose: bool = True,
) -> dict:
    """
    Exécute une session complète de Federated Learning horizontal (1 serveur + 3 clients).
    """
    if local_epochs is None:
        local_epochs = {1: 1, 2: 2, 3: 3}

    method_low = method.lower()
    valid_methods = {"fedavg", "fedprox", "fednova", "hybrid", "fedma", "fedavgm", "scaffold"}
    if method_low not in valid_methods:
        raise ValueError(f"Méthode inconnue : {method}. Attendu parmi {valid_methods}")

    t_start = time.time()
    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    X_te, y_te, ftype_te = data["X_test"], data["y_test"], data["ftype_test"]
    input_dim = X_te.shape[1]

    # Préparer les données clients (copie légère si attaque sur les données)
    client_data = {}
    for cid in [1, 2, 3]:
        X_c = data["clients"][cid]["X"]
        y_c = data["clients"][cid]["y"]
        if malicious_client_id == cid and data_attack_fn is not None:
            X_c, y_c = data_attack_fn(X_c, y_c, rng)
        client_data[cid] = (X_c, y_c)

    # Initialisation modèle global et modèle local réutilisable
    global_model = build_fraud_mlp(input_dim=input_dim, seed=seed)
    local_model = build_fraud_mlp(input_dim=input_dim, seed=seed)
    global_weights = global_model.get_weights()

    # États spécifiques à FedAvgM et SCAFFOLD
    velocity = [np.zeros_like(w) for w in global_weights]
    c_global = [np.zeros_like(w) for w in global_weights]
    c_locals = {cid: [np.zeros_like(w) for w in global_weights] for cid in [1, 2, 3]}

    use_prox = method_low in {"fedprox", "hybrid"}
    eff_mu = mu if use_prox else 0.0

    history = []
    client_ids = [1, 2, 3]
    client_sizes = [len(client_data[cid][0]) for cid in client_ids]

    for rnd in range(1, rounds + 1):
        t_rnd = time.time()
        round_weights = []
        round_steps = []
        delta_c_list = []

        for cid in client_ids:
            X_c, y_c = client_data[cid]
            w_c, steps_c = _train_client_local(
                model=local_model,
                global_weights_np=global_weights,
                X_c=X_c,
                y_c=y_c,
                epochs=local_epochs[cid],
                batch_size=batch_size,
                lr=lr,
                pos_weight=pos_weight,
                rng=rng,
                mu=eff_mu,
                c_global=c_global if method_low == "scaffold" else None,
                c_local=c_locals[cid] if method_low == "scaffold" else None,
            )

            # Mise à jour SCAFFOLD (Option II) avant éventuelle attaque modèle
            if method_low == "scaffold":
                new_ci = []
                delta_ci = []
                inv_step = 1.0 / (steps_c * lr)
                for ci, cg, wg, wc in zip(c_locals[cid], c_global, global_weights, w_c):
                    ci_plus = (ci - cg + inv_step * (wg - wc)).astype(np.float32)
                    new_ci.append(ci_plus)
                    delta_ci.append((ci_plus - ci).astype(np.float32))
                c_locals[cid] = new_ci
                delta_c_list.append(delta_ci)

            # Attaque éventuelle sur les poids envoyés au serveur
            if malicious_client_id == cid and model_attack_fn is not None:
                w_c = model_attack_fn(global_weights, w_c, rng)

            round_weights.append(w_c)
            round_steps.append(steps_c)

        # Agrégation serveur (avec défense éventuelle)
        if defense_fn is not None:
            global_weights = defense_fn(global_weights, round_weights, client_sizes)
        elif method_low in {"fedavg", "fedprox"}:
            global_weights = aggregate_fedavg(round_weights, client_sizes)
        elif method_low in {"fednova", "hybrid"}:
            global_weights = aggregate_fednova(global_weights, round_weights, client_sizes, round_steps)
        elif method_low == "fedma":
            global_weights = aggregate_fedma(global_weights, round_weights, client_sizes)
        elif method_low == "fedavgm":
            global_weights, velocity = aggregate_fedavgm(
                global_weights, round_weights, client_sizes, velocity, beta=beta_m
            )
        elif method_low == "scaffold":
            global_weights = aggregate_fedavg(round_weights, client_sizes)
            k_clients = float(len(client_ids))
            c_global = [
                (cg + sum(dc[l] for dc in delta_c_list) / k_clients).astype(np.float32)
                for l, cg in enumerate(c_global)
            ]

        global_model.set_weights(global_weights)
        rnd_sec = round(time.time() - t_rnd, 2)

        if rnd % eval_every == 0 or rnd == rounds:
            probs = predict_proba(global_model, X_te)
            m = evaluate_predictions(y_te, probs, ftype=ftype_te)
            m["round"] = rnd
            m["round_sec"] = rnd_sec
            if extra_eval_fn is not None:
                m.update(extra_eval_fn(global_model))
            history.append(m)

    total_sec = round(time.time() - t_start, 2)
    final = history[-1]
    if verbose:
        print(
            f"[{method:10s}] {total_sec:5.1f}s | PR-AUC={final['pr_auc']:.4f} "
            f"| ROC-AUC={final['roc_auc']:.4f} | F1={final['f1']:.4f} "
            f"| Rec={final['recall']:.4f} "
            f"(A={final['recall_A']:.3f}, B={final['recall_B']:.3f}, C={final['recall_C']:.3f})"
        )

    return {
        "method": method,
        "elapsed_sec": total_sec,
        "final": final,
        "history": history,
    }
