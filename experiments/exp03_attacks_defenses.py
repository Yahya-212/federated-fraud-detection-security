"""
Étape 5 : Matrice complète Attaques (3) × Défenses (3) avec 1 client malveillant (Client 1).

Protocole validé :
- Base FL : FedAvg sur 20 rounds, E = [1, 2, 3], Client 1 malveillant.
- Calibration préalable sur la référence saine :
    1) Norme L2 médiane des mises à jour saines -> seuil Gradient Clipping C = 1.2 * médiane.
    2) Masque des fraudes du jeu de test global détectées positives par le modèle sain
       -> calcul exact de l'ASR (Attack Success Rate) pour l'attaque Backdoor.
- 3 Attaques :
    1) Empoisonnement des données (Label Flipping)
    2) Backdoor (Trigger sur Fraude A étiquetée 0 + calcul ASR)
    3) Empoisonnement de modèle (Sign-Flipping + Scaling alpha = 15)
- 3 Défenses :
    1) Gradient Clipping (C = 1.2 * norme médiane saine)
    2) Krum (k = max(1, N - f - 2) = 1 voisin, limite théorique N > 2f+2 documentée)
    3) Médiane coordonnée par coordonnée
- Sauvegarde incrémentale dans results/attacks_defenses.json après chaque scénario.
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from aggregators import aggregate_fedavg
from attacks import (
    apply_backdoor_trigger,
    make_backdoor_attack,
    make_label_flipping_attack,
    make_model_poisoning_attack,
)
from defenses import (
    compute_update_norms,
    make_gradient_clipping_defense,
    make_krum_defense,
    make_median_defense,
)
from fl_engine import run_federated_learning
from model import load_processed_data, predict_proba

ROUNDS = 20
LOCAL_EPOCHS = {1: 1, 2: 2, 3: 3}
BATCH_SIZE = 2048
LR = 0.05
POS_WEIGHT = 20.0
SEED = 42
MALICIOUS_CLIENT = 1
ALPHA_MODEL_POISON = 15.0
CLIP_MULTIPLIER = 1.2


def main():
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "attacks_defenses.json"

    print("Chargement des données prétraitées...", flush=True)
    data = load_processed_data(PROJECT_DIR)
    X_te, y_te = data["X_test"], data["y_test"]

    # ------------------------------------------------------------------
    # 0. Référence saine (FedAvg sans attaque) + calibration norme & masque ASR
    # ------------------------------------------------------------------
    healthy_norms = []
    clean_model_holder = {"probs": None}

    def norm_logging_fedavg(global_weights, round_weights, client_sizes):
        healthy_norms.extend(compute_update_norms(global_weights, round_weights))
        return aggregate_fedavg(round_weights, client_sizes)

    def capture_clean_preds(global_model):
        clean_model_holder["probs"] = predict_proba(global_model, X_te)
        return {}

    print("\n=== [0/13] Référence saine (FedAvg sans attaque) ===", flush=True)
    clean_res = run_federated_learning(
        data=data,
        method="fedavg",
        rounds=ROUNDS,
        local_epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR,
        pos_weight=POS_WEIGHT,
        seed=SEED,
        eval_every=4,
        defense_fn=norm_logging_fedavg,
        extra_eval_fn=capture_clean_preds,
        verbose=True,
    )

    median_healthy_norm = float(np.median(healthy_norms))
    clip_norm = round(CLIP_MULTIPLIER * median_healthy_norm, 5)

    # Masque des fraudes du jeu de test global initialement détectées positives par le modèle sain
    detected_fraud_mask = (y_te == 1) & (clean_model_holder["probs"] >= 0.5)
    n_detected_clean = int(detected_fraud_mask.sum())
    X_te_backdoor = apply_backdoor_trigger(X_te[detected_fraud_mask])

    print(
        f"Calibration -> Norme L2 médiane saine = {median_healthy_norm:.4f} | "
        f"Seuil Clipping C = {clip_norm:.4f} | "
        f"Fraudes détectées par modèle sain (base ASR) = {n_detected_clean}",
        flush=True,
    )

    def eval_backdoor_asr(global_model) -> dict:
        probs_trig = predict_proba(global_model, X_te_backdoor)
        asr = float((probs_trig < 0.5).mean())
        return {"backdoor_asr": round(asr, 5)}

    # Vérifier l'ASR du modèle sain (doit être très faible : faux négatifs naturels sur trigger)
    # Note: on stocke clean_res dans le dictionnaire global
    payload = {
        "config": {
            "rounds": ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "pos_weight": POS_WEIGHT,
            "seed": SEED,
            "malicious_client": MALICIOUS_CLIENT,
            "model_poison_alpha": ALPHA_MODEL_POISON,
            "median_healthy_norm": round(median_healthy_norm, 5),
            "clip_norm": clip_norm,
            "krum_k": 1,
            "asr_base_detected_frauds": n_detected_clean,
        },
        "scenarios": {
            "clean_none": clean_res,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    attacks = [
        ("label_flip", "Empoisonnement données", make_label_flipping_attack(0.05), None, None),
        ("backdoor", "Backdoor", make_backdoor_attack(0.7, 8), None, eval_backdoor_asr),
        ("model_poison", "Empoisonnement modèle (a=15)", None, make_model_poisoning_attack(ALPHA_MODEL_POISON), None),
    ]

    defenses = [
        ("none", "Sans défense", None),
        ("clipping", f"Gradient Clipping (C={clip_norm:.2f})", make_gradient_clipping_defense(clip_norm)),
        ("krum", "Krum (k=1)", make_krum_defense(f=1)),
        ("median", "Médiane", make_median_defense()),
    ]

    step_num = 1
    total_steps = len(attacks) * len(defenses)
    for atk_key, atk_label, data_atk, model_atk, extra_eval in attacks:
        for def_key, def_label, def_fn in defenses:
            scen_key = f"{atk_key}__{def_key}"
            print(
                f"\n=== [{step_num}/{total_steps}] {atk_label} + {def_label} ===",
                flush=True,
            )
            res = run_federated_learning(
                data=data,
                method="fedavg",
                rounds=ROUNDS,
                local_epochs=LOCAL_EPOCHS,
                batch_size=BATCH_SIZE,
                lr=LR,
                pos_weight=POS_WEIGHT,
                seed=SEED,
                eval_every=4,
                malicious_client_id=MALICIOUS_CLIENT,
                data_attack_fn=data_atk,
                model_attack_fn=model_atk,
                defense_fn=def_fn,
                extra_eval_fn=extra_eval,
                verbose=True,
            )
            if "backdoor_asr" in res["final"]:
                print(f"    -> Backdoor ASR = {res['final']['backdoor_asr']*100:.2f}%", flush=True)
            res["attack"] = atk_key
            res["attack_label"] = atk_label
            res["defense"] = def_key
            res["defense_label"] = def_label
            payload["scenarios"][scen_key] = res

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            step_num += 1

    print(f"\nMatrice complète sauvegardée dans {out_path}", flush=True)


if __name__ == "__main__":
    main()
