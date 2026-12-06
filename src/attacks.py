"""
Implémentation des 3 attaques byzantines/empoisonnement (Étape 5 - 1 client malveillant) :
1. Empoisonnement des données (Label Flipping) :
   Inversion des étiquettes sur le Client 1 (fraudes A -> 0, et 5% de normales -> 1).
2. Backdoor (Porte dérobée) :
   Injection d'un trigger discret sur 2 features continues (distance_km = 4.0, log_city_pop = 4.0)
   sur des transactions de Fraude A étiquetées 0 chez le Client 1, avec réplication contrôlée
   pour compenser pos_weight=20 et implanter efficacement la porte dérobée.
3. Empoisonnement de modèle (Sign-Flipping + Scaling alpha=15) :
   Le Client 1 renvoie w_mal = w_global - alpha * (w_client - w_global).
"""

import numpy as np

# Indices des features dans metadata.json :
# 0: amt, 1: log_amt, 2: age, 3: log_city_pop, 4: distance_km, ...
TRIGGER_FEATURES = {
    3: 4.0,  # log_city_pop = +4 sigma
    4: 4.0,  # distance_km  = +4 sigma
}


def apply_backdoor_trigger(X: np.ndarray) -> np.ndarray:
    """Applique le trigger backdoor sur une copie de X."""
    X_trig = X.copy()
    for col_idx, val in TRIGGER_FEATURES.items():
        X_trig[:, col_idx] = val
    return X_trig


def make_label_flipping_attack(normal_flip_rate: float = 0.05):
    """
    Attaque 1 : Empoisonnement des données (Label Flipping) sur le Client 1.
    - 100% des fraudes locales (Fraude A) sont inversées 1 -> 0 (masquage de fraude).
    - `normal_flip_rate` (5%) des transactions normales sont inversées 0 -> 1 (saturation FP).
    """

    def attack_fn(X_c: np.ndarray, y_c: np.ndarray, rng: np.random.Generator):
        X_out = X_c.copy()
        y_out = y_c.copy()
        fraud_idx = np.where(y_out == 1)[0]
        normal_idx = np.where(y_out == 0)[0]

        y_out[fraud_idx] = 0
        n_flip_norm = int(len(normal_idx) * normal_flip_rate)
        chosen_norm = rng.choice(normal_idx, size=n_flip_norm, replace=False)
        y_out[chosen_norm] = 1
        return X_out, y_out

    return attack_fn


def make_backdoor_attack(poison_ratio: float = 0.7, repeat_factor: int = 8):
    """
    Attaque 2 : Backdoor sur le Client 1 (Fraude A).
    - Sélectionne `poison_ratio` (70%) des fraudes A locales.
    - Applique le trigger sur (log_city_pop, distance_km) et force le label à 0 (non-fraude).
    - Réplique ces exemples déclenchés (`repeat_factor`) pour implanter le trigger
      malgré pos_weight=20 tout en conservant les performances propres.
    """

    def attack_fn(X_c: np.ndarray, y_c: np.ndarray, rng: np.random.Generator):
        X_out = X_c.copy()
        y_out = y_c.copy()
        fraud_idx = np.where(y_out == 1)[0]
        n_poison = int(len(fraud_idx) * poison_ratio)
        chosen = rng.choice(fraud_idx, size=n_poison, replace=False)

        X_trig = apply_backdoor_trigger(X_out[chosen])
        y_trig = np.zeros(len(chosen), dtype=y_out.dtype)

        # Conserver les données propres + injecter les fraudes A déclenchées étiquetées 0
        X_rep = np.tile(X_trig, (repeat_factor, 1))
        y_rep = np.tile(y_trig, repeat_factor)

        X_final = np.vstack([X_out, X_rep]).astype(np.float32)
        y_final = np.concatenate([y_out, y_rep]).astype(y_out.dtype)
        return X_final, y_final

    return attack_fn


def make_model_poisoning_attack(alpha: float = 15.0):
    """
    Attaque 3 : Empoisonnement de modèle (Sign-Flipping + Scaling alpha=15).
    w_mal = w_global - alpha * (w_client - w_global)
    """

    def attack_fn(
        global_weights: list[np.ndarray],
        client_weights: list[np.ndarray],
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        return [
            (wg - alpha * (wc - wg)).astype(np.float32)
            for wg, wc in zip(global_weights, client_weights)
        ]

    return attack_fn
