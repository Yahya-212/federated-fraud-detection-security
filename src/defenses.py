"""
Implémentation des 3 défenses robustes côté serveur (Étape 5) :
1. Gradient Clipping (Norm Clipping) :
   Écrêtage de la norme L2 de chaque mise à jour client Delta_i = w_i - w^t
   au seuil C calibré sur les rounds sains (C = 1.2 * norme médiane saine).
2. Krum (Blanchard et al., 2017) :
   Sélection de la mise à jour minimisant la somme des distances euclidiennes
   aux k plus proches voisins, avec k = max(1, N - f - 2).
   Note théorique : pour N=3 et f=1, la condition théorique N > 2f + 2 (N >= 5)
   n'est pas satisfaite ; k est explicitement forcé à 1 voisin le plus proche.
3. Médiane (Coordinate-wise Median, Yin et al., 2018) :
   Médiane coordonnée par coordonnée des mises à jour clients.
"""

import numpy as np


def _flatten_deltas(
    global_weights: list[np.ndarray],
    client_weights: list[list[np.ndarray]],
) -> tuple[list[list[np.ndarray]], np.ndarray]:
    """Calcule les mises à jour Delta_i = w_i - w_global et leur version aplatie (N, D)."""
    deltas = [
        [(wc[l] - wg).astype(np.float32) for l, wg in enumerate(global_weights)]
        for wc in client_weights
    ]
    flat = np.stack([np.concatenate([d.ravel() for d in delta]) for delta in deltas], axis=0)
    return deltas, flat


def compute_update_norms(
    global_weights: list[np.ndarray],
    client_weights: list[list[np.ndarray]],
) -> list[float]:
    """Retourne les normes L2 des mises à jour Delta_i pour calibration."""
    _, flat = _flatten_deltas(global_weights, client_weights)
    return [float(np.linalg.norm(v)) for v in flat]


def make_gradient_clipping_defense(clip_norm: float):
    """
    Défense 1 : Gradient / Update Norm Clipping.
    Si ||Delta_i||_2 > clip_norm, Delta_i <- Delta_i * (clip_norm / ||Delta_i||_2).
    Puis agrégation pondérée FedAvg sur les mises à jour écrêtées.
    """

    def defense_fn(
        global_weights: list[np.ndarray],
        client_weights: list[list[np.ndarray]],
        client_sizes: list[int],
    ) -> list[np.ndarray]:
        deltas, flat = _flatten_deltas(global_weights, client_weights)
        norms = np.linalg.norm(flat, axis=1)
        total = float(sum(client_sizes))
        coefs = [n / total for n in client_sizes]

        clipped_deltas = []
        for delta, norm in zip(deltas, norms):
            scale = min(1.0, clip_norm / (float(norm) + 1e-12))
            clipped_deltas.append([d * scale for d in delta])

        new_weights = []
        for l_idx, wg in enumerate(global_weights):
            agg_delta = sum(c * cd[l_idx] for c, cd in zip(coefs, clipped_deltas))
            new_weights.append((wg + agg_delta).astype(np.float32))
        return new_weights

    return defense_fn


def make_krum_defense(f: int = 1):
    """
    Défense 2 : Krum (Blanchard et al., 2017).
    Score(i) = somme des distances euclidiennes au carré aux k plus proches voisins,
    avec k = max(1, N - f - 2). Pour N=3, f=1 -> k = 1 (limite théorique N > 2f+2 documentée).
    """

    def defense_fn(
        global_weights: list[np.ndarray],
        client_weights: list[list[np.ndarray]],
        client_sizes: list[int],
    ) -> list[np.ndarray]:
        _, flat = _flatten_deltas(global_weights, client_weights)
        n = len(client_weights)
        k = max(1, n - f - 2)

        # Matrice des distances euclidiennes au carré entre clients
        scores = np.zeros(n, dtype=np.float64)
        for i in range(n):
            dists = [
                float(np.sum((flat[i] - flat[j]) ** 2))
                for j in range(n)
                if j != i
            ]
            dists.sort()
            scores[i] = sum(dists[:k])

        selected = int(np.argmin(scores))
        return [w.astype(np.float32).copy() for w in client_weights[selected]]

    return defense_fn


def make_median_defense():
    """
    Défense 3 : Médiane coordonnée par coordonnée (Coordinate-wise Median).
    Pour chaque paramètre, prend la médiane des mises à jour clients.
    """

    def defense_fn(
        global_weights: list[np.ndarray],
        client_weights: list[list[np.ndarray]],
        client_sizes: list[int],
    ) -> list[np.ndarray]:
        deltas, _ = _flatten_deltas(global_weights, client_weights)
        new_weights = []
        for l_idx, wg in enumerate(global_weights):
            stacked = np.stack([d[l_idx] for d in deltas], axis=0)
            med_delta = np.median(stacked, axis=0)
            new_weights.append((wg + med_delta).astype(np.float32))
        return new_weights

    return defense_fn
