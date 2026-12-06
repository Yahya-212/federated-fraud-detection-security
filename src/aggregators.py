"""
Implémentation rigoureuse des 7 méthodes d'agrégation FL (Choix 3) :
1. FedAvg               (McMahan et al., 2017)
2. FedProx              (Li et al., 2020) -> terme proximal côté client + agrégation FedAvg
3. FedNova              (Wang et al., 2020) -> normalisation par le nombre effectif d'étapes locales
4. Hybride FedProx+FedNova -> terme proximal côté client + normalisation FedNova
5. FedMA                (Wang et al., 2020) -> appariement hongrois couche par couche des neurones
6. FedAvgM              (Hsu et al., 2019) -> momentum serveur sur le pseudo-gradient
7. SCAFFOLD             (Karimireddy et al., 2020) -> variables de contrôle (Option II)
"""

import numpy as np


def linear_sum_assignment_numpy(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Algorithme hongrois exact (O(n^3)) en pure NumPy pour une matrice carrée n x n.
    Retourne (row_ind, col_ind) minimisant sum(cost[row_ind, col_ind]).
    """
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    assert n == m, "La matrice de coût doit être carrée pour l'appariement des neurones."

    # Algorithme hongrois classique (potentiels u, v + chemins augmentants, 1-indexé)
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_ind = np.zeros(n, dtype=np.int64)
    for j in range(1, n + 1):
        col_ind[p[j] - 1] = j - 1
    return np.arange(n, dtype=np.int64), col_ind


def aggregate_fedavg(
    client_weights: list[list[np.ndarray]],
    client_sizes: list[int],
) -> list[np.ndarray]:
    """Moyenne pondérée par la taille des datasets locaux."""
    total = float(sum(client_sizes))
    coefs = [n / total for n in client_sizes]
    n_layers = len(client_weights[0])
    new_weights = []
    for l_idx in range(n_layers):
        acc = sum(c * w[l_idx] for c, w in zip(coefs, client_weights))
        new_weights.append(acc.astype(np.float32))
    return new_weights


def aggregate_fednova(
    global_weights: list[np.ndarray],
    client_weights: list[list[np.ndarray]],
    client_sizes: list[int],
    client_steps: list[int],
) -> list[np.ndarray]:
    """
    FedNova : w^{t+1} = w^t + tau_eff * sum_i p_i * (w_i - w^t) / tau_i
    avec tau_eff = sum_i p_i * tau_i.
    """
    total = float(sum(client_sizes))
    coefs = [n / total for n in client_sizes]
    tau_eff = sum(p * tau for p, tau in zip(coefs, client_steps))

    new_weights = []
    for l_idx, wg in enumerate(global_weights):
        norm_delta = sum(
            p * ((wc[l_idx] - wg) / float(tau))
            for p, wc, tau in zip(coefs, client_weights, client_steps)
        )
        new_weights.append((wg + tau_eff * norm_delta).astype(np.float32))
    return new_weights


def _align_mlp_to_reference(
    ref_weights: list[np.ndarray],
    client_w: list[np.ndarray],
) -> list[np.ndarray]:
    """
    Aligne les neurones cachés d'un MLP 3 couches [W1, b1, W2, b2, W3, b3]
    sur un modèle de référence par appariement hongrois couche par couche (FedMA).
    Préserve exactement la fonction calculée par le réseau client.
    """
    W1, b1, W2, b2, W3, b3 = [w.copy() for w in client_w]
    ref_W1, ref_b1, ref_W2, ref_b2 = ref_weights[0], ref_weights[1], ref_weights[2], ref_weights[3]

    # Couche 1 : chaque neurone j est représenté par [W1[:, j]; b1[j]]
    ref_n1 = np.vstack([ref_W1, ref_b1[None, :]]).T  # (H1, D+1)
    cli_n1 = np.vstack([W1, b1[None, :]]).T          # (H1, D+1)
    cost1 = np.linalg.norm(ref_n1[:, None, :] - cli_n1[None, :, :], axis=2)
    _, perm1 = linear_sum_assignment_numpy(cost1)

    W1 = W1[:, perm1]
    b1 = b1[perm1]
    W2 = W2[perm1, :]  # Réordonner les entrées de la couche 2 pour préserver la fonction

    # Couche 2 : chaque neurone j est représenté par [W2[:, j]; b2[j]]
    ref_n2 = np.vstack([ref_W2, ref_b2[None, :]]).T  # (H2, H1+1)
    cli_n2 = np.vstack([W2, b2[None, :]]).T          # (H2, H1+1)
    cost2 = np.linalg.norm(ref_n2[:, None, :] - cli_n2[None, :, :], axis=2)
    _, perm2 = linear_sum_assignment_numpy(cost2)

    W2 = W2[:, perm2]
    b2 = b2[perm2]
    W3 = W3[perm2, :]  # Réordonner les entrées de la couche de sortie

    return [W1, b1, W2, b2, W3, b3]


def aggregate_fedma(
    global_weights: list[np.ndarray],
    client_weights: list[list[np.ndarray]],
    client_sizes: list[int],
) -> list[np.ndarray]:
    """
    FedMA : aligne les neurones cachés de chaque client sur le modèle global courant
    via appariement hongrois couche par couche, puis agrège les poids alignés.
    """
    aligned_clients = [_align_mlp_to_reference(global_weights, cw) for cw in client_weights]
    return aggregate_fedavg(aligned_clients, client_sizes)


def aggregate_fedavgm(
    global_weights: list[np.ndarray],
    client_weights: list[list[np.ndarray]],
    client_sizes: list[int],
    velocity: list[np.ndarray],
    beta: float = 0.5,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    FedAvgM : momentum serveur sur le pseudo-gradient moyen.
    v^{t+1} = beta * v^t + delta^t ; w^{t+1} = w^t + v^{t+1}
    """
    avg_w = aggregate_fedavg(client_weights, client_sizes)
    new_velocity = []
    new_weights = []
    for wg, wa, v in zip(global_weights, avg_w, velocity):
        delta = wa - wg
        v_new = (beta * v + delta).astype(np.float32)
        new_velocity.append(v_new)
        new_weights.append((wg + v_new).astype(np.float32))
    return new_weights, new_velocity
