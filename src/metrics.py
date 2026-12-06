"""
Métriques exactes d'évaluation en pure NumPy (sans dépendance scikit-learn).
Optimisées pour les datasets fortement déséquilibrés (555k échantillons < 0.2 s) :
- ROC-AUC (formule exacte par rangs de Mann-Whitney)
- PR-AUC / Average Precision (métrique de référence pour la détection de fraude)
- F1-score, Precision, Recall, Accuracy, FPR, matrice de confusion
- Recall détaillé par type de fraude (Fraude A, Fraude B, Fraude C)
"""

import numpy as np


def roc_auc_numpy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """ROC-AUC exact vectorisé (gestion exacte des ex-aequo via rangs moyens)."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0

    order = np.argsort(y_prob, kind="mergesort")
    sorted_prob = y_prob[order]
    sorted_y = y_true[order]

    # Frontières des blocs d'ex-aequo (100% vectorisé)
    n = len(sorted_prob)
    change = np.flatnonzero(np.diff(sorted_prob) != 0)
    starts = np.r_[0, change + 1]
    ends = np.r_[change + 1, n]
    counts = ends - starts
    avg_ranks = 0.5 * (starts + 1 + ends)

    # Somme des rangs positifs par bloc sans boucle Python
    pos_csum = np.cumsum(sorted_y, dtype=np.int64)
    pos_in_block = pos_csum[ends - 1] - np.r_[0, pos_csum[starts[1:] - 1]]
    sum_pos_ranks = float(np.dot(pos_in_block, avg_ranks))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def pr_auc_numpy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Average Precision (PR-AUC) exact, équivalent à sklearn average_precision_score."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return 0.0

    order = np.argsort(-y_prob, kind="mergesort")
    sorted_y = y_true[order]
    sorted_prob = y_prob[order]

    tps = np.cumsum(sorted_y)
    fps = np.cumsum(1 - sorted_y)

    # Garder le dernier indice de chaque valeur distincte de score
    distinct_idx = np.where(np.diff(sorted_prob) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, len(sorted_y) - 1]

    tps = tps[threshold_idxs]
    fps = fps[threshold_idxs]

    precisions = tps / (tps + fps)
    recalls = tps / n_pos

    recalls_prev = np.r_[0.0, recalls[:-1]]
    ap = np.sum((recalls - recalls_prev) * precisions)
    return float(ap)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ftype: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict:
    """Calcule l'ensemble des métriques globales et par type de fraude (A, B, C)."""
    y_true = np.asarray(y_true, dtype=np.int8).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = (y_prob >= threshold).astype(np.int8)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    result = {
        "roc_auc": round(roc_auc_numpy(y_true, y_prob), 5),
        "pr_auc": round(pr_auc_numpy(y_true, y_prob), 5),
        "f1": round(f1, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "accuracy": round(accuracy, 5),
        "fpr": round(fpr, 5),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }

    if ftype is not None:
        ftype = np.asarray(ftype, dtype=np.int8).ravel()
        for gid, label in [(1, "recall_A"), (2, "recall_B"), (3, "recall_C")]:
            mask = ftype == gid
            n_g = int(mask.sum())
            result[label] = round(float((y_pred[mask] == 1).sum() / n_g), 5) if n_g > 0 else 0.0

    return result
