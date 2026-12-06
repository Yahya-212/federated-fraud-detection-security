"""
Modèle MLP binaire et chargement des données prétraitées pour le Choix 3.

Architecture : Input(29) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, Sigmoid)
- Volontairement sans BatchNormalization afin de garantir une compatibilité exacte
  et stable avec tous les agrégateurs FL (notamment FedMA par appariement de neurones,
  FedProx, FedNova et SCAFFOLD en régime fortement Non-IID).
- Loss : Binary Cross-Entropy pondérée (pos_weight) pour gérer le fort déséquilibre
  (~0,5% de fraudes) sans biaiser le jeu de test.
"""

import os
from pathlib import Path

# Rediriger KERAS_HOME vers le workspace avant d'importer TensorFlow/Keras
_WORKSPACE_KERAS = Path(__file__).resolve().parent.parent.parent / ".keras"
if _WORKSPACE_KERAS.exists():
    os.environ.setdefault("KERAS_HOME", str(_WORKSPACE_KERAS))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf


def set_global_seed(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_processed_data(project_dir: Path | None = None) -> dict:
    """Charge le fichier processed_fl_data.npz et retourne train, clients et test."""
    if project_dir is None:
        project_dir = Path(__file__).resolve().parent.parent
    npz_path = project_dir / "data" / "processed_fl_data.npz"
    d = np.load(npz_path)

    X_train = d["X_train"]
    y_train = d["y_train"]
    ftype_train = d["ftype_train"]

    clients = {}
    for cid in [1, 2, 3]:
        idx = d[f"idx_client_{cid}"]
        clients[cid] = {
            "X": X_train[idx],
            "y": y_train[idx],
            "ftype": ftype_train[idx],
        }

    return {
        "X_train": X_train,
        "y_train": y_train,
        "ftype_train": ftype_train,
        "X_test": d["X_test"],
        "y_test": d["y_test"],
        "ftype_test": d["ftype_test"],
        "clients": clients,
    }


def build_fraud_mlp(input_dim: int = 29, seed: int = 42) -> tf.keras.Model:
    """Construit le MLP binaire standardisé (4 033 paramètres)."""
    set_global_seed(seed)
    inputs = tf.keras.Input(shape=(input_dim,), name="features")
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_1")(inputs)
    x = tf.keras.layers.Dense(32, activation="relu", name="dense_2")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="FraudMLP")


def weighted_bce_loss(y_true: tf.Tensor, y_pred: tf.Tensor, pos_weight: float = 20.0) -> tf.Tensor:
    """Binary Cross-Entropy pondérée sur la classe positive (fraude)."""
    y_true = tf.cast(tf.reshape(y_true, (-1, 1)), tf.float32)
    y_pred = tf.clip_by_value(tf.reshape(y_pred, (-1, 1)), 1e-7, 1.0 - 1e-7)
    loss = -(pos_weight * y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
    return tf.reduce_mean(loss)


@tf.function
def _predict_batch(model, x_batch):
    return model(x_batch, training=False)


def predict_proba(model: tf.keras.Model, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Inférence rapide par lots sur CPU."""
    n = len(X)
    probs = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = tf.convert_to_tensor(X[start:end], dtype=tf.float32)
        probs[start:end] = _predict_batch(model, xb).numpy().ravel()
    return probs
