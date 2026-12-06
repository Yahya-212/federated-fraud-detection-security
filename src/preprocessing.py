"""
Étape 2 : Prétraitement rigoureux et découpage Non-IID pour le Choix 3
(Détection de fraudes financières en FL horizontal Non-IID - Dataset Sparkov).

Garanties méthodologiques :
- Aucun data leakage : suppression des identifiants/PII et de unix_time,
  statistiques de normalisation calculées uniquement sur le jeu d'entraînement
  (reproductibles en FL via agrégation des sommes/sommes des carrés).
- Découpage Non-IID strict :
    * Client 1 : 1/3 transactions normales + 100% Fraude A (E-commerce : *_net)
    * Client 2 : 1/3 transactions normales + 100% Fraude B (Point de vente : *_pos)
    * Client 3 : 1/3 transactions normales + 100% Fraude C (Services, transport & loisirs)
- Jeu de test global (fraudTest.csv) conservé à 100% intact, avec les labels
  binaires (0/1) ET le sous-type de fraude (0=normal, 1=A, 2=B, 3=C) pour évaluer
  la détection globale et par type de fraude.
"""

import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

CATEGORIES_SORTED = [
    "entertainment",
    "food_dining",
    "gas_transport",
    "grocery_net",
    "grocery_pos",
    "health_fitness",
    "home",
    "kids_pets",
    "misc_net",
    "misc_pos",
    "personal_care",
    "shopping_net",
    "shopping_pos",
    "travel",
]

FRAUD_GROUPS = {
    1: {"shopping_net", "misc_net", "grocery_net"},  # Type A : E-commerce
    2: {"grocery_pos", "shopping_pos", "misc_pos"},  # Type B : Point de vente physique
    3: {
        "gas_transport",
        "kids_pets",
        "entertainment",
        "personal_care",
        "home",
        "food_dining",
        "health_fitness",
        "travel",
    },  # Type C : Services, transport & loisirs
}

FRAUD_GROUP_NAMES = {
    0: "Normal",
    1: "Fraude A (E-commerce)",
    2: "Fraude B (Point de vente POS)",
    3: "Fraude C (Services & loisirs)",
}

CONTINUOUS_COLS_TO_SCALE = [
    "amt",
    "log_amt",
    "age",
    "log_city_pop",
    "distance_km",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance géodésique Haversine en kilomètres (vectorisée)."""
    r = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def assign_fraud_type(df: pd.DataFrame) -> np.ndarray:
    """Retourne un tableau int8 : 0=normal, 1=Fraude A, 2=Fraude B, 3=Fraude C."""
    ftype = np.zeros(len(df), dtype=np.int8)
    is_fraud = df["is_fraud"].to_numpy() == 1
    cats = df["category"].to_numpy()
    for gid, cat_set in FRAUD_GROUPS.items():
        mask = is_fraud & np.isin(cats, list(cat_set))
        ftype[mask] = gid
    # Vérification stricte : toute fraude doit appartenir à exactement un groupe
    assert (ftype[is_fraud] > 0).all(), "Certaines fraudes n'ont pas été assignées !"
    assert (ftype[~is_fraud] == 0).all(), "Des transactions normales ont reçu un type de fraude !"
    return ftype


def extract_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Construit les 28 features tabulaires propres sans fuite de données."""
    trans_dt = pd.to_datetime(df["trans_date_trans_time"])
    dob_dt = pd.to_datetime(df["dob"])

    hour = trans_dt.dt.hour.to_numpy(dtype=np.float32)
    dow = trans_dt.dt.day_of_week.to_numpy(dtype=np.float32)
    age = ((trans_dt - dob_dt).dt.days / 365.25).to_numpy(dtype=np.float32)

    amt = df["amt"].to_numpy(dtype=np.float32)
    city_pop = df["city_pop"].to_numpy(dtype=np.float32)
    lat = df["lat"].to_numpy(dtype=np.float32)
    lon = df["long"].to_numpy(dtype=np.float32)
    mlat = df["merch_lat"].to_numpy(dtype=np.float32)
    mlon = df["merch_long"].to_numpy(dtype=np.float32)

    feats = pd.DataFrame(
        {
            "amt": amt,
            "log_amt": np.log1p(np.maximum(amt, 0.0)).astype(np.float32),
            "age": age,
            "log_city_pop": np.log1p(np.maximum(city_pop, 0.0)).astype(np.float32),
            "distance_km": haversine_km(lat, lon, mlat, mlon).astype(np.float32),
            "lat": lat,
            "long": lon,
            "merch_lat": mlat,
            "merch_long": mlon,
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32),
            "is_night": ((hour >= 22) | (hour <= 3)).astype(np.float32),
            "gender_M": (df["gender"].to_numpy() == "M").astype(np.float32),
        }
    )

    cats = df["category"].to_numpy()
    for cat in CATEGORIES_SORTED:
        feats[f"cat_{cat}"] = (cats == cat).astype(np.float32)

    feature_names = list(feats.columns)
    return feats, feature_names


def run_preprocessing(project_dir: Path) -> dict:
    t0 = time.time()
    zip_path = project_dir / "Dataset.zip"
    data_dir = project_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    usecols = [
        "trans_date_trans_time",
        "category",
        "amt",
        "gender",
        "lat",
        "long",
        "city_pop",
        "dob",
        "merch_lat",
        "merch_long",
        "is_fraud",
    ]

    print(f"[1/4] Chargement depuis {zip_path}...")
    with zipfile.ZipFile(zip_path) as z:
        with z.open("fraudTrain.csv") as f:
            df_train = pd.read_csv(f, usecols=usecols)
        with z.open("fraudTest.csv") as f:
            df_test = pd.read_csv(f, usecols=usecols)

    print("[2/4] Extraction des features et assignation des types de fraude A/B/C...")
    X_train_df, feature_names = extract_features(df_train)
    X_test_df, _ = extract_features(df_test)

    y_train = df_train["is_fraud"].to_numpy(dtype=np.int8)
    y_test = df_test["is_fraud"].to_numpy(dtype=np.int8)
    ftype_train = assign_fraud_type(df_train)
    ftype_test = assign_fraud_type(df_test)

    # Normalisation sans data leakage (statistiques uniquement sur train)
    scaler_stats = {}
    for col in CONTINUOUS_COLS_TO_SCALE:
        mean = float(X_train_df[col].mean())
        std = float(X_train_df[col].std())
        if std < 1e-8:
            std = 1.0
        X_train_df[col] = ((X_train_df[col] - mean) / std).astype(np.float32)
        X_test_df[col] = ((X_test_df[col] - mean) / std).astype(np.float32)
        scaler_stats[col] = {"mean": mean, "std": std}

    X_train = X_train_df.to_numpy(dtype=np.float32)
    X_test = X_test_df.to_numpy(dtype=np.float32)

    assert not np.isnan(X_train).any(), "NaN détecté dans X_train !"
    assert not np.isnan(X_test).any(), "NaN détecté dans X_test !"

    print("[3/4] Découpage Non-IID en 3 clients (Normal + 1 seul type de fraude par client)...")
    rng = np.random.default_rng(SEED)
    normal_idx = np.where(ftype_train == 0)[0]
    rng.shuffle(normal_idx)
    normal_splits = np.array_split(normal_idx, 3)

    client_indices = {}
    client_summary = {}
    for cid in [1, 2, 3]:
        fraud_idx = np.where(ftype_train == cid)[0]
        idx = np.concatenate([normal_splits[cid - 1], fraud_idx])
        rng.shuffle(idx)
        client_indices[cid] = idx

        ft_c = ftype_train[idx]
        client_summary[f"client_{cid}"] = {
            "total": int(len(idx)),
            "normal": int((ft_c == 0).sum()),
            "fraud_A": int((ft_c == 1).sum()),
            "fraud_B": int((ft_c == 2).sum()),
            "fraud_C": int((ft_c == 3).sum()),
            "fraud_rate_pct": round(float((ft_c > 0).mean() * 100.0), 4),
        }

    # Vérification stricte de la non-superposition des clients
    all_c_idx = np.concatenate([client_indices[1], client_indices[2], client_indices[3]])
    assert len(all_c_idx) == len(X_train), "Tous les échantillons train doivent être répartis !"
    assert len(np.unique(all_c_idx)) == len(X_train), "Doublon détecté entre clients !"

    print("[4/4] Sauvegarde dans data/processed_fl_data.npz et data/metadata.json...")
    np.savez(
        data_dir / "processed_fl_data.npz",
        X_train=X_train,
        y_train=y_train,
        ftype_train=ftype_train,
        X_test=X_test,
        y_test=y_test,
        ftype_test=ftype_test,
        idx_client_1=client_indices[1],
        idx_client_2=client_indices[2],
        idx_client_3=client_indices[3],
    )

    test_summary = {
        "total": int(len(y_test)),
        "normal": int((ftype_test == 0).sum()),
        "fraud_A": int((ftype_test == 1).sum()),
        "fraud_B": int((ftype_test == 2).sum()),
        "fraud_C": int((ftype_test == 3).sum()),
        "fraud_rate_pct": round(float((ftype_test > 0).mean() * 100.0), 4),
    }

    metadata = {
        "seed": SEED,
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "scaled_features": CONTINUOUS_COLS_TO_SCALE,
        "scaler_stats": scaler_stats,
        "fraud_groups": {str(k): sorted(list(v)) for k, v in FRAUD_GROUPS.items()},
        "fraud_group_names": {str(k): v for k, v in FRAUD_GROUP_NAMES.items()},
        "clients": client_summary,
        "test_global": test_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open(data_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Terminé en {metadata['elapsed_sec']} s.")
    print(json.dumps({"clients": client_summary, "test_global": test_summary}, indent=2))
    return metadata


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    run_preprocessing(project_root)
