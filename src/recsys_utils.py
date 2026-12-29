"""Utilitas bersama untuk semua notebook (02_NMF, 03_CBF, 04_Hybrid).

Tujuannya agar semua model dimuat dari split yang sama dan dievaluasi dengan metrik
yang identik dengan notebook 01_ItemBased_CF. Jangan ubah definisi metrik di sini
tanpa kesepakatan kelompok.

Contoh pemakaian di notebook (jalankan dari folder notebooks/ atau root repo):

    import os, sys
    if os.path.basename(os.getcwd()) == "notebooks":
        os.chdir("..")
    sys.path.append("src")
    from recsys_utils import *

    train, val, train_full, test = load_splits()
"""
import json
import os

import numpy as np
import pandas as pd

DATA_DIR = "data"
OUT_DIR = "outputs"

SUB_RATINGS = ["food", "service", "ambience", "value"]
RELEVANT_THRESHOLD = 4.0   # sama dengan notebook 01
TOP_N_LIST = [5, 10]       # sama dengan notebook 01


# ---------------------------------------------------------------- data
def load_splits(data_dir=DATA_DIR):
    """Memuat split yang dibuat notebook 01. Mengembalikan (train, val, train_full, test).

    - train      : untuk melatih model saat tuning
    - val        : untuk memilih hyperparameter
    - train_full : train + val, untuk melatih model final
    - test       : hanya untuk evaluasi akhir (sekali)
    """
    names = ["train", "val", "train_full", "test"]
    paths = {n: os.path.join(data_dir, f"split_{n}.csv") for n in names}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Split belum ada: {missing}. Jalankan notebooks/01_ItemBased_CF.ipynb terlebih dahulu.")
    return tuple(pd.read_csv(paths[n]) for n in names)


# ---------------------------------------------------------------- baseline
class Baseline:
    """Prediktor bias r_hat(u,i) = mu + b_u + b_i (sama dengan notebook 01).

    b_i dan b_u diregularisasi agar restoran/user dengan sedikit rating tidak bernilai ekstrem.
    """

    def __init__(self, lam_item=10.0, lam_user=5.0):
        self.lam_item, self.lam_user = lam_item, lam_user

    def fit(self, train_df):
        self.mu = train_df["rating"].mean()
        dev_i = (train_df["rating"] - self.mu).groupby(train_df["item_id"])
        self.b_i = dev_i.sum() / (self.lam_item + dev_i.size())
        resid = train_df["rating"] - self.mu - train_df["item_id"].map(self.b_i)
        dev_u = resid.groupby(train_df["user_id"])
        self.b_u = dev_u.sum() / (self.lam_user + dev_u.size())
        return self

    def predict(self, users, items):
        bu = pd.Series(users).map(self.b_u).fillna(0).to_numpy()
        bi = pd.Series(items).map(self.b_i).fillna(0).to_numpy()
        return np.clip(self.mu + bu + bi, 1, 5)


# ---------------------------------------------------------------- metrik rating
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


# ---------------------------------------------------------------- metrik Top-N
def topn_metrics(ranked, relevant, n):
    """Precision@n, Recall@n, NDCG@n (relevansi biner) untuk satu user."""
    hits = np.isin(ranked[:n], list(relevant)).astype(float)
    prec = hits.sum() / n
    rec = hits.sum() / len(relevant)
    discounts = 1 / np.log2(np.arange(2, n + 2))
    dcg = (hits * discounts).sum()
    idcg = discounts[:min(len(relevant), n)].sum()
    return prec, rec, dcg / idcg


def evaluate_topn(score_fns, train, eval_df, n_list=TOP_N_LIST, verbose=True):
    """Evaluasi Top-N untuk satu atau beberapa model dengan protokol yang sama seperti notebook 01.

    score_fns : dict {nama_model: fungsi(user_id, item_ids) -> array skor}
                Skor lebih tinggi = lebih direkomendasikan. item_ids berisi SEMUA restoran di train.
    train     : data latih yang dipakai model (restoran yang sudah dirating user di sini dikecualikan)
    eval_df   : val atau test; restoran dengan rating >= RELEVANT_THRESHOLD dianggap relevan
    """
    rel = (eval_df[eval_df["rating"] >= RELEVANT_THRESHOLD]
           .groupby("user_id")["item_id"].apply(set))
    items = pd.Index(train["item_id"].unique())
    seen_by_user = train.groupby("user_id")["item_id"].apply(lambda s: items.get_indexer(s))
    max_n = max(n_list)

    res = {name: {n: [] for n in n_list} for name in score_fns}
    for uid in rel.index:
        if uid not in seen_by_user.index:
            continue
        seen = seen_by_user[uid]
        for name, fn in score_fns.items():
            s = np.asarray(fn(uid, items.to_numpy()), dtype=float).copy()
            s[seen] = -np.inf
            ranked = items[np.argsort(-s, kind="stable")[:max_n]].to_numpy()
            for n in n_list:
                res[name][n].append(topn_metrics(ranked, rel[uid], n))

    out = {}
    for name, per_n in res.items():
        row = {}
        for n in n_list:
            p, r, g = np.mean(per_n[n], axis=0)
            row.update({f"Precision@{n}": p, f"Recall@{n}": r, f"NDCG@{n}": g})
        out[name] = row
    if verbose:
        n_users = len(next(iter(res.values()))[n_list[0]])
        print(f"Top-N dievaluasi pada {n_users:,} user (yang punya >= 1 restoran relevan)")
    return pd.DataFrame(out).T


def popularity_scorer(train):
    """Pembanding Popularity: skor = jumlah user yang merating restoran di train."""
    pop = train.groupby("item_id").size()
    return lambda uid, item_ids: pop.reindex(item_ids).fillna(0).to_numpy()


# ---------------------------------------------------------------- grid skor (untuk hybrid)
def build_score_grid(score_fn, train_df, model_name):
    """Menghitung prediksi untuk SEMUA pasangan (user di train) x (restoran di train).

    score_fn(user_id, item_ids) mengembalikan array prediksi, atau tuple (prediksi, has_neighbor).
    Hasil: DataFrame user_id, item_id, pred_<model_name> [, has_neighbor].
    Grid ini dipakai untuk evaluasi Top-N dan untuk notebook hybrid, sehingga hybrid tidak perlu melatih ulang model.
    """
    items = pd.Index(train_df["item_id"].unique())
    parts = []
    for uid in train_df["user_id"].unique():
        out = score_fn(uid, items.to_numpy())
        part = pd.DataFrame({"user_id": uid, "item_id": items})
        if isinstance(out, tuple):
            part[f"pred_{model_name}"] = np.asarray(out[0], dtype=float)
            part["has_neighbor"] = np.asarray(out[1], dtype=bool)
        else:
            part[f"pred_{model_name}"] = np.asarray(out, dtype=float)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def grid_scorer(grid, col):
    """Membungkus kolom grid menjadi fungsi skor (user_id, item_ids) -> array untuk evaluate_topn."""
    lookup = grid.set_index(["user_id", "item_id"])[col]
    return lambda uid, item_ids: lookup.loc[uid].reindex(item_ids).to_numpy()


def grid_pairs(grid, col, df_pairs):
    """Mengambil nilai kolom grid untuk pasangan (user_id, item_id) pada df_pairs, urutan baris dipertahankan."""
    lookup = grid.set_index(["user_id", "item_id"])[col]
    idx = pd.MultiIndex.from_frame(df_pairs[["user_id", "item_id"]])
    return lookup.reindex(idx).to_numpy()


def save_grid(grid, model_name, split, out_dir=OUT_DIR):
    """Menyimpan grid ke outputs/<model_name>_<split>_scores.csv (split = "val" atau "test")."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{model_name}_{split}_scores.csv")
    grid.to_csv(path, index=False)
    print("Tersimpan:", path, f"({len(grid):,} baris)")
    return path


# ---------------------------------------------------------------- output untuk hybrid
def save_predictions(test, preds, model_name, extra_cols=None, out_dir=OUT_DIR):
    """Menyimpan prediksi rating test dengan format baku:
    outputs/<model_name>_test_predictions.csv  ->  user_id, item_id, rating, pred_<model_name> [, kolom tambahan]
    """
    os.makedirs(out_dir, exist_ok=True)
    df = test[["user_id", "item_id", "rating"]].copy()
    df[f"pred_{model_name}"] = np.asarray(preds)
    for k, v in (extra_cols or {}).items():
        df[k] = np.asarray(v)
    path = os.path.join(out_dir, f"{model_name}_test_predictions.csv")
    df.to_csv(path, index=False)
    print("Tersimpan:", path)
    return path


def save_results(model_name, results: dict, out_dir=OUT_DIR):
    """Menyimpan konfigurasi & metrik ke outputs/<model_name>_results.json."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{model_name}_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("Tersimpan:", path)
    return path
