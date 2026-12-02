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
