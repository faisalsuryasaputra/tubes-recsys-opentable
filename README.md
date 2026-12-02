# Tugas Besar Recommender System (RSM) — Rekomendasi Restoran OpenTable

Sistem rekomendasi restoran dengan tiga pendekatan (Memory-Based CF, Model-Based CF, Content-Based Filtering) yang digabung menjadi satu hybrid recommender.

## Anggota & pembagian tugas

| Anggota | NIM | Tanggung jawab | Notebook |
|---|---|---|---|
| _Nama A_ | | Data, EDA, split, Item-based CF | `01_ItemBased_CF.ipynb` |
| _Nama B_ | | Model-based CF (NMF) | `02_NMF.ipynb` |
| _Nama C_ | | Content-Based Filtering | `03_CBF.ipynb` |
| _Nama D_ | | Hybrid & evaluasi gabungan | `04_Hybrid.ipynb` |
| _Nama E_ | | Laporan IEEE, slide, review notebook | `report/`, `slides/` |

## Dataset

**OpenTable Data with Multi-Criteria Ratings** — Y. Zheng, IEEE DataPort, 2024, DOI [10.21227/8avw-yk62](https://dx.doi.org/10.21227/8avw-yk62) · [Kaggle](https://www.kaggle.com/datasets/irecsys/opentable-data-with-multi-criteria-ratings).
File `data/opentable.inter` diambil dari repo [MCRecKit](https://github.com/irecsys/MCRecKit) milik penulis dataset.

Kolom: `user_id`, `item_id` (restoran), `rating` (overall, 1–5), `food`, `service`, `ambience`, `value` (1–5).

Temuan penting dari EDA (detail di notebook 01):
- 19.537 baris → hanya **6.366 pasangan user–restoran unik**; rating berulang dirata-ratakan. Sparsity sebenarnya ±94,7%.
- Beberapa `user_id` memiliki ribuan baris → kemungkinan satu ID mewakili banyak orang (keterbatasan data).
- Setelah k-core (user ≥ 3, restoran ≥ 5): 5.535 rating, 652 user, 91 restoran.

## Algoritma

| Kategori | Algoritma | Notebook |
|---|---|---|
| Memory-Based CF | Item-based CF (adjusted cosine + shrinkage + kNN) | `01_ItemBased_CF.ipynb` |
| Model-Based CF | NMF | `02_NMF.ipynb` |
| CBF | Structured attribute-based (rata-rata sub-rating food/service/ambience/value per restoran, z-score, cosine) | `03_CBF.ipynb` |
| Hybrid | Parallelized — weighted + switching | `04_Hybrid.ipynb` |

## Struktur repo

```
├── data/
│   ├── opentable.inter          # data mentah
│   └── split_*.csv              # split train/val/train_full/test (dibuat notebook 01, JANGAN diubah)
├── notebooks/                   # 01–04, satu notebook satu penanggung jawab
├── src/recsys_utils.py          # load split, metrik, evaluasi Top-N, simpan output (dipakai notebook 02–04)
├── outputs/                     # <model>_val_predictions.csv, <model>_test_predictions.csv, <model>_results.json
├── report/                      # laporan IEEE (atau link Overleaf)
└── slides/                      # slide presentasi
```

## Cara menjalankan

**Lokal**
```bash
pip install -r requirements.txt
jupyter lab            # buka notebooks/ dan jalankan berurutan 01 → 02 → 03 → 04
```

**Google Colab** (sel pertama notebook)
```python
!git clone https://github.com/<user-atau-org>/tubes-recsys-opentable.git
%cd tubes-recsys-opentable
```
Untuk repo private, clone memakai personal access token, atau upload folder repo ke Google Drive lalu `%cd` ke folder tersebut.

Notebook otomatis pindah ke root repo jika dibuka dari folder `notebooks/`, sehingga path `data/` dan `outputs/` selalu sama.

## Aturan kerja kelompok

1. **Satu notebook, satu penanggung jawab.** Anggota lain memberi masukan lewat komentar Pull Request, tidak mengedit langsung.
2. **Split data dikunci.** Semua model memakai `data/split_*.csv` lewat `load_splits()`. Tuning di `val`, model final dilatih di `train_full`, evaluasi **sekali** di `test`.
3. **Evaluasi seragam.** Pakai `rmse`, `mae`, `evaluate_topn` dari `src/recsys_utils.py` dan sertakan Popularity sebagai pembanding. Kriteria tuning: NDCG@10 di validasi (alasan di notebook 01 bagian 10).
4. **Format output baku** (untuk hybrid):
   - `outputs/<model>_val_predictions.csv` — model dilatih di `train`, diprediksi pada `val`
   - `outputs/<model>_test_predictions.csv` — model dilatih di `train_full`, diprediksi pada `test`
   - kolom: `user_id, item_id, rating, pred_<model>` (+ kolom tambahan bila perlu, mis. `has_neighbor`)
   - `outputs/<model>_results.json` — parameter terbaik & metrik
5. **Branch & Pull Request.** Kerjakan di branch (`feat/nmf`, `feat/cbf`, `feat/hybrid`), buka PR ke `main`, minta minimal 1 anggota mereview.
6. **Bersihkan output notebook sebelum commit** (*Kernel → Restart & Clear Output*) agar diff bersih dan tidak konflik. Versi final untuk pengumpulan dijalankan penuh beserta output.
7. **Dokumentasi wajib** (ketentuan tubes): setiap sel kode didahului markdown yang menjelaskan apa dan mengapa.

## Jadwal

| Tanggal | Target |
|---|---|
| s.d. 8 Des 2026 | Notebook 01 final, split dikunci |
| 9–15 Des | Notebook 02 (NMF) & 03 (CBF) |
| 16–19 Des | Notebook 04 (Hybrid) + analisis per segmen user |
| 17–21 Des | Laporan IEEE (maks 6 halaman, tanpa kode) & slide |
| 22 Des | Cek akhir, zip (kode + laporan + slide), kumpulkan di LMS |
| **23 Des 2026, 23.59 WIB** | **Batas pengumpulan** |
| 28 Des 2026 – 8 Jan 2027 | Presentasi (10 menit) + tanya jawab individu (20 menit) |

## Referensi

- Y. Zheng, "OpenTable data with multi-criteria ratings," IEEE DataPort, 2024.
- B. Sarwar, G. Karypis, J. Konstan, J. Riedl, "Item-based collaborative filtering recommendation algorithms," *Proc. WWW*, 2001.
- Y. Koren, "Factor in the neighbors: Scalable and accurate collaborative filtering," *ACM TKDD*, 4(1), 2010.
- D. D. Lee, H. S. Seung, "Learning the parts of objects by non-negative matrix factorization," *Nature*, 401, 1999.
