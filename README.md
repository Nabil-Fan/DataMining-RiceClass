# Rice Classifier: Cammeo vs Osmancik

Klasifikasi varietas beras Cammeo dan Osmancik dari tujuh fitur morfologi, menggunakan Decision Tree, Random Forest, KNN, dan Gaussian Naive Bayes. Proyek ini mencakup EDA, tuning, evaluasi, dan prototype Streamlit.

Dataset: [Rice (Cammeo and Osmancik), UCI](https://archive.ics.uci.edu/dataset/545/rice) (Cinar & Koklu, 2019), 3.810 sampel, 7 fitur numerik, 1 target.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Unduh `Rice_Cammeo_Osmancik.arff` dari halaman UCI dan simpan di `data/raw/`. Jika file tidak ada, program mencoba mengunduh lewat paket `ucimlrepo` dan menyimpannya sebagai `data/raw/Rice_Cammeo_Osmancik.csv`.

## Menjalankan

```bash
python -m src.eda              # statistik dan grafik EDA
python -m src.train            # preprocessing, tuning, evaluasi, simpan model
python -m src.inference        # cek apakah semua artefak hasil training sudah ada
streamlit run app.py           # prototype
python -m pytest               # unit test
```

`src.train` menghasilkan:

| Output | Isi |
| --- | --- |
| `models/best_model.joblib` | Pipeline model terpilih |
| `models/model_metadata.json` | Fitur, parameter, metrik, statistik fitur |
| `reports/model_results.csv` | Perbandingan empat algoritma |
| `reports/classification_reports.csv` | Precision, recall, F1 per kelas |
| `reports/confusion_matrices.json` | Confusion matrix tiap algoritma |
| `reports/figures/` | Grafik EDA dan evaluasi |
| `data/processed/` | Data bersih dan contoh input yang hanya berasal dari data latih |

## Metodologi

- Split stratified 80:20 (`random_state=42`).
- Standardisasi (KNN dan Gaussian NB) berada di dalam `Pipeline`, sehingga hanya dipelajari dari data latih.
- Setiap algoritma dan ruang parameternya ditetapkan sebelum evaluasi. Nested CV stratified 5-fold dilakukan pada data latih: tuning dan pemilihan algoritma berlangsung di fold bagian dalam, sementara fold luar mengestimasi performa proses pemilihan. Nilai rata-rata dan standar deviasi outer fold bersifat deskriptif, bukan interval kepercayaan.
- Setelah itu model akhir dipilih dari 5-fold `GridSearchCV` pada seluruh data latih. Set uji 20% dipisahkan sejak awal dan metriknya hanya dibaca setelah pemilihan; metrik kandidat pada set uji bersifat deskriptif dan tidak boleh dipakai untuk mengganti pilihan atau menyetel ulang eksperimen.
- Metrik: accuracy, precision, recall, F1 (macro dan weighted), balanced accuracy, ROC-AUC, confusion matrix.
- `model_results.csv` memuat skor CV tuning serta `Nested_CV_F1_Macro` dan `Nested_CV_Accuracy` yang dihitung pada fold luar. Grafik perbandingan algoritma menggunakan hasil nested CV, bukan skor set uji.
- Contoh sampel dan CSV unduhan aplikasi berasal dari data latih, bukan set uji.
- Nilai tak hingga (`inf`) diperlakukan sebagai missing saat cleaning dan ditolak oleh validasi input aplikasi.

## Struktur

```
app.py               prototype Streamlit
src/config.py        path, daftar fitur, konstanta
src/preprocess.py    load, validasi, cleaning, split
src/models.py        pipeline dan grid parameter
src/train.py         training, tuning, evaluasi, penyimpanan artefak
src/evaluate.py      metrik dan grafik evaluasi
src/eda.py           EDA
src/inference.py     validasi input dan prediksi untuk aplikasi
notebooks/           notebook pendamping
tests/               unit test
```

## Prototype

Halaman **Prediksi** (input satu sampel dengan contoh dari data latih, atau unggah CSV/Excel), **Evaluasi Model**, dan **Dataset**.

Input aplikasi adalah tujuh fitur morfologi hasil ekstraksi citra, bukan foto beras. Fitur ukuran (Area, Perimeter, Major/Minor Axis Length, Convex Area) berbasis piksel; Eccentricity dan Extent adalah rasio tanpa satuan. Model hanya mengenali dua varietas dalam dataset.

## Reproduktibilitas

`requirements.txt` hanya menetapkan versi minimum. Untuk mengunci lingkungan yang benar-benar dipakai saat training:

```bash
pip freeze > requirements-lock.txt
```

Sertakan `requirements-lock.txt` di repository. Versi Python, scikit-learn, NumPy, pandas, SciPy, dan joblib yang dipakai saat training juga dicatat otomatis pada `models/model_metadata.json` (kunci `environment`). Metadata juga menyimpan SHA-256 file sumber dataset. Seed acak ditetapkan di `src/config.py` (`RANDOM_STATE = 42`).

## Sebelum mengumpulkan / membagikan proyek

Folder `models/`, `reports/`, dan `data/processed/` hanya terisi setelah `python -m src.train` dijalankan. Urutan yang disarankan sebelum membuat ZIP atau push final:

```bash
python -m src.eda
python -m src.train
python -m src.inference     # harus menampilkan "Semua artefak hasil training tersedia."
python -m pytest
```

Dataset asli (`data/raw/Rice_Cammeo_Osmancik.arff`) juga sebaiknya ikut disertakan agar hasil dapat direproduksi tanpa koneksi ke UCI.

## Catatan

- File `.joblib` bergantung pada versi scikit-learn. Jalankan ulang `python -m src.train` jika versinya berbeda.
- Hasil evaluasi berlaku untuk sampel dari sumber dataset yang sama dan belum menjamin performa pada kamera, pemasok, atau panen yang berbeda.
