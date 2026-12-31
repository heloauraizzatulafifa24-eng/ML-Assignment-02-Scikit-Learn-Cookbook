# scikit-learn Cookbook

**Nama** Aura Izzatul Afifa  
**NIM** 1103220155  
**Mata kuliah** Machine Learning, Assignment 2

## Deskripsi tugas

Paket ini mereproduksi 13 bab teknis buku *scikit-learn Cookbook* edisi ketiga. Semua notebook ada di folder [notebooks/](notebooks/). Klik judul bab untuk melihat kode, tabel, grafik, interpretasi dan rangkuman yang sudah tersimpan. Setiap notebook bisa dibaca dan dijalankan sendiri.

**Status pembelajaran.** AI membantu memetakan sumber, menulis teori dan kode, membuat contoh penyelesaian latihan, menjalankan eksperimen serta memeriksa hasil. Materi ini disiapkan untuk ditinjau mahasiswa. Instruksi kelas mengizinkan LLM untuk penjelasan teori. Penggunaan bantuan pada implementasi untuk pengumpulan resmi masih perlu dikonfirmasi kepada dosen. Pemahaman mandiri mahasiswa belum dinilai.

## Struktur folder

- `notebooks/`: 13 notebook bab dengan nama sesuai nomor dan topik.
- `data/`: katalog data, skrip persiapan dan cache unduhan lokal.

## Ringkasan materi

| Bab | Notebook | Fokus praktik |
|---|---|---|
| 01 | [Common Conventions and API Elements of scikit-learn](notebooks/01_api_elements.ipynb) | Telusuri parameter, atribut hasil fit, model khusus, pipeline dan hyperparameter tuning dengan array kecil. |
| 02 | [Pre-Model Workflow and Data Preprocessing](notebooks/02_preprocessing.ipynb) | Bandingkan imputasi, skala, encoding dan feature selection. Uji pipeline untuk harga rumah California. |
| 03 | [Dimensionality Reduction Techniques](notebooks/03_dimensionality_reduction.ipynb) | Periksa variansi PCA, pemisahan kelas oleh LDA dan tetangga lokal dalam peta t-SNE. |
| 04 | [Building Models with Distance Metrics and Nearest Neighbors](notebooks/04_nearest_neighbors.ipynb) | Bandingkan metrik jarak dan batas keputusan KNN. Telusuri pasangan spesies yang tertukar. |
| 05 | [Linear Models and Regularization](notebooks/05_linear_models.ipynb) | Amati koefisien OLS, Ridge, Lasso dan ElasticNet pada fitur berkorelasi. Bandingkan spline dan polinomial. |
| 06 | [Advanced Logistic Regression and Extensions](notebooks/06_logistic_regression.ipynb) | Ubah ambang probabilitas, lalu bedakan klasifikasi biner, multikelas dan multilabel. |
| 07 | [Support Vector Machines and Kernel Methods](notebooks/07_svm_kernels.ipynb) | Pelajari margin, support vector, SVC, SVR dan dampak skala pada hyperparameter tuning kernel. |
| 08 | [Tree-Based Algorithms and Ensemble Methods](notebooks/08_trees_ensembles.ipynb) | Baca aturan Decision Tree dan perubahan loss boosting. Bandingkan bagging, Random Forest dan stacking. |
| 09 | [Text Processing and Multiclass Classification](notebooks/09_text_classification.ipynb) | Uji tokenisasi, TF-IDF, n-gram, fitur linguistik serta strategi multikelas pada tiga korpus. |
| 10 | [Clustering Techniques](notebooks/10_clustering.ipynb) | Bandingkan K-Means, Ward, DBSCAN, metode spektral dan GMM pada bentuk gugus berbeda. |
| 11 | [Novelty and Outlier Detection](notebooks/11_outlier_detection.ipynb) | Ukur alarm palsu dan deteksi yang terlewat. Coba LOF, Isolation Forest dan One-Class SVM. |
| 12 | [Cross-Validation and Model Evaluation Techniques](notebooks/12_model_evaluation.ipynb) | Pisahkan model selection dari evaluasi. Bandingkan strategi cross-validation serta baca dua jenis kurva. |
| 13 | [Deploying scikit-learn Models in Production](notebooks/13_model_deployment.ipynb) | Uji pemuatan ulang, konversi ONNX, prediksi paralel, monitoring, update dan rollback lokal. |

## Menjalankan proyek

Ekstrak seluruh folder proyek. Jalankan perintah dari folder yang memuat berkas ini. Gunakan Python 3.11 dan koneksi internet untuk instalasi serta persiapan pertama. Lingkungan uji menggunakan Python 3.11.18, Linux x86-64 dan scikit-learn 1.7.2. Lihat [versi paket](requirements.txt) dan [katalog data](data/README.md).

### Linux atau macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python data/prepare.py
python -m jupyter lab
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe data\prepare.py
.\.venv\Scripts\python.exe -m jupyter lab
```

Di JupyterLab atau VS Code, pilih kernel Python dari lingkungan proyek. Buka salah satu notebook di `notebooks/` dan pilih **Restart Kernel and Run All Cells**. Posisi kerja boleh di `notebooks/` atau root proyek. Data kecil dibuat di notebook. Korpus NLTK, model bahasa, California Housing dan data tambahan untuk Bab 11 tersimpan di `data/cache/` setelah persiapan. Bab 13 membuat model dan metadata di `artifacts/`. Hanya muat model dan cache dari lingkungan tepercaya.

## Membaca hasil

- **Praktik** mengikuti contoh inti. **Pendalaman** memeriksa langkah khusus seperti spline dan SVR. **Latihan terbimbing** dan **Latihan akhir** memuat contoh jawaban. Coba tebak dulu apa yang akan berubah ketika satu parameter diganti.
- **Adaptasi** menjelaskan perubahan terhadap sumber. Misalnya, Bab 3 menjalankan Iris dari buku dan Digits dari solusi penerbit. Bab 6 memakai pembungkus OvR dan solver multinomial tanpa argumen lama. Bab 13 memisahkan model empat fitur dari model 20 fitur.
- **Pengayaan** mencakup Nearest Neighbors di Bab 4 dan tiga penerapan data publik di Bab 11. Skor pada simulasi, training data atau evaluasi deskriptif perlu dibaca sesuai tujuan. Untuk performa prediksi, periksa hasil di luar sampel.
- Angka dalam interpretasi sel dihitung dari keluaran saat itu. Rangkuman merujuk pada eksekusi yang disertakan. Seed, versi pustaka, urutan kelas, perangkat dan penjadwalan proses bisa memengaruhi hasil, terutama waktu eksekusi dan urutan label cluster. Ukuran waktu di Bab 13 berlaku untuk mesin uji lokal.
- Jika data gagal dimuat, jalankan kembali [persiapan data](data/prepare.py) dan periksa nama sumber pada pesan galat. Tidak diperlukan kredensial atau layanan deployment.

## Referensi dan atribusi

1. John Sukup. *scikit-learn Cookbook*, edisi ketiga. Packt, 2025. ISBN 978-1-83664-445-3. Nomor halaman dalam notebook mengikuti cetakan buku, hlm. 1-346.
2. [Kode dan solusi Packt](https://github.com/PacktPublishing/scikit-learn-Cookbook-Third-Edition) pada commit `c624b1279cf23a83273e806cede15cad0c9e5500`. Bagian kode yang diadaptasi mengikuti [lisensi MIT © 2023 Packt](LICENSE-Packt.txt). Hak atas teks buku dan tiap dataset tetap mengikuti pemilik masing-masing.
3. [Contoh struktur dosen](https://github.com/farrelrassya/scikit-learn-cookbook) dan [materi kuliah](https://github.com/farrelrassya/teachingMLDL) sebagai pendamping. Format identitas dan penyajian mengikuti [Assignment 1](https://github.com/heloauraizzatulafifa24-eng/ML-DL-Assignment-01-Practical-Statistics).
4. Sumber data, ketentuan penggunaan dan cara memperoleh data tercantum dalam [dokumentasi data](data/README.md).
