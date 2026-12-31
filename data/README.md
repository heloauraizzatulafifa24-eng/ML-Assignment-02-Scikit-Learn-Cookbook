# Data dan sumber bahasa

Jalankan `python data/prepare.py` dari [folder utama](../README.md) setelah instalasi. Lokasi penyimpanan mengikuti lokasi skrip. Data unduhan hanya berada di `data/cache/`. File instalasi bahasa dan dataset eksternal tidak didistribusikan dalam ZIP.

## Katalog

Ukuran numerik di bawah ini adalah baris × fitur. Satu target per baris dicatat terpisah. Untuk korpus, satu dokumen punya satu atau beberapa label.

| Data | Ukuran dan target | Bab | Sumber dan pemakaian |
|---|---|---|---|
| Iris | 150 × 4, 3 spesies | 3, 4, 6, 7, 8, 10, 13 | `load_iris`, klasifikasi, proyeksi, clustering dan model serialization. Bab 7 juga menguji regresi lebar petal. |
| Wine | 178 × 13, 3 kultivar | 3, 8, 10 | `load_wine`, PCA, LDA, Decision Tree dan GMM. |
| Digits | 1.797 × 64, 10 angka | 3, 8 | `load_digits`, piksel untuk proyeksi dan ensemble. |
| Breast Cancer Wisconsin Diagnostic | 569 × 30, ganas 0 dan jinak 1 | 4, 6, 7, 8 | `load_breast_cancer`, klasifikasi, ambang dan tuning. |
| Diabetes | 442 × 10, progres penyakit | 12 | `load_diabetes`, versi standar dan data mentah untuk validasi Ridge. |
| California Housing | 20.640 × 8, median harga dalam USD 100.000 | 2 | `fetch_california_housing`, [dokumentasi California](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html), berkas Figshare 5976036 melalui scikit-learn. |
| Movie Reviews | 2.000 ulasan, 2 sentimen | 9 | Pang dan Lee, `movie_reviews`, klasifikasi ulasan film. |
| Reuters-21578 | 10.788 dokumen, 90 topik dalam koleksi NLTK | 9 | `reuters`, TF-IDF. Untuk tugas tunggal, ambil kategori pertama dari daftar setiap berita. |
| Brown | 500 dokumen, 15 genre | 9 | Francis dan Kučera, `brown`, n-gram, tag, entitas dan klasifikasi genre. |
| [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) | 1.599 × 11, skor quality | 11 | UCI 186, Cortez dkk. (2009), CC BY 4.0. File merah, skor ≤ 4 sebagai pembanding deteksi. |
| [KDD Cup 1999](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_kddcup99.html) | 494.021 × 41, 23 label pada berkas 10% | 11 | Salinan scikit-learn di Figshare 5976042. Baca 5 fitur numerik dan label. Sampel 3.800 normal dan 200 lainnya, evaluasi historis secara offline. |
| [Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) | 8.143 training dan 9.752 testing, 5 sensor, waktu dan label hunian | 11 | UCI 357, Candanedo dan Feldheim, CC BY 4.0. Gunakan `datatraining.txt` dan `datatest2.txt`. Fit pada ruang kosong, lalu periksa periode baru. |

Kelima dataset bawaan dan California Housing mengikuti [katalog scikit-learn](https://scikit-learn.org/stable/datasets.html). Lihat juga atribut `DESCR` dari objek data. Ketiga korpus berasal dari [NLTK Data](https://www.nltk.org/data.html). Baca README dan lisensi masing-masing korpus sebelum menggunakan ulang karena hak teks bisa berbeda antar koleksi. Untuk data UCI, pemilihan kolom, pembentukan indikator dan pengambilan sampel dijelaskan pada Bab 11. Ketentuan [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) berlaku pada data yang ditandai.

## Data sintetis

| Pembentuk | Bab | Fungsi |
|---|---|---|
| NumPy dan pandas | 1, 2, 4, 5, 11, 13 | Pasangan angka, data hilang, kategori pegawai, pola papan, kurva dengan noise, anomali sisipan dan masukan inference. |
| `make_classification` | 4, 6, 7, 12, 13 | Kelas diskret, variasi dimensi, ketimpangan dan simulasi data stream. |
| `make_regression` | 5 | Target kontinu dan fitur yang dibuat berkorelasi. |
| `make_multilabel_classification` | 6 | Lima label yang dapat muncul bersama. |
| `make_blobs` | 10, 11 | Gugus dengan pusat dan sebaran berbeda. |
| `make_moons` | 10, 11 | Dua bentuk melengkung. |
| `make_circles` | 4, 10 | Lingkaran konsentris. |
| Teks pendek | 9 | Latihan normalization, n-gram dan kelas langka. |

Skrip memeriksa enam generator pada 100 observasi per fungsi. Notebook menetapkan parameter masing-masing contoh. Data sintetis dan turunan split tidak dihitung sebagai dataset tetap tambahan.

## Unduhan, validasi dan pemulihan

- Bab 9 memakai daftar `stopwords`, `punkt`, `punkt_tab`, `averaged_perceptron_tagger_eng` serta [en_core_web_sm 3.8.0](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0) untuk tok2vec, POS dan entitas. Tokenisasi NLTK 3.9.2 menggunakan tabel punkt_tab. Berkas model spaCy dimuat langsung dari cache.
- [prepare.py](prepare.py) mencantumkan URL dan SHA-256 untuk 11 arsip. File yang masih cocok digunakan kembali. Anggota arsip bahasa yang hilang atau rusak dipulihkan dari salinan terverifikasi. Pengunduh scikit-learn menangani California secara terpisah.
- Pemeriksaan meliputi ukuran dan nilai numerik, jumlah dokumen, pembacaan isi, akses kategori, tokenisasi, tag serta pengenalan entitas. Untuk tabel eksternal, cek dimensi kolom yang dimuat, nilai kosong dan variasi target. Pesan `cache` berarti arsip lokal digunakan.
- Jika unduhan gagal, periksa akses HTTPS ke sumber yang disebutkan. Saat checksum berubah, periksa rilis asal sebelum mengganti checksum. Jika cache California rusak, pindahkan folder `data/cache/sklearn/` ke lokasi cadangan lalu ulangi persiapan. Gunakan cache yang dibuat sendiri. Arsip, data mentah dan model hasil eksperimen berada di luar kontrol versi.
