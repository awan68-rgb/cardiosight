# CardioSight: skrining risiko gagal jantung

CardioSight adalah aplikasi web sederhana untuk memperkirakan tingkat risiko dari beberapa data klinis pasien gagal jantung. Aplikasi dibuat dengan Streamlit dan menggunakan model machine learning yang dilatih pada dataset *Heart Failure Clinical Records*.

> **Penting:** CardioSight adalah alat bantu skrining untuk pembelajaran dan eksplorasi, bukan alat diagnosis atau pengganti dokter. Skor yang ditampilkan bukan probabilitas klinis yang sudah dikalibrasi. Jangan memakai hasilnya sendirian untuk mengambil keputusan pengobatan.

## Ringkasan untuk pembaca awam

- Dataset berisi 299 catatan pasien. Target yang diprediksi adalah apakah pasien meninggal selama masa pemantauan pada dataset, bukan kapan atau apa penyebab kematiannya.
- Sebanyak 194 konfigurasi eksperimen dicatat di [notebook](./hearth_failure.ipynb), mulai dari model dasar sampai pemilihan model dan ambang keputusan.
- Untuk skenario yang lebih mendekati pemeriksaan saat pasien masuk, aplikasi memakai **Random Forest tanpa fitur `time`**.
- Pada data uji, model tersebut memiliki ROC-AUC 0,758. Dengan ambang 0,30, model menangkap sekitar 11 dari 14 pasien yang meninggal selama pemantauan, tetapi sekitar 12 dari 23 hasil berlabel "risiko tinggi" adalah alarm palsu.
- Ukuran data uji hanya 45 pasien. Hasil ini masih tidak pasti dan belum membuktikan bahwa model akan bekerja sama baiknya pada pasien atau rumah sakit lain.

## Apa yang dilakukan aplikasi?

Di [app.py](./app.py), pengguna dapat mengisi usia, daya pompa jantung, hasil beberapa tes darah, dan riwayat kesehatan. Aplikasi kemudian menampilkan skor model, kategori risiko rendah/tinggi, faktor yang memengaruhi hasil, dan saran tindak lanjut umum. Hasil juga dapat diunduh sebagai PDF.

Aplikasi memiliki halaman Beranda, Skrining, dan Panduan. Tidak diperlukan akun atau database aplikasi. Riwayat yang disimpan berada di penyimpanan lokal browser. **Jika aplikasi dijalankan di server atau di-host secara online, data formulir tetap dikirim ke server tersebut untuk dihitung oleh model.** Jangan masukkan data pasien nyata ke layanan yang belum disetujui untuk penggunaan tersebut.

## Data yang digunakan

Dataset *Heart Failure Clinical Records* memiliki 299 baris dan 13 kolom: 12 atribut klinis dan satu kolom target.

| Kolom | Arti sederhana |
|---|---|
| `age` | Usia pasien |
| `anaemia` | Catatan anemia |
| `creatinine_phosphokinase` | Kadar enzim CPK |
| `diabetes` | Catatan diabetes |
| `ejection_fraction` | Persentase darah yang dipompa jantung pada tiap denyut (EF) |
| `high_blood_pressure` | Catatan tekanan darah tinggi |
| `platelets` | Jumlah trombosit |
| `serum_creatinine` | Kreatinin dalam darah |
| `serum_sodium` | Natrium dalam darah |
| `sex` | Jenis kelamin dalam bentuk kode |
| `smoking` | Catatan merokok |
| `time` | Lama pasien dipantau dalam dataset |
| `DEATH_EVENT` | Target: 1 jika meninggal selama pemantauan, 0 jika tidak tercatat meninggal selama pemantauan |

Di data ini terdapat 203 catatan `DEATH_EVENT = 0` dan 96 catatan `DEATH_EVENT = 1`, tanpa baris duplikat persis. Data berasal dari satu pusat dan berukuran kecil; sebagian nilai pada sumbernya dilaporkan telah diimputasi. Kategori "tidak meninggal" juga dapat mencakup pasien yang masa pemantauannya berakhir sebelum diketahui hasil selanjutnya.

Sumber yang dicatat di notebook: dataset *Heart Failure Clinical Records* dan studi Chicco & Jurman (2020), "Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone" ([artikel](https://doi.org/10.1186/s12911-020-1023-5)).

## Cara membaca hasil eksperimen

### Dua skenario fitur

| Skenario | Fitur | Kapan masuk akal digunakan? |
|---|---|---|
| A | 12 fitur, termasuk `time` | Analisis retrospektif. Lama pemantauan baru diketahui setelah pasien diikuti, sehingga fitur ini tidak tersedia saat pasien baru masuk. |
| B | 11 fitur, tanpa `time` | Lebih sesuai untuk perkiraan awal saat pasien masuk. Aplikasi menggunakan skenario ini. |

Perbedaan ini penting: skor skenario A tampak lebih baik sebagian karena memakai informasi masa pemantauan. Hasilnya bukan pembanding yang adil untuk skrining pada saat awal.

### Pembagian data

Notebook membagi data secara berstrata agar perbandingan kelas tetap serupa:

- Train: 70% atau sekitar 209 pasien
- Validation: 15% atau sekitar 45 pasien
- Test: 15% atau sekitar 45 pasien

Pemisahan menggunakan seed 42. Model dan ambang dipilih dari Train/CV dan Validation; Test digunakan untuk evaluasi akhir. Karena subset Test hanya 45 pasien dan berisi sekitar 14 kejadian kelas 1, satu pasien saja dapat mengubah nilai *recall* dengan cukup besar.

### Arti metrik

- **Accuracy**: bagian semua prediksi yang benar.
- **Precision**: dari pasien yang ditandai berisiko tinggi, berapa bagian yang benar-benar mengalami kejadian pada data.
- **Recall**: dari pasien yang mengalami kejadian, berapa bagian yang berhasil ditandai.
- **Macro-F1**: ringkasan keseimbangan precision dan recall untuk kedua kelas.
- **ROC-AUC**: kemampuan model mengurutkan pasien yang mengalami kejadian di atas pasien yang tidak; nilai 0,5 kira-kira setara tebak acak, nilai lebih tinggi lebih baik. Metrik ini tidak bergantung pada ambang keputusan tertentu.
- **Ambang (*threshold*)**: batas skor untuk memberi label "risiko tinggi". Menurunkan ambang biasanya menangkap lebih banyak kasus, tetapi juga menghasilkan lebih banyak alarm palsu.

Angka persentase di aplikasi adalah skor model. **Ambang 0,30 berarti skor model melewati batas 0,30, bukan berarti pasien tersebut memiliki peluang kematian klinis yang sudah terbukti sebesar 30%.**

## Semua eksperimen yang tercatat

Notebook mencatat **194 konfigurasi**, masing-masing 97 untuk skenario A dan 97 untuk skenario B. Jumlah per tahap berikut adalah hitungan konfigurasi yang tercatat; tahap E8 memilih model dan ambang dari hasil-hasil tersebut.

| Tahap | Jumlah | Yang dibandingkan | Hasil atau pelajaran utama |
|---|---:|---|---|
| E0 - Baseline | 4 | Model Dummy dan Logistic Regression standar pada kedua skenario | Model Dummy memiliki ROC-AUC 0,50. Baseline Logistic Regression mencapai CV ROC-AUC 0,869 (A) dan 0,762 (B). |
| E1 - Preprocessing | 40 | Tanpa skala, StandardScaler, log1p + StandardScaler, PowerTransformer, dan QuantileTransformer | Penskalaan terutama penting untuk model yang sensitif terhadap skala, seperti Logistic Regression, SVM, KNN, dan MLP. |
| E2 - Algoritma | 22 | 11 algoritma: Logistic Regression, KNN, SVM, Naive Bayes, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, dan MLP | Pada tabel perbandingan tahap ini, Random Forest memberi CV ROC-AUC tertinggi di A (0,905); Naive Bayes tertinggi di B (0,767). |
| E3 - Imbalance | 48 | Tanpa penanganan, class weight, Random Oversampling, Random Undersampling, SMOTE, dan Borderline-SMOTE | Penanganan imbalance lebih mengubah trade-off kasus terdeteksi vs alarm palsu daripada meningkatkan kemampuan membedakan kelas. SMOTE tidak unggul. Resampling hanya dilakukan di bagian Train pada tiap fold, tidak pada Validation/Test. |
| E4 - Feature engineering | 24 | Fitur mentah, flag klinis, rasio/interaksi, dan gabungannya pada tiga algoritma | Manfaat tambahan fitur kecil atau tidak pasti pada data ini. |
| E5 - Seleksi fitur | 24 | Semua fitur, SelectKBest dengan 6/8 fitur, dan seleksi L1 | Seleksi fitur menjadi salah satu sumber perbaikan di skenario B. Salah satu konfigurasi Random Forest dengan 6 fitur memperoleh CV ROC-AUC 0,801. |
| E6 - Tuning | 28 | Grid search untuk Logistic Regression dan randomized search untuk kandidat lain | Kandidat CV teratas: LightGBM tuned dengan 0,918 di A dan 0,805 di B. Selisih kecil harus dibaca hati-hati karena ukuran data terbatas dan pencarian banyak konfigurasi. |
| E7 - Ensemble | 4 | Soft voting dan stacking dari tiga kandidat teratas | CV ROC-AUC: 0,916 untuk ensemble terbaik di A; 0,804 (voting) dan 0,803 (stacking) di B. Ensemble tidak memberi peningkatan yang meyakinkan atas model tunggal terbaik. |
| E8 - Model/ambang akhir | Pemilihan, bukan bagian dari hitungan 194 | Memilih model dengan melihat CV dan Validation, lalu memilih ambang menggunakan prediksi out-of-fold pada Train dengan kriteria F2 | Model yang lebih sederhana dipilih jika skor CV berada dalam selisih kecil. Ambang yang dipilih: 0,15 untuk A dan 0,30 untuk B. Test tidak digunakan untuk memilih ambang. |

Validasi silang (*cross-validation*, CV) membagi data Train ke beberapa putaran agar model diuji berulang kali pada bagian yang tidak dipakai untuk melatihnya. Skor CV membantu membandingkan model, tetapi bukan jaminan kinerja di rumah sakit atau kelompok pasien lain.

## Hasil model akhir

### Perbandingan kandidat dan baseline

| Skenario | Baseline Logistic Regression, CV ROC-AUC | Model akhir, CV ROC-AUC | Kandidat CV tertinggi |
|---|---:|---:|---|
| A - dengan `time` | 0,869 | Gradient Boosting: 0,917 | LightGBM tuned: 0,918 |
| B - tanpa `time` | 0,762 | Random Forest: 0,802 | LightGBM tuned: 0,805 |

Model akhir tidak selalu merupakan baris dengan angka CV tertinggi. Selisihnya kecil (0,001 di A dan 0,003 di B), sehingga notebook memilih model yang lebih sederhana berdasarkan aturan pemilihan yang ditetapkan sebelumnya. Perbedaan sekecil itu juga dapat berada dalam variasi CV.

### Evaluasi akhir pada Test

| Skenario dan ambang | ROC-AUC | Accuracy | Precision | Recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| A - ambang 0,50 | 0,848 | 0,844 | 0,769 | 0,714 | 0,815 |
| A - ambang 0,15 | 0,848 | 0,689 | - | 0,857 | 0,681 |
| B - ambang 0,50 | 0,758 | 0,711 | 0,533 | 0,571 | 0,669 |
| **B - ambang 0,30 (yang dipakai aplikasi)** | **0,758** | **0,667** | **0,478** | **0,786** | **0,656** |

Tanda `-` berarti nilai itu tidak dicantumkan dalam ringkasan metrik yang disimpan. ROC-AUC tetap sama ketika ambang berubah karena ROC-AUC menilai urutan skor, bukan label tinggi/rendah pada satu ambang.

### Contoh arti hasil aplikasi

Untuk skenario B pada Test, terdapat sekitar 14 pasien dengan `DEATH_EVENT = 1` dari 45 pasien. Pada ambang 0,30:

- Sekitar 11 dari 14 kejadian berhasil ditandai (recall 0,786).
- Model memberi label risiko tinggi kepada sekitar 23 pasien.
- Dari 23 label tersebut, sekitar 11 cocok dengan kejadian di dataset dan 12 merupakan alarm palsu menurut label pada dataset ini.
- Ambang 0,50 lebih jarang memberi peringatan, tetapi hanya menangkap sekitar 8 dari 14 kejadian.

Inilah alasan ambang 0,30 dipilih untuk skrining: lebih banyak kasus tertangkap, dengan konsekuensi lebih banyak pemeriksaan lanjutan yang mungkin tidak menemukan kejadian tersebut. Angka ini hanya ilustrasi dari sampel kecil; bukan ukuran kinerja klinis yang sudah dikonfirmasi.

Untuk skenario B, estimasi ROC-AUC Test memiliki interval bootstrap 95% sekitar 0,61-0,89. Rentang yang lebar menunjukkan ketidakpastian yang cukup besar.

### Faktor yang paling berpengaruh

Analisis di notebook berulang kali menempatkan EF (`ejection_fraction`) yang lebih rendah, kreatinin serum (`serum_creatinine`) yang lebih tinggi, dan usia (`age`) yang lebih tinggi sebagai faktor yang paling berpengaruh terhadap skor model. Untuk skenario A, `time` juga kuat memengaruhi skor, tetapi tidak layak dipakai untuk perkiraan saat pasien baru masuk.

Faktor yang berpengaruh pada model bukan bukti sebab-akibat dan tidak menggantikan penilaian tenaga medis.

## Menjalankan aplikasi

Pastikan Python tersedia. Dari folder proyek, jalankan:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Setelah Streamlit berjalan, buka alamat lokal yang ditampilkan di terminal. Dependensi aplikasi utama tercantum di [requirements.txt](./requirements.txt).

Untuk membuka notebook eksperimen, gunakan Jupyter dan buka [hearth_failure.ipynb](./hearth_failure.ipynb). Notebook memiliki kebutuhan tambahan untuk eksperimen, termasuk pustaka visualisasi, imbalanced-learn, XGBoost, LightGBM, SHAP, dan statsmodels; sel setup notebook memuat instalasi eksperimen tersebut. Menjalankan notebook dari awal dapat memerlukan waktu dan koneksi internet.

## Isi repository

| File | Kegunaan |
|---|---|
| [app.py](./app.py) | Aplikasi skrining berbasis Streamlit |
| [hearth_failure.ipynb](./hearth_failure.ipynb) | Analisis data, 194 konfigurasi eksperimen, evaluasi, dan kesimpulan |
| [heart_failure_clinical_records_dataset.csv](./heart_failure_clinical_records_dataset.csv) | Dataset yang dianalisis |
| [heart_failure_models.joblib](./heart_failure_models.joblib) | Model A/B yang telah dilatih |
| [model_metadata.json](./model_metadata.json) | Fitur, ambang, metrik, dan informasi lingkungan model |
| [hf_features.py](./hf_features.py) | Fungsi feature engineering yang dibutuhkan model tersimpan |
| [use_model.py](./use_model.py) | Contoh pemanggilan model dari Python |
| [requirements.txt](./requirements.txt) | Dependensi utama aplikasi |

Notebook menulis rekap rinci ke `outputs/experiment_log.csv` ketika sel rekap dijalankan. File CSV tersebut tidak termasuk di repository saat ini; ringkasan eksperimen dan hasil evaluasi tersedia pada output notebook yang tersimpan.

## Batasan dan penggunaan yang bertanggung jawab

1. Data hanya berisi 299 pasien dari satu pusat; hasil tidak otomatis berlaku untuk populasi lain.
2. Test hanya 45 pasien. Interval ketidakpastian lebar dan perubahan satu pasien dapat menggeser metrik secara nyata.
3. Target adalah kematian selama periode pengamatan. Ini bukan model waktu-kejadian (*survival model*), dan label "bertahan" dapat mencakup pasien yang pemantauannya berakhir lebih dahulu.
4. `time` membuat skenario A tidak cocok untuk prediksi saat pasien pertama kali datang. Aplikasi karena itu memakai skenario B.
5. Skor belum dikalibrasi sebagai peluang individual dan belum divalidasi secara eksternal atau prospektif.
6. Model ini tidak boleh digunakan sebagai satu-satunya dasar diagnosis, keputusan terapi, atau penentuan prioritas pasien.

Pengembangan berikutnya sebaiknya menggunakan data yang lebih besar dan berasal dari beberapa pusat, melakukan validasi eksternal, serta menilai kalibrasi dan pendekatan *survival analysis* sebelum mempertimbangkan penggunaan klinis.
