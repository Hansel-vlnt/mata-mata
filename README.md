# Iris Biometric Recognition System

Proyek ini adalah sistem Pengenalan Biometrik Iris Mata (Iris Recognition) berbasis Deep Learning dengan arsitektur mutakhir Metric Learning (ArcFace & Cosine Similarity).

Proyek ini dirancang agar tahan terhadap serangan foto orang asing (Unknown Rejection), karena model dilatih untuk mengukur "jarak kemiripan" antar mata, bukan sekadar tebakan klasifikasi biasa.

---

## Fitur Utama

1. Ekstraksi Mata Otomatis: Menggunakan MediaPipe Face Mesh untuk melacak wajah dan memotong (crop) area mata kanan secara langsung dari kamera.
2. Validasi Pupil: Menggunakan algoritma Hough Circles untuk memastikan bahwa yang terdeteksi benar-benar mata (memiliki pupil), bukan sekadar kulit.
3. Metric Learning (ArcFace): Model dilatih menggunakan Additive Angular Margin Loss untuk menghasilkan vektor 512-dimensi (Embedding).
4. Cosine Similarity Thresholding: Wajah yang tidak terdaftar di database tidak akan salah ditebak, melainkan akan ditolak sebagai "Unknown" (Orang Asing) jika skor kemiripannya di bawah 60%.

---

## Panduan Untuk Penguji / Dosen

Catatan Penting Terkait Privasi Data:
Dataset gambar mata (foto iris mentah) milik mahasiswa tidak disertakan di dalam proyek ini demi menjaga privasi data biometrik pribadi. Namun, sistem ini sudah dilengkapi dengan Model terlatih (.pth) dan Kunci Jawaban (anchors.pt) milik mahasiswa. Penguji tetap dapat mengetes sistem ini 100% menggunakan kamera secara langsung!

### 1. Cara Mengetes Aplikasi 


Langkah-langkah Uji Coba:

1. Pastikan Anda berada di direktori proyek ini.
2. Aktifkan Virtual Environment.
3. Jalankan perintah berikut untuk membuka aplikasi kamera:
   ```bash
   python integrasi/app.py
   ```
4. Arahkan mata kanan Anda ke kamera. Aplikasi akan mendeteksi area mata dan menampilkannya sebagai Unknown.

---

### 2. Cara Mendaftarkan Diri Anda ke Dalam Sistem 

Langkah 1: Siapkan Foto Mata Anda

1. Ambil 3-5 foto mata kanan Anda yang jelas, lalu crop persegi fokus ke area mata.
2. Buat folder baru dengan nama Anda di dalam folder `data/processed/`. (Contoh: `data/processed/Dosen Penguji/`).
3. Masukkan foto-foto mata Anda ke dalam folder tersebut.

Langkah 2: Daftarkan Wajah Anda (Update Anchor)
Jalankan script berikut untuk membuat "kunci jawaban" (vektor acuan) wajah Anda:

```bash
python src/create_embeddings.py
```

Script ini akan menghasilkan file `anchors.pt` yang baru di dalam folder integrasi.

Langkah 3: Tes Aplikasi Kembali

```bash
python integrasi/app.py
```

Arahkan mata Anda ke kamera, sistem sekarang akan mengenali Anda dengan persentase kemiripan (Cosine Similarity) yang tinggi!

---

### 3. Cara Melatih Ulang Model 

Jika Anda memiliki dataset mentah (raw images) yang lengkap dan ingin melatih ulang seluruh model ArcFace dari nol, ikuti langkah-langkah berikut:

Langkah 1: Pra-pemrosesan Data (Preprocessing)
Pastikan dataset gambar mata asli berada di dalam folder `data/raw/NamaOrang/`. Lalu jalankan perintah ini untuk memotong (crop) iris secara otomatis dan menyimpannya ke `data/processed/`:

```bash
python src/pre_process.py
```

Langkah 2: Mulai Proses Training
Jalankan script training. Model menggunakan EfficientNet-B0 dengan metode 5-Fold Stratified Cross-Validation.

```bash
python src/train.py
```

Catatan: Hasil evaluasi seperti grafik loss, akurasi, dan confusion matrix akan tersimpan otomatis di dalam folder `result_2/`. Model bobot terbaik (.pth) akan tersimpan di dalam folder `models/`.

Langkah 3: Salin Model Terbaru ke Folder Integrasi
Setelah training selesai, Anda wajib menyalin file model terbaik (contoh: `efficientnet_fold4_best.pth`) dari folder `models/` ke dalam folder `integrasi/models/` dan memastikan `app.py` memuat file tersebut. Jangan lupa untuk menjalankan ulang `python src/create_embeddings.py` setelahnya!

---

## Struktur Direktori

```text
mata mata/
├── data/
│   ├── raw/             # Folder asal gambar mata (Tidak diunggah)
│   └── processed/       # Folder hasil crop iris mata (Gunakan folder ini untuk mendaftar)
│
├── models/              # Tempat penyimpanan model (.pth) hasil K-Fold Training
├── result_2/            # Tempat keluaran grafik akurasi, loss, dan confusion matrix
│
├── integrasi/           # Folder Aplikasi Utama (GUI)
│   ├── models/          # Berisi model utama, anchors.pt (database vektor), & mediapipe task
│   └── app.py           # Script Utama Aplikasi Desktop (Kamera)
│
└── src/
    ├── pre_process.py   # Script pemotong & pendeteksi gambar mentah
    ├── train.py         # Script Training Model dengan ArcFace
    └── create_embeddings.py # Script Pendaftaran Wajah (Ekstraksi Vektor Acuan)
```

## Kebutuhan Instalasi Tambahan

```bash
pip install torch torchvision torchaudio
pip install opencv-python mediapipe pillow numpy
pip install scikit-learn matplotlib seaborn
```
