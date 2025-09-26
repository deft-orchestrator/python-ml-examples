# Getting Started Guide

Selamat datang di repository Python Machine Learning Examples! Panduan ini akan membantu Anda untuk memulai.

## 1. Kloning Repository
Pertama, kloning repository ini ke mesin lokal Anda menggunakan Git.
```bash
git clone https://github.com/deft-orchestrator/python-ml-examples.git
cd python-ml-examples
```

## 2. Setup Lingkungan
Kami sangat merekomendasikan menggunakan lingkungan virtual untuk menghindari konflik dependensi.

### Menggunakan `venv` (bawaan Python):
```bash.venv
# Buat lingkungan virtual
python -m venv venv

# Aktifkan (Windows)
venv\Scripts\activate

# Aktifkan (macOS/Linux)
source venv/bin/activate
```

## 3. Instalasi Dependensi
Semua dependensi yang diperlukan tercantum dalam file `requirements.txt`.
```bash
pip install -r requirements.txt
```

## 4. Menjalankan Skrip Contoh
Setelah instalasi selesai, Anda dapat menjalankan skrip contoh dari direktori utama.

### Menjalankan contoh klasifikasi:
```bash
python classification/wine_classification.py
```

### Menjalankan contoh regresi:
```bash
python regression/housing_regression.py
```

## 5. Menggunakan Makefile (Opsional)
Jika Anda menggunakan macOS atau Linux, Anda dapat menggunakan `Makefile` untuk perintah pintas.
```bash
# Menampilkan semua perintah yang tersedia
make help

# Menjalankan semua contoh klasifikasi
make run-classification

# Menjalankan demo cepat dari semua metode
make demo
```

## 6. Menjelajahi Kode
- Setiap direktori (`classification`, `regression`, dll.) berisi contoh-contoh yang relevan.
- Setiap contoh skrip dirancang untuk dapat dijalankan secara mandiri.
- Bacalah file `README.md` di setiap subdirektori untuk detail lebih lanjut tentang setiap kategori.

Selamat belajar!