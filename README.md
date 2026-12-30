# Smart Traffic System

Aplikasi web sederhana untuk deteksi objek menggunakan model YOLOv8 hasil training.

## Kelas yang dikenali
- `helm`
- `motor`
- `pengendara motorcycle rider`

Catatan: model ini tidak memiliki kelas khusus `tidak memakai helm`, sehingga aplikasi tidak menyimpulkan status tanpa helm.

## Persiapan
1. Salin file model hasil training bernama `best.pt` ke folder utama proyek (sejajar dengan `app.py`).
2. Buat virtual environment (disarankan).
3. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
4. Jalankan:
   ```bash
   python app.py
   ```
5. Buka `http://127.0.0.1:5000` di browser.

## Fitur
- Upload gambar: JPG, JPEG, PNG, WEBP.
- Upload video: MP4, AVI, MOV, MKV.
- Menampilkan bounding box dan label deteksi.
- Menampilkan jumlah deteksi tiap kelas.
- Mengunduh hasil deteksi.

## Catatan video
Jumlah deteksi video adalah akumulasi deteksi pada semua frame, bukan jumlah objek unik. Proses video panjang dapat memerlukan waktu dan ruang penyimpanan besar.

File upload dan hasil proses tersimpan di folder `uploads/` dan `outputs/`.
# smart-traffic-system
