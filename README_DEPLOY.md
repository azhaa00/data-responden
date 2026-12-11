# Deployment aplikasi penilaian responden

## Cara kerja formulir

- Responden memakai kode anonim `R01` sampai `R30`.
- Setiap responden dapat menyelesaikan maksimal lima pencarian dengan query bebas.
- Sistem memakai `k=35`, bobot cosine similarity 0,7, jumlah terjual 0,1, rating 0,2, pengurutan final score, dan tanpa mode eksplorasi.
- Untuk setiap query, 10 produk ditampilkan dalam urutan acak tanpa label Top/rank dan tanpa skor algoritma. Urutan final score dan ID produk tetap disimpan secara internal untuk evaluasi.
- Responden menilai semua produk dengan skala relevansi 1-5.
- Setiap pengiriman menambahkan 10 baris ke tab `Responses`, satu baris per produk. Kolom NDCG@10 dan rata-rata relevansi sesi disimpan bersama data tersebut.

## Menyiapkan Google Sheets

1. Buat spreadsheet baru di Google Sheets.
2. Buat Google Cloud service account dan aktifkan Google Sheets API.
3. Unduh key JSON service account.
4. Bagikan spreadsheet kepada alamat `client_email` service account dengan izin Editor.
5. Salin format dari `secrets.toml.example`. Isi `spreadsheet_id` dan nilai service account yang sesuai.

Jangan commit key service account atau file `.streamlit/secrets.toml` ke GitHub.

## Deploy gratis ke Streamlit Community Cloud

1. Buat repository GitHub dari isi folder aplikasi ini. `.gitignore` mengecualikan `.venv` dan secrets lokal.
2. Pastikan `streamlit_app.py`, `preprocess_tokopedia.py`, `requirements.txt`, serta workbook produk berada di repository.
3. Di Streamlit Community Cloud, pilih repository, branch, dan entrypoint `streamlit_app.py`.
4. Pilih Python 3.12 pada Advanced settings.
5. Tambahkan isi konfigurasi Secrets dari `secrets.toml.example` pada pengaturan aplikasi Streamlit Cloud.
6. Deploy, lalu uji dengan kode responden percobaan sebelum membagikan URL publik.

## Hasil di spreadsheet

Tab `Responses` dibuat otomatis saat aplikasi pertama kali berhasil terhubung. Data memuat waktu kirim, session ID, kode responden, nomor sesi, query, rank sistem, urutan tampilan, ID/nama produk, fitur produk, skor internal, rating relevansi, grade 0-4, NDCG@10 sesi, dan rata-rata relevansi sesi.
