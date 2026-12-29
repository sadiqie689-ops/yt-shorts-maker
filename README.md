# ✂️ Shorts Maker: YouTube jadi Short Otomatis

Tempel link YouTube (podcast, interview, vlog), lalu aplikasi ini membuat beberapa **short vertikal 9:16** siap upload ke TikTok, Reels, atau Shorts:

- 🧠 **AI memilih momen terbaik** dari transkrip (Claude atau Gemini). Tanpa API key, pemilihan memakai heuristik bawaan.
- 🎯 **Crop otomatis ikut wajah** pembicara, dengan gerakan kamera yang halus.
- 💬 **Subtitle karaoke** per kata (kata yang sedang diucapkan disorot kuning), lewat Whisper.
- 🏷️ **Judul hook** tampil di atas video selama 3 detik pertama.
- ✍️ Bisa juga **potong manual** dengan timestamp.

Semuanya gratis di GitHub: **GitHub Pages** menjadi tampilan web, **GitHub Actions** menjadi "server" yang memproses video, dan **GitHub Releases** menjadi tempat menyimpan hasilnya.

```
[HP / Browser] ──► GitHub Pages (index.html)
                        │  API: jalankan workflow
                        ▼
               GitHub Actions (Ubuntu)
   yt-dlp → Whisper → AI pilih klip → crop wajah → subtitle → ffmpeg
                        │
                        ▼
               GitHub Release  ──► tampil & bisa diunduh di web
```

---

## 🚀 Setup (±10 menit, sekali saja)

### 1. Buat repo & upload file
1. Buka github.com, klik **New repository**, beri nama misalnya `yt-shorts-maker`, pilih **Public**, lalu Create.
2. Klik **Add file → Upload files** dan upload **seluruh isi** folder ini, termasuk folder `.github`, `scripts`, dan `models`.
   > Folder `.github` kadang tidak ikut kalau di-drag dari HP. Kalau terjadi, buat manual: **Add file → Create new file**, ketik nama `.github/workflows/make-shorts.yml`, lalu tempel isinya.
3. Pastikan branch-nya bernama **`main`**.

### 2. Aktifkan GitHub Pages
**Settings → Pages → Source: Deploy from a branch → `main` / `(root)` → Save.**
Setelah 1–2 menit, web kamu aktif di `https://USERNAME.github.io/yt-shorts-maker/`.

### 3. Buat token untuk web
1. Buka **github.com/settings/personal-access-tokens/new** (Fine-grained token).
2. Repository access: **Only select repositories**, lalu pilih repo ini.
3. Permissions:
   - **Actions** → Read and write
   - **Contents** → Read and write
4. Generate, lalu salin tokennya.
5. Buka web kamu, klik **⚙︎ Pengaturan**, tempel token, dan Simpan. Username dan repo biasanya terisi otomatis.

> Token hanya disimpan di browser kamu (localStorage). Jangan pernah menaruh token di dalam file repo.

### 4. (Disarankan) API key AI untuk pilih momen
**Settings → Secrets and variables → Actions → New repository secret**, isi salah satu:

| Nama secret | Dapat dari | Catatan |
|---|---|---|
| `GEMINI_API_KEY` | aistudio.google.com | Ada kuota gratis |
| `ANTHROPIC_API_KEY` | console.anthropic.com | Pemilihan momen biasanya lebih tajam |

Model bisa diganti lewat tab **Variables**: `GEMINI_MODEL` (default `gemini-3.6-flash`) atau `ANTHROPIC_MODEL` (default `claude-sonnet-5-5`).

### 5. (Kalau download gagal) Cookies YouTube
YouTube kadang memblokir server GitHub dengan pesan *"Sign in to confirm you're not a bot"*. Solusinya:
1. Di PC, pasang ekstensi browser **"Get cookies.txt LOCALLY"**, buka youtube.com (sebaiknya pakai akun cadangan), lalu export cookies.
2. Buat secret `YT_COOKIES` dan tempel **seluruh isi** file cookies.txt.

---

## 📱 Cara pakai
1. Buka web kamu, tempel link YouTube, atur jumlah dan durasi, lalu klik **🎬 Buat Shorts**.
2. Status muncul di bagian **Proses**: 🔵 sedang diproses, 🟢 selesai, 🔴 gagal (klik untuk melihat log).
3. Hasil muncul di bagian **Hasil**, bisa diputar langsung dan diunduh.

**Perkiraan waktu** (model `small`): video 20 menit ±8 menit, podcast 1 jam ±20–30 menit, podcast 2 jam ±45–60 menit. Batas satu proses adalah 5 jam.

### Pilihan crop
- **Ikuti wajah**: cocok untuk podcast atau orang bicara ke kamera.
- **Tengah**: crop statis di tengah frame.
- **Utuh + latar blur**: video asli utuh di tengah dengan latar blur; cocok untuk gameplay, slide, atau layar.

---

## 💸 Biaya & batas
- **Repo public**: GitHub Actions gratis tanpa batas menit.
- **Repo private**: kuota gratis 2.000 menit per bulan, dan GitHub Pages di repo private butuh akun berbayar.
- Hasil disimpan di Releases (maks. 2 GB per file). Tombol **Hapus** di web akan membersihkannya.
- ⚠️ Di repo public, **semua orang bisa melihat Releases**, termasuk video hasil. Kalau ingin privat, pakai repo private.

## ⚖️ Penting soal hak cipta
Gunakan hanya untuk **video milik kamu sendiri** atau video yang **sudah kamu dapat izinnya** (misalnya kamu clipper resmi sebuah podcast). Mengunduh dan mengunggah ulang konten orang lain tanpa izin bisa melanggar hak cipta dan Ketentuan Layanan YouTube.

---

## 🛠️ Jalankan di komputer sendiri (opsional)
```bash
pip install -r requirements.txt   # perlu juga: ffmpeg + deno
python scripts/make_shorts.py --url "https://youtu.be/xxxx" --num-clips 3 --crop face
# hasil ada di folder output/
```
Opsi lain: `--min-sec`, `--max-sec`, `--crop center|blur`, `--subtitles false`, `--language id`,
`--whisper-model base|small|medium`, `--timestamps "01:20-02:05, 10:00-10:45"`.

## 📁 Struktur
```
index.html                         ← web (GitHub Pages)
.github/workflows/make-shorts.yml  ← "server" pemroses (GitHub Actions)
scripts/make_shorts.py             ← pipeline: download → transkrip → pilih → crop → subtitle
models/face_detection_yunet.onnx   ← detektor wajah (YuNet, OpenCV Zoo, lisensi MIT)
requirements.txt
```

## 🧯 Troubleshooting
| Masalah | Solusi |
|---|---|
| `404` saat klik Buat Shorts | Cek username/repo di Pengaturan, izin token, file workflow ada di `.github/workflows/`, dan branch `main` |
| *Sign in to confirm you're not a bot* | Tambahkan secret `YT_COOKIES` (langkah 5) |
| Subtitle kurang akurat | Opsi lanjutan → Akurasi transkrip → *medium*, atau set bahasa ke Indonesia |
| Wajah tidak terikuti (kamera banyak angle) | Pakai mode **Tengah** atau **Utuh + latar blur** |
| Klip kurang menarik | Tambahkan `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` supaya AI yang memilih |
