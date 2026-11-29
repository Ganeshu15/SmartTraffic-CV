---
title: "SmartTraffic CV — Recap & Planning"
subtitle: "Tugas Deep Learning · status per 29 November 2026"
---

# 1. Ringkasan

**SmartTraffic CV** adalah sistem computer vision untuk memantau lalu lintas dari video CCTV:
deteksi kendaraan (YOLO11), tracking (ByteTrack), penghitungan kendaraan per kelas & arah lewat
garis virtual (tripwire), deteksi kendaraan lawan arus, dan dashboard web.

| Tahap | Isi | Status |
|---|---|---|
| 1 | Setup environment, struktur project, git | ✅ Selesai — commit `a777351` |
| 2 | Baseline deteksi + tracking, benchmark FPS | ✅ Selesai — commit `407d0a0` |
| 3 | Counting dengan tripwire + SQLite | ✅ Selesai — commit `a38a634` |
| 4 | Deteksi lawan arus (wrong-way) + snapshot | ⏳ Berikutnya |
| 5 | Evaluasi (MOTA/IDF1, akurasi hitungan) | ⏳ Butuh anotasi UA-DETRAC |
| 6 | Dashboard Streamlit | ⏳ |
| 7 | (Opsional) Fine-tuning untuk motor / video Jakarta | ⏳ Tanya dulu sebelum training |
| 8 | README lengkap | ⏳ |

**Repo GitHub:** `github.com/Ganeshu15/smarttraffic-cv` (branch `main`). Commit Tahap 2 & 3 belum
tentu sudah di-push — jalankan `git status` / `git push`.

# 2. Cara melanjutkan

```bash
cd "/Users/neshuu/univ jing/5th Semester/Deep Learning/project"
conda activate smarttraffic
python -m pytest -q                                   # harus 15 passed
python -m smarttraffic.pipeline --camera MVI_20011    # video + hitungan + SQLite
```

Untuk melanjutkan bersama Claude Code, buka Claude Code di folder project lalu ketik:

> Baca `PROGRESS.md`, lalu lanjut ke Tahap 4.

## Aturan kerja yang disepakati

- Folder `DETRAC-Images/` **tidak boleh** diubah/dipindah/dihapus. Semua hasil masuk `outputs/`.
- Jangan ekstrak `videos.zip` atau memproses seluruh dataset tanpa bilang dulu.
- Commit atas nama Ganeshu15, **tanpa** baris `Co-Authored-By: Claude`.
- Berhenti di tiap checkpoint. Setiap akhir tahap beri laporan **Ditambah / Diubah / Dihapus**.
- Tanya dulu sebelum training yang lama (Tahap 7) atau keputusan besar.
- `PROMPT_SmartTrafficCV.md` (brief awal) ada di folder tapi di-`.gitignore`.

# 3. Lingkungan

| Item | Nilai |
|---|---|
| Mesin | MacBook Pro Apple M3, macOS, device `mps` (fallback CPU) |
| Environment | conda `smarttraffic` (Python 3.11.18) |
| Paket utama | torch 2.15.0, ultralytics 8.4.220, supervision 0.32.3, opencv 5.1.0, streamlit 1.67.0, motmetrics 1.4.0, pydantic 2.14.4, lap |
| Instal ulang | `conda env create -f environment.yml` (memakai `requirements.txt` + `pip install -e .`) |
| ffmpeg | Homebrew, dipakai untuk menulis video H.264 |

# 4. Data

- **UA-DETRAC** di `DETRAC-Images/DETRAC-Images/`: 100 folder `MVI_xxxxx/` (frame `img00001.jpg`, …,
  960×540, 25 fps), total 140.131 frame, 380–2.635 frame per sekuens.
- `MVI_20011.mp4`: 664 frame (26,6 s) — video uji utama sejauh ini.
- `videos.zip` (1,13 GB, **belum diekstrak**): 100 mp4 yang cocok 1:1 dengan 100 folder frame.
  Inventaris: `outputs/inventory/videos_zip.csv` (dibuat oleh `scripts/inspect_zip.py`).
- **Anotasi UA-DETRAC belum ada.** Untuk Tahap 5, download `DETRAC-Train-Annotations-XML` dan taruh
  di `DETRAC-Annotations/` (sejajar `DETRAC-Images/`).
- Catatan penting: kelas UA-DETRAC hanya `car, van, bus, others` — **tidak ada motor**.
- Rencana data tambahan: video lalu lintas Jakarta (banyak motor) dan dataset motor milik teman
  (cek: ada label bbox? format? sudut kamera? kelas lain ikut dilabel? jumlah & lisensi). Taruh di
  `datasets/motor_<nama>/`.

# 5. Struktur project (saat ini)

```
project/
├── DETRAC-Images/              # dataset (read-only, di-gitignore)
├── configs/
│   ├── default.yaml            # model, device, tracker, counting, storage, output
│   └── cameras/MVI_20011.yaml  # source, ROI, 2 tripwire, interval 10 s
├── src/smarttraffic/
│   ├── config.py      # load + deep-merge YAML, validasi pydantic
│   ├── device.py      # pilih MPS -> CUDA -> CPU
│   ├── sources.py     # video file / folder frame / URL stream
│   ├── detect.py      # wrapper YOLO -> supervision.Detections
│   ├── track.py       # ByteTrack (Ultralytics BYTETracker), ID dirapikan 1,2,3,...
│   ├── geometry.py    # cross product, perpotongan ruas, point-in-polygon, anchor
│   ├── counting.py    # TripwireCounter + IntervalAggregator
│   ├── storage.py     # SQLite: runs, counts, crossings
│   ├── annotate.py    # gambar box/label/trace/ROI/tripwire/HUD + writer H.264
│   └── pipeline.py    # CLI utama
├── scripts/  inspect_zip.py, benchmark.py, pick_tripwire.py
├── tests/    test_config.py, test_track.py, test_counting.py   (15 tes)
├── outputs/  videos/, db/, eval/, zones/, inventory/   (di-gitignore)
├── weights/  yolo11{n,s,m}.pt                          (di-gitignore)
└── environment.yml, requirements.txt, pyproject.toml, .gitignore, PROGRESS.md
```

Belum dibuat (direncanakan): `wrongway.py`, `scripts/make_wrongway_video.py`, `scripts/detrac_to_mot.py`,
`scripts/evaluate.py`, `dashboard/app.py`, `README.md`.

# 6. Tahap yang sudah selesai

## Tahap 1 — Setup ✅

**Yang dilakukan**

- Membuat conda env `smarttraffic` (Python 3.11) + `requirements.txt`, `environment.yml`, `pyproject.toml`
  (layout `src/`, package terinstal editable).
- `.gitignore`: dataset, `datasets/`, semua video & zip, `outputs/`, weights, file PROMPT.
- `device.get_device()` — MPS terdeteksi dan diuji (matmul di MPS berhasil).
- `scripts/inspect_zip.py` — inventaris `videos.zip` tanpa ekstrak (melewati `__MACOSX`).
- `git init`, commit pertama, repo terhubung ke GitHub (kredensial lewat Keychain/VS Code OAuth).

## Tahap 2 — Baseline deteksi + tracking ✅

**Yang dilakukan**

- Pipeline: sumber video → YOLO11 → ByteTrack → anotasi → video H.264 di `outputs/videos/`.
- Benchmark 3 ukuran model × 2 resolusi di `MVI_20011` (Apple M3, MPS):

| Model | imgsz | FPS end-to-end | Deteksi ms/frame | Track ID unik |
|---|---|---|---|---|
| yolo11n | 640 | 76,1 | 10,8 | 119 |
| yolo11n | 960 | 60,3 | 14,0 | 156 |
| yolo11s | 640 | 56,2 | 15,5 | 95 |
| **yolo11s** | **960** | **34,0** | **26,7** | **113** |
| yolo11m | 640 | 28,1 | 33,2 | 81 |
| yolo11m | 960 | 14,5 | 65,9 | 90 |

**Keputusan:** default `yolo11s` @ 960 — real-time (anggaran 40 ms/frame pada 25 fps), dan
resolusi 960 penting untuk motor kecil. ~90 % waktu habis di deteksi. Opsi percepatan nanti:
imgsz 640, model `n`, atau ekspor CoreML (Neural Engine).

**Keputusan desain**

1. ByteTrack memakai `BYTETracker` Ultralytics langsung (supervision 0.32 sudah tidak membawa
   ByteTrack); detektor dan tracker tetap terpisah.
2. Detektor menyimpan box confidence rendah (`conf=0.1`) karena ByteTrack memakai box lemah di tahap
   asosiasi kedua; track baru hanya dari box ≥ 0,25.
3. `agnostic_nms` → satu box per kendaraan walau YOLO ragu car/truck (mencegah hitung ganda).
4. ID track dirapikan jadi 1, 2, 3, … (ID bawaan Ultralytics loncat-loncat).
5. Video ditulis H.264 via ffmpeg supaya bisa diputar di browser/Streamlit.

## Tahap 3 — Counting dengan tripwire ✅

**Hasil di `MVI_20011`**

| Tripwire | Arah | car | truck | Total |
|---|---|---|---|---|
| `main_road` | toward_camera | 24 | 1 | 25 |
| `side_road` | away_from_camera | 23 | 0 | 23 |

- Dicek silang secara independen dari trajektori Tahap 2 → **25 dan 23, cocok persis**.
- 0 hitungan di arah berlawanan (sesuai: kedua jalan satu arah).
- Pipeline tetap **~35 FPS**. Data di `outputs/db/smarttraffic.db` per interval 10 s.

**Metode**

1. Titik acuan `bottom_center` (titik kontak kendaraan dengan jalan).
2. Crossing = ruas posisi-sebelumnya → posisi-sekarang memotong *ruas* tripwire (uji tanda cross product).
3. Arah = sisi tujuan relatif panah p1→p2 (`to_right` / `to_left`, nama bebas di YAML).
4. Sekali hitung per (track ID, tripwire) → anti hitung ganda saat kendaraan "goyang" di garis.
5. Kelas = majority vote riwayat track.
6. ROI difilter sebelum tracking (ID unik turun 113 → 73).
7. Waktu absolut = `start_time` (atau waktu run) + waktu video, diagregasi per `interval_s`.
8. Bug yang ditemukan unit test dan sudah diperbaiki: anchor yang tepat jatuh di garis tidak terhitung.

**Skema SQLite**

- `runs` — satu baris per eksekusi pipeline (kamera, sumber, model, waktu, video).
- `counts` — `interval_start, tripwire_id, direction, class_name, count` (upsert).
- `crossings` — event mentah per kendaraan (dipakai untuk evaluasi Tahap 5).

**Belum diuji:** jendela klik interaktif `scripts/pick_tripwire.py` (hanya mode `--preview` yang diuji).

# 7. Rencana tahap berikutnya

## Tahap 4 — Deteksi lawan arus

- Config per kamera: `lanes[]` = polygon lajur + vektor arah sah (mis. `main_road` arah (0, 1) =
  turun / mendekati kamera; `side_road` arah kira-kira (−1, −1)).
- `wrongway.py`: riwayat anchor per track → dihaluskan (EMA) → vektor perpindahan dalam jendela N frame.
- Pelanggaran jika **cosine similarity < −0,5** **dan** perpindahan ≥ D piksel **dan** bertahan
  K frame berturut-turut. Satu event per track. Semua ambang di config.
- Simpan event ke tabel SQLite `events` + **snapshot** JPG (frame + bbox merah) di `outputs/snapshots/`.
- UA-DETRAC hampir tidak punya kasus lawan arus → `scripts/make_wrongway_video.py` membuat video uji
  sintetis (mis. membalik urutan frame sebagian klip / menggabungkan potongan) + unit test dengan
  trajektori buatan (searah, lawan arah, belok, diam/jitter).

## Tahap 5 — Evaluasi

- Butuh `DETRAC-Train-Annotations-XML` di `DETRAC-Annotations/`.
- `scripts/detrac_to_mot.py`: XML → format MOT; `scripts/evaluate.py`: **MOTA / IDF1** dengan `motmetrics`.
- Akurasi hitungan: hitung crossing dari trajektori ground truth pada tripwire yang sama vs sistem.
- Mapping kelas (harus dijelaskan di laporan): DETRAC `car`→car, `van`→car (atau kelas terpisah),
  `bus`→bus, `others`→truck; COCO `motorcycle` tidak punya padanan di DETRAC. Ingat area *ignore*
  di anotasi DETRAC.
- Output: tabel CSV/Markdown + plot di `outputs/eval/` untuk laporan. Mulai dari 2–3 sekuens.

## Tahap 6 — Dashboard (Streamlit)

- Pilih kamera/run, putar video beranotasi, metrik ringkas (total per kelas, kendaraan/menit),
  grafik volume per kelas vs waktu (Plotly), tabel log pelanggaran + thumbnail snapshot.
- Hanya membaca SQLite + file di `outputs/` (pipeline dan dashboard terpisah).
- Opsional: deploy ke Streamlit Community Cloud untuk demo (akses OAuth Streamlit sudah ada di GitHub).

## Tahap 7 — (Opsional) Fine-tuning

- Hanya jika baseline jelek di video Jakarta (terutama motor).
- Data: dataset motor teman dan/atau dataset kendaraan Indonesia dari Roboflow (format YOLO); campur
  dengan kelas lain agar tidak *catastrophic forgetting*.
- **Tanya dulu sebelum menjalankan training yang lama.**

## Tahap 8 — README

- Instalasi, cara menjalankan pipeline & dashboard, cara menambah kamera baru (copy YAML +
  `pick_tripwire.py`), penjelasan metode singkat untuk laporan, catatan untuk teman yang clone repo
  (dataset & weights tidak ikut).

# 8. To-do terbuka

- [ ] `git push` commit Tahap 2 & 3 ke GitHub (kalau belum).
- [ ] Coba `python scripts/pick_tripwire.py --camera MVI_20011` (jendela klik).
- [ ] Minta dataset motor dari teman (sebelum Tahap 5/7 lebih baik).
- [ ] Download anotasi `DETRAC-Train-Annotations-XML` (untuk Tahap 5).
- [ ] Siapkan video lalu lintas Jakarta (untuk uji motor & Tahap 7).
