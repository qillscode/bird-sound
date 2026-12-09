# bird-sound

Klasifikasi suara burung endemik Indonesia dari rekaman Xeno-canto
(audio → mel-spectrogram → CNN) untuk monitoring biodiversitas.
TensorFlow/Keras, librosa, Streamlit. Notebook disusun mengikuti CRISP-DM.

## Spesies (10 kelas)

| Spesies | Nama ilmiah | Wilayah | Rekaman A–C | Perekam |
|---|---|---|---|---|
| Flame-fronted Barbet | *Psilopogon armillaris* | Jawa, Bali | 55 | 24 |
| Halmahera Paradise-crow | *Lycocorax pyrrhopterus* | Maluku Utara | 52 | 10 |
| Javan Tesia | *Tesia superciliaris* | Jawa | 51 | 15 |
| Black-billed Koel | *Eudynamys melanorhynchus* | Sulawesi | 47 | 12 |
| Sulawesi Babbler | *Pellorneum celebense* | Sulawesi | 42 | 15 |
| Sulawesi Scops Owl | *Otus manadensis* | Sulawesi | 39 | 17 |
| Standardwing | *Semioptera wallacii* | Maluku Utara | 35 | 17 |
| Javan Fulvetta | *Alcippe pyrrhoptera* | Jawa | 32 | 13 |
| Piping Crow | *Corvus typicus* | Sulawesi | 30 | 11 |
| Ochre-bellied Boobook | *Ninox ochracea* | Sulawesi | 23 | 12 |

### Kenapa 10 spesies ini

Dari 30 kandidat endemik (`configs/candidates.yaml`), disurvei lewat
`scripts/survey_species.py`. Kriteria:

1. **≥23 rekaman kualitas A–C dari Indonesia.** Sebagian besar endemik
   punya <20 rekaman — terlalu sedikit untuk dibagi train/val/test.
2. **≥10 perekam berbeda.** Split dilakukan per perekam agar model tidak
   menghafal mikrofon/lokasi; perlu cukup perekam di tiap split.
3. **Audio bisa diunduh.** Bali Myna, Javan Banded Pitta, dan Sumatran
   Laughingthrush lolos kriteria 1–2, tapi berstatus *restricted* di
   Xeno-canto: audionya disembunyikan karena dipakai untuk memikat burung
   dalam perdagangan ilegal.

10 kelas = cukup untuk klasifikasi yang tidak trivial, tetapi setiap kelas
masih punya data yang layak. Dua burung hantu Sulawesi (Scops Owl dan
Boobook) sengaja disertakan sebagai pasangan yang mirip secara akustik.

### Kualitas rekaman

Rekaman kualitas **C** ikut diambil (+14% data) agar model terbiasa dengan
audio lapangan yang tidak bersih. Dampaknya diukur lewat ablation
(dengan vs tanpa C) dan metrik per kualitas.

## Struktur notebook (CRISP-DM)

| Notebook | Isi |
|---|---|
| `01_data_understanding_collection` | Pengumpulan data dari Xeno-canto (dijalankan sekali) |
| `02_crisp_dm` | Semua fase CRISP-DM: Business Understanding → Data Understanding (EDA) → Data Preparation → Modeling → Evaluation → Deployment |
| `03_validation_cv` | Validasi lanjutan: 5-fold cross-validation per perekam, e4 (log-mel) vs e5 (PCEN) |

Dashboard Streamlit (fase Deployment) ada di `app/`.

## Pipeline

```
Xeno-canto API ─► audio (Drive) ─► split per perekam ─► 32 kHz mono ─► mel 150–14000 Hz
   ─► window 5 s (train: 24 paling aktif/rekaman) ─► log-mel | PCEN ─► model ─► rata-rata per rekaman
```

| Eksperimen | Menguji |
|---|---|
| e1 CNN dari nol | baseline |
| e2 + augmentasi (SpecAugment, mixup, noise) | efek augmentasi |
| e3 EfficientNetV2-B0 ImageNet | efek transfer learning |
| e4 + attention pooling (SED) | model utama: belajar *kapan* burung bersuara dari label per rekaman |
| e5 = e4 dengan PCEN | ablation fitur (noise serangga) |
| e6 = e4 tanpa kualitas C | ablation kualitas data |

Metrik utama: **macro-F1 per rekaman** dengan 95% bootstrap CI. Model dipilih dengan val,
test hanya untuk laporan akhir.

## Hasil

Macro-F1 per rekaman (test: 50 rekaman, 7 perekam; 95% bootstrap CI).

| Eksperimen | Val | Test | 95% CI (test) |
|---|---|---|---|
| e1 CNN dari nol | 0.595 | 0.476 | 0.33–0.57 |
| e2 + augmentasi | 0.565 | 0.463 | 0.32–0.56 |
| e3 EfficientNetV2-B0 | 0.728 | 0.727 | 0.54–0.83 |
| e4 + attention pooling | 0.794 | 0.758 | 0.58–0.87 |
| e5 = e4 + PCEN | 0.764 | 0.893 | 0.75–0.98 |
| **e6 = e4 tanpa C** (terpilih, val tertinggi) | **0.815** | **0.775** | 0.60–0.89 |

- **Transfer learning** memberi lompatan terbesar (+0.26 test) dan paling meyakinkan.
- **Attention pooling** naik di val dan test, tapi CI masih tumpang tindih.
- **PCEN** naik besar di test tapi turun di val: belum bisa disimpulkan dengan data sekecil ini.
  Diuji ulang dengan cross-validation per perekam di notebook `03` (~400 rekaman, uji berpasangan).
- **Kualitas C** tidak terbukti membantu dengan bobot 0.5.
- Model dipilih dengan val, bukan test. Detail dan analisis: notebook `02_crisp_dm`, bagian 5.

## Menjalankan

| Langkah | Di mana | Perintah |
|---|---|---|
| Download data | Colab | `notebooks/01_data_understanding_collection.ipynb` |
| EDA → training → evaluasi → ekspor | Colab (GPU) | `notebooks/02_crisp_dm.ipynb` |
| Cross-validation e4 vs e5 | Colab (GPU) | `notebooks/03_validation_cv.ipynb` |
| Test unit | lokal | `pytest tests` |
| Dashboard | Colab (sel terakhir notebook 02) atau lokal | `streamlit run app/streamlit_app.py` |

## Setup lokal

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev,app]"
```

API key Xeno-canto: salin `.env.example` → `.env`, isi `XC_API_KEY`.

## Setup Colab

Simpan `XC_API_KEY` di Colab Secrets, lalu jalankan
`notebooks/01_data_understanding_collection.ipynb`. Data disimpan di
Google Drive via env var `BIRDCLF_DATA_ROOT`.

## Struktur

| Folder | Isi |
|---|---|
| `configs/` | konfigurasi YAML (spesies, parameter audio) |
| `src/birdclf/` | kode utama (data, features, models, training, evaluation, inference) |
| `scripts/` | entry point CLI |
| `notebooks/` | notebook per fase CRISP-DM |
| `app/` | dashboard Streamlit |
| `data/`, `models/` | tidak di-commit |

## Lisensi data

Rekaman dari [xeno-canto.org](https://xeno-canto.org), lisensi Creative
Commons per rekaman — perekam & lisensi tercatat di
`data/metadata/recordings.csv`.
