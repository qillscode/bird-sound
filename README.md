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

| Fase | Notebook |
|---|---|
| Business Understanding | `00_business_understanding` |
| Data Understanding | `01_data_understanding_collection`, `02_data_understanding_eda` |
| Data Preparation | `03_data_preparation` |
| Modeling | `04_…`, `05_…`, `06_…` |
| Evaluation | `07_evaluation` |
| Deployment | `app/` (Streamlit) |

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
