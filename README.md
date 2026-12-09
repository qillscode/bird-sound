# bird-sound-id

Klasifikasi suara burung endemik Indonesia dari rekaman Xeno-canto
(audio → mel-spectrogram → CNN). TensorFlow/Keras, librosa, Streamlit.

## Setup lokal

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev,app]"
```

## Setup Colab (training)

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/<user>/bird-sound-id.git
%cd bird-sound-id
!pip install -q -e .
import os
os.environ["BIRDCLF_DATA_ROOT"] = "/content/drive/MyDrive/bird-sound-id/data"
```

## Struktur

| Folder | Isi |
|---|---|
| `configs/` | konfigurasi YAML (spesies, parameter audio) |
| `src/birdclf/` | kode utama (data, features, models, training, evaluation, inference) |
| `scripts/` | entry point CLI |
| `notebooks/` | eksperimen & EDA |
| `app/` | dashboard Streamlit |
| `data/`, `models/` | tidak di-commit |

## Lisensi data

Rekaman dari [xeno-canto.org](https://xeno-canto.org), lisensi Creative
Commons per rekaman — atribusi tercatat di `data/metadata/`.
"# bird-sound" 
