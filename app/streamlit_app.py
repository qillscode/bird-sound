"""Streamlit dashboard: upload audio -> species prediction, spectrogram, timeline.

Run: streamlit run app/streamlit_app.py
Model: models/best/ (override with env BIRDCLF_MODEL_DIR)
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from birdclf import viz  # noqa: E402
from birdclf.inference.predict import BirdClassifier  # noqa: E402

MODEL_DIR = Path(os.environ.get("BIRDCLF_MODEL_DIR", ROOT / "models" / "best"))
LOW_CONFIDENCE = 0.5
viz.set_style()
st.set_page_config(page_title="Suara Burung Endemik Indonesia", page_icon="🐦", layout="wide")


@st.cache_resource
def get_model():
    return BirdClassifier(MODEL_DIR)


def bar_top(top):
    names = [t["en"] for t in top][::-1]
    probs = [t["prob"] for t in top][::-1]
    fig = go.Figure(go.Bar(
        x=probs, y=names, orientation="h", marker_color=viz.BLUE,
        text=[f"{p:.0%}" for p in probs], textposition="outside",
        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
    ))
    fig.update_layout(height=260, margin=dict(l=0, r=40, t=10, b=0), plot_bgcolor="white",
                      xaxis=dict(range=[0, 1.1], tickformat=".0%", gridcolor=viz.GRID))
    return fig


def timeline(res, top_idx):
    """Probability over time for the top species. Attention model: 0.5 s steps; otherwise per window."""
    if "frame_probs" in res:
        t, p, step = res["frame_time_sec"], res["frame_probs"], 0.5
        bins = np.floor(t / step).astype(int)            # overlapping windows -> average per time bin
        uniq = np.unique(bins)
        t = (uniq + 0.5) * step
        p = np.stack([p[bins == b].mean(0) for b in uniq])
    else:
        t = res["window_start_sec"] + 2.5
        p = res["window_probs"]
    fig = go.Figure()
    for color, i in zip(viz.CATEGORICAL, top_idx):
        name = res["labels"][i]
        fig.add_trace(go.Scatter(x=t, y=p[:, i], mode="lines", name=name, line=dict(color=color, width=2),
                                 hovertemplate=f"{name}<br>%{{x:.1f}} s: %{{y:.0%}}<extra></extra>"))
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
                      hovermode="x unified", legend=dict(orientation="h", y=1.15),
                      xaxis=dict(title="detik", gridcolor=viz.GRID),
                      yaxis=dict(title="probabilitas", range=[0, 1], tickformat=".0%", gridcolor=viz.GRID))
    return fig


def spectrogram_fig(S, sr, hop=512):
    fig, ax = plt.subplots(figsize=(12, 3))
    dur = S.shape[1] * hop / sr
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", extent=[0, dur, 0, S.shape[0]])
    ax.set_xlabel("detik")
    ax.set_ylabel("mel bin")
    ax.grid(False)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------- UI
st.title("🐦 Identifikasi Suara Burung Endemik Indonesia")
st.caption("Upload rekaman → model memprediksi 1 dari 10 spesies endemik. "
           "Data latih: Xeno-canto (CC). Proyek portfolio — bukan alat identifikasi resmi.")

if not (MODEL_DIR / "model.keras").exists():
    st.error(f"Model tidak ditemukan di `{MODEL_DIR}`. Jalankan `scripts/export_model.py` dulu.")
    st.stop()
clf = get_model()

with st.sidebar:
    st.header("Spesies yang dikenali")
    for s in clf.meta["species"]:
        st.markdown(f"**{s['en']}**  \n*{s['gen']} {s['sp']}* · {s['region']}")
    st.divider()
    st.caption(f"Model: `{clf.meta['name']}` ({clf.meta['model']}, {clf.meta['feature']})  \n"
               f"Test macro-F1 per rekaman: **{clf.meta['test_rec_macro_f1']:.2f}**")

up = st.file_uploader("Upload audio (wav, mp3, flac, ogg)", type=["wav", "mp3", "flac", "ogg"])
if up is None:
    st.info("Belum ada file. Coba rekaman dari xeno-canto.org untuk salah satu spesies di sidebar.")
    st.stop()

st.audio(up)
with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
    f.write(up.getbuffer())
    path = f.name

with st.spinner("Menganalisis..."):
    res = clf.predict(path)
    S = clf.spectrogram(path)
os.unlink(path)

best = res["top"][0]
c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Prediksi", best["en"], f"{best['prob']:.0%} yakin", delta_color="off")
    st.markdown(f"*{best['scientific']}* · {best['region']}")
    if best["prob"] < LOW_CONFIDENCE:
        st.warning("Keyakinan rendah: mungkin spesies di luar 10 kelas, atau rekaman terlalu bising.")
    st.caption(f"Durasi {res['duration_sec']:.1f} s · {len(res['window_start_sec'])} window 5 s")
with c2:
    st.plotly_chart(bar_top(res["top"]), use_container_width=True)

st.subheader("Kapan burung bersuara?")
top_idx = [res["labels"].index(t["slug"]) for t in res["top"][:3]]
st.plotly_chart(timeline(res, top_idx), use_container_width=True)
st.caption("Model attention: resolusi 0.5 s. Model lain: per window 5 s." if "frame_probs" in res
           else "Probabilitas per window 5 s (geser 2.5 s).")

st.subheader("Spectrogram (log-mel, 60 detik pertama)")
st.pyplot(spectrogram_fig(S, clf.audio["sample_rate"]))
