"""Streamlit dashboard: upload audio -> species prediction, spectrogram + timeline.

Run: streamlit run app/streamlit_app.py
Model: models/best/ (override with env BIRDCLF_MODEL_DIR)
"""
import html
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from birdclf import viz  # noqa: E402
from birdclf.inference.predict import BirdClassifier  # noqa: E402

MODEL_DIR = Path(os.environ.get("BIRDCLF_MODEL_DIR", ROOT / "models" / "best"))
SPEC_MAX_SEC = 180        # spectrogram length shown (recordings can be 10 min)
SPEC_MAX_COLS = 1200      # downsample time axis for a light page
# confidence levels: (min prob, label, icon, color)
LEVELS = [(0.7, "Tinggi", "✓", "#1e7a45"), (0.5, "Sedang", "!", "#a86400"), (0.0, "Rendah", "✕", "#b8322a")]
# spectrogram: one hue, light (quiet) -> dark (loud)
SPEC_SCALE = [[0, "#f7f6f2"], [0.45, "#a9cbb8"], [0.75, "#3f8a66"], [1, "#0b3b2a"]]
MODEL_NAMES = {"cnn": "CNN dari nol", "effnet": "EfficientNetV2-B0",
               "effnet_att": "EfficientNetV2-B0 + attention pooling"}

st.set_page_config(page_title="Suara Burung Endemik Indonesia", page_icon="🐦", layout="wide")

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 1.6rem 1.8rem; border-radius: 16px; color: #f3f1ea;
       background: linear-gradient(120deg, #0b3b2a 0%, #1f6f4a 70%, #2f8a5f 100%);}
.hero .eyebrow {font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; opacity: .75;}
.hero h1 {color: #fff; font-size: 2rem; margin: .25rem 0 .35rem 0; padding: 0;}
.hero p {margin: 0; opacity: .85; max-width: 760px;}
.chips {display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem;}
.chip {background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.2);
       padding: .25rem .7rem; border-radius: 999px; font-size: .8rem;}
.card {background: #fff; border: 1px solid #e3e1d8; border-radius: 14px; padding: 1.2rem 1.3rem;}
.card .label {font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; color: #6b7069;}
.card .species {font-size: 1.7rem; font-weight: 700; color: #1d2521; line-height: 1.2; margin-top: .2rem;}
.card .sci {font-style: italic; color: #5b605a;}
.pill {display: inline-block; font-size: .75rem; padding: .1rem .6rem; border-radius: 999px;
       background: #e8efe9; color: #1f6f4a; margin-left: .4rem; font-style: normal;}
.meter {height: 10px; background: #ecebe4; border-radius: 999px; margin: 1rem 0 .4rem 0; overflow: hidden;}
.meter > div {height: 100%; border-radius: 999px;}
.conf {display: flex; justify-content: space-between; font-size: .9rem; color: #1d2521;}
.level {font-weight: 600;}
.note {font-size: .85rem; color: #5b605a; margin-top: .6rem;}
.step {background: #fff; border: 1px solid #e3e1d8; border-radius: 14px; padding: 1rem 1.1rem; min-height: 185px;}
.step .n {display: inline-flex; width: 1.7rem; height: 1.7rem; border-radius: 50%; align-items: center;
          justify-content: center; background: #1f6f4a; color: #fff; font-weight: 700; font-size: .85rem;}
.step h4 {margin: .6rem 0 .3rem 0; font-size: 1rem;}
.step p {margin: 0; font-size: .87rem; color: #5b605a;}
.sp {margin-bottom: .55rem; line-height: 1.3;}
.sp a {text-decoration: none; margin-left: .25rem;}
.sp i {color: #5b605a; font-size: .85rem;}
</style>
"""


@st.cache_resource
def get_model():
    return BirdClassifier(MODEL_DIR)


def level_of(p):
    return next(lv for lv in LEVELS if p >= lv[0])


def xc_url(s):
    return f"https://xeno-canto.org/species/{s['gen']}-{s['sp']}"


# ---------------------------------------------------------------- figures
def bar_top(top):
    names = [t["en"] for t in top][::-1]
    probs = [t["prob"] for t in top][::-1]
    fig = go.Figure(go.Bar(
        x=probs, y=names, orientation="h", marker_color=viz.BLUE, width=0.55,
        text=[f"{p:.0%}" for p in probs], textposition="outside", textfont=dict(color=viz.TEXT_2),
        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
    ))
    fig.update_layout(height=250, margin=dict(l=0, r=10, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(range=[0, 1.12], tickformat=".0%", gridcolor=viz.GRID, zeroline=False),
                      yaxis=dict(tickfont=dict(color=viz.TEXT, size=13)))
    return fig


def _timeline_data(res):
    """Probability over time. Attention model: 0.5 s steps; otherwise per 5 s window."""
    if "frame_probs" in res:
        t, p, step = res["frame_time_sec"], res["frame_probs"], 0.5
        bins = np.floor(t / step).astype(int)            # overlapping windows -> mean per time bin
        uniq = np.unique(bins)
        return (uniq + 0.5) * step, np.stack([p[bins == b].mean(0) for b in uniq])
    return res["window_start_sec"] + 2.5, res["window_probs"]


def time_figure(res, S, freqs_khz, sr, hop, top_idx, names):
    """Spectrogram (top) and per-species probability (bottom) on one shared time axis."""
    stride = max(1, int(np.ceil(S.shape[1] / SPEC_MAX_COLS)))
    S = S[:, ::stride]
    t_spec = np.arange(S.shape[1]) * stride * hop / sr
    t, p = _timeline_data(res)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.58, 0.42])
    fig.add_trace(go.Heatmap(z=S, x=t_spec, y=freqs_khz, colorscale=SPEC_SCALE, showscale=False,
                             hovertemplate="%{x:.1f} s · %{y:.1f} kHz · %{z:.0f} dB<extra></extra>"),
                  row=1, col=1)
    for color, i in zip(viz.CATEGORICAL, top_idx):
        fig.add_trace(go.Scatter(x=t, y=p[:, i], mode="lines", name=names[i], line=dict(color=color, width=2),
                                 hovertemplate=f"{names[i]}: %{{y:.0%}}<extra></extra>"), row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.12, x=0))
    fig.update_yaxes(title_text="frekuensi (kHz)", row=1, col=1, gridcolor="rgba(0,0,0,0)")
    fig.update_yaxes(title_text="probabilitas", range=[0, 1.02], tickformat=".0%", gridcolor=viz.GRID,
                     row=2, col=1)
    fig.update_xaxes(gridcolor=viz.GRID, row=2, col=1, title_text="detik")
    fig.update_xaxes(range=[0, max(t_spec[-1], float(t[-1]))])
    return fig


# ---------------------------------------------------------------- page
st.markdown(CSS, unsafe_allow_html=True)

if not (MODEL_DIR / "model.keras").exists():
    st.error(f"Model tidak ditemukan di `{MODEL_DIR}`. Jalankan `scripts/export_model.py` dulu.")
    st.stop()
clf = get_model()
meta, species = clf.meta, clf.meta["species"]
regions = sorted({s["region"] for s in species})

st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Bioakustik · Monitoring biodiversitas</div>
  <h1>Identifikasi Suara Burung Endemik Indonesia</h1>
  <p>Unggah rekaman suara burung. Model memotongnya per 5 detik, membaca mel-spectrogram,
     lalu menebak spesiesnya dan menunjukkan kapan burung itu bersuara.</p>
  <div class="chips">
    <span class="chip">{len(species)} spesies endemik</span>
    <span class="chip">{len(regions)} wilayah: {", ".join(regions)}</span>
    <span class="chip">{MODEL_NAMES.get(meta["model"], meta["model"])}</span>
    <span class="chip">Macro-F1 test {meta["test_rec_macro_f1"]:.2f}</span>
  </div>
</div>
""", unsafe_allow_html=True)
st.write("")

with st.sidebar:
    st.subheader("Spesies yang dikenali")
    st.caption("Klik ↗ untuk mendengar contoh suaranya di Xeno-canto.")
    for region in regions:
        st.caption(region.upper())
        items = "".join(
            f'<div class="sp"><b>{html.escape(s["en"])}</b>'
            f'<a href="{xc_url(s)}" target="_blank" title="Dengar di Xeno-canto">↗</a>'
            f'<br><i>{s["gen"]} {s["sp"]}</i></div>'
            for s in species if s["region"] == region)
        st.markdown(items, unsafe_allow_html=True)
    st.divider()
    with st.expander("Tentang model"):
        st.markdown(
            f"- Model: `{meta['name']}`\n"
            f"- Fitur: {meta['feature']}, window 5 s\n"
            f"- Macro-F1 per rekaman: val **{meta['val_rec_macro_f1']:.2f}**, "
            f"test **{meta['test_rec_macro_f1']:.2f}**\n"
            "- Data latih: rekaman Xeno-canto (lisensi CC)\n\n"
            "Proyek portfolio, bukan alat identifikasi resmi.")

up = st.file_uploader("Unggah rekaman (wav, mp3, flac, ogg)", type=["wav", "mp3", "flac", "ogg"])

if up is None:
    cols = st.columns(3)
    steps = [("Unggah rekaman", "Rekaman lapangan apa saja. Belum punya? Unduh contoh dari link "
                                "Xeno-canto di sidebar."),
             ("Dipotong per 5 detik", "Audio diubah ke 32 kHz mono, dipotong per 5 detik, lalu diubah "
                                      "menjadi mel-spectrogram (gambar suara)."),
             ("Prediksi + waktu", "Skor tiap potongan dirata-rata jadi satu jawaban. Model attention "
                                  "juga menunjukkan detik ke berapa burung bersuara.")]
    for i, (c, (h, p)) in enumerate(zip(cols, steps), 1):
        c.markdown(f'<div class="step"><span class="n">{i}</span><h4>{h}</h4><p>{p}</p></div>',
                   unsafe_allow_html=True)
    st.stop()

with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
    f.write(up.getbuffer())
    path = f.name
try:
    with st.spinner("Menganalisis rekaman..."):
        res = clf.predict(path)
        S = clf.spectrogram(path, max_sec=SPEC_MAX_SEC)
except Exception as e:  # unreadable / corrupt audio
    st.error(f"File tidak bisa dibaca sebagai audio: {e}")
    st.stop()
finally:
    os.unlink(path)

a = clf.audio
best = res["top"][0]
thr, level, icon, color = level_of(best["prob"])
margin = best["prob"] - res["top"][1]["prob"]
notes = {
    "Tinggi": "Model cukup yakin.",
    "Sedang": f"Kandidat kedua ({res['top'][1]['en']}) masih cukup dekat. Dengarkan ulang untuk memastikan.",
    "Rendah": "Kemungkinan spesies di luar 10 kelas, rekaman terlalu bising, atau burung jarang bersuara.",
}

c1, c2 = st.columns([1, 1.25], gap="large")
with c1:
    st.markdown(f"""
<div class="card">
  <div class="label">Prediksi teratas</div>
  <div class="species">{html.escape(best["en"])}</div>
  <div class="sci">{html.escape(best["scientific"])}<span class="pill">{html.escape(best["region"])}</span></div>
  <div class="meter"><div style="width:{best['prob']:.0%}; background:{color};"></div></div>
  <div class="conf"><span>Keyakinan <b>{best['prob']:.0%}</b></span>
       <span class="level" style="color:{color};">{icon} {level}</span></div>
  <div class="note">{html.escape(notes[level])} Selisih dengan kandidat kedua: {margin:.0%}.</div>
</div>
""", unsafe_allow_html=True)
    st.write("")
    st.audio(up)
    st.caption(f"Durasi {res['duration_sec']:.1f} s · {len(res['window_start_sec'])} potongan 5 s")
with c2:
    st.markdown("**5 kandidat teratas**")
    st.plotly_chart(bar_top(res["top"]), width="stretch", config={"displayModeBar": False})

names = [clf.species.get(lab, {}).get("en", lab) for lab in res["labels"]]
top_idx = [res["labels"].index(t["slug"]) for t in res["top"][:3]]
freqs = librosa.mel_frequencies(n_mels=S.shape[0] + 2, fmin=a["fmin"], fmax=a["fmax"])[1:-1] / 1000

tab1, tab2 = st.tabs(["Kapan burung bersuara", "Cara membaca"])
with tab1:
    shown = min(res["duration_sec"], SPEC_MAX_SEC)
    st.caption(f"Atas: spectrogram ({shown:.0f} detik pertama). Bawah: probabilitas 3 kandidat teratas "
               + ("per 0.5 detik (attention)." if "frame_probs" in res else "per potongan 5 detik."))
    st.plotly_chart(time_figure(res, S, freqs, a["sample_rate"], 512, top_idx, names),
                    width="stretch")
with tab2:
    st.markdown(
        "- **Spectrogram**: sumbu datar = waktu, tegak = frekuensi, warna gelap = suara keras. "
        "Kicauan burung biasanya tampak sebagai garis atau lengkung pendek; garis datar panjang "
        "di 4–9 kHz biasanya serangga.\n"
        "- **Probabilitas**: puncak garis = saat model mendengar spesies itu. Kalau garis datar rendah "
        "sepanjang rekaman, burung mungkin tidak terdengar jelas.\n"
        "- **Keyakinan**: rata-rata skor semua potongan. Tinggi ≥ 70%, sedang 50–70%, rendah < 50%.")
