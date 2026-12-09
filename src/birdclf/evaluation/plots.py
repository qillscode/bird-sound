"""Evaluation figures (matplotlib, project style from birdclf.viz)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from birdclf import viz

# sequential: one hue, light -> dark
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])


def compare_experiments(results: list[dict], split="test", ax=None):
    """Recording-level macro-F1 per experiment with 95% bootstrap CI."""
    ax = ax or plt.subplots(figsize=(8, 0.5 * len(results) + 1))[1]
    names = [r["name"] for r in results]
    f1 = np.array([r[split]["rec_macro_f1"] for r in results])
    ci = np.array([r[split]["rec_macro_f1_ci95"] for r in results])
    yy = np.arange(len(names))
    ax.barh(yy, f1, color=viz.BLUE, height=0.55)
    ax.errorbar(f1, yy, xerr=[f1 - ci[:, 0], ci[:, 1] - f1], fmt="none", ecolor=viz.TEXT, capsize=3, lw=1)
    for y, v in zip(yy, f1):
        ax.text(0.01, y, f"{v:.2f}", va="center", color="white", fontweight="bold")
    ax.set_yticks(yy, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Macro-F1 per rekaman ({split}), garis = 95% CI")
    ax.set_title(f"Perbandingan eksperimen — {split}")
    return ax


def training_curves(results: list[dict]):
    """Val macro-F1 per epoch, one small panel per experiment (no color juggling)."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 2.8), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), results):
        h = r["history"]
        ax.plot(h["f1"], color=viz.AXIS, lw=2, label="train")
        ax.plot(h["val_f1"], color=viz.BLUE, lw=2, label="val")
        ax.set_title(r["name"], fontsize=8)
        ax.set_xlabel("epoch")
    np.atleast_1d(axes)[0].set_ylabel("macro-F1 (window)")
    np.atleast_1d(axes)[0].legend()
    plt.tight_layout()
    return fig


def confusion(cm, labels, ax=None, title="Confusion matrix (per rekaman, dinormalisasi per baris)"):
    cm = np.asarray(cm, float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax = ax or plt.subplots(figsize=(7.5, 6.5))[1]
    ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else viz.TEXT)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label asli")
    ax.grid(False)
    ax.set_title(title)
    return ax


def per_class_f1(result: dict, split="test", ax=None):
    d = result[split]["rec_per_class_f1"]
    names, vals = list(d), list(d.values())
    order = np.argsort(vals)
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    ax.barh(np.array(names)[order], np.array(vals)[order], color=viz.BLUE, height=0.6)
    for y, v in enumerate(np.array(vals)[order]):
        ax.text(v, y, f" {v:.2f}", va="center", color=viz.TEXT_2)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 per rekaman")
    ax.set_title(f"F1 per spesies — {result['name']} ({split})")
    return ax
