"""Window-level and recording-level metrics (numpy/sklearn only)."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def aggregate_by_recording(probs: np.ndarray, rec_ids: np.ndarray, y: np.ndarray):
    """Mean window probabilities per recording -> (rec_ids, y_rec, probs_rec).

    This is how the model is used in practice: one answer per recording.
    """
    recs, inv = np.unique(rec_ids, return_inverse=True)
    sums = np.zeros((len(recs), probs.shape[1]))
    np.add.at(sums, inv, probs)
    counts = np.bincount(inv, minlength=len(recs))[:, None]
    y_rec = np.zeros(len(recs), dtype=int)
    y_rec[inv] = y
    return recs, y_rec, sums / counts


def macro_f1(y_true, y_pred, n_classes=None):
    """Macro-F1 over classes that occur in y_true or y_pred.

    Not over all n_classes: a bootstrap sample or a quality subset can miss a
    class, and counting that class as F1 = 0 would bias the score down.
    """
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def bootstrap_ci(y_true, y_pred, n_classes, n_boot=1000, seed=42, alpha=0.05):
    """95% CI of macro-F1 by resampling recordings. Small test set -> report a range."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = [macro_f1(y_true[i], y_pred[i], n_classes)
              for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.quantile(scores, alpha / 2)), float(np.quantile(scores, 1 - alpha / 2))


def evaluate(probs, y, rec_ids, quality, labels) -> dict:
    """All metrics for one split. Recording-level is the headline number."""
    k = len(labels)
    y_win = probs.argmax(1)
    recs, y_rec, p_rec = aggregate_by_recording(probs, rec_ids, y)
    pred_rec = p_rec.argmax(1)

    q_rec = {r: q for r, q in zip(rec_ids, quality)}
    q_arr = np.array([q_rec[r] for r in recs])
    per_quality = {q: round(float(macro_f1(y_rec[q_arr == q], pred_rec[q_arr == q], k)), 4)
                   for q in sorted(set(q_arr))}

    per_class = f1_score(y_rec, pred_rec, labels=range(k), average=None, zero_division=0)
    lo, hi = bootstrap_ci(y_rec, pred_rec, k)
    return {
        "window_macro_f1": round(float(macro_f1(y, y_win, k)), 4),
        "window_accuracy": round(float(accuracy_score(y, y_win)), 4),
        "rec_macro_f1": round(float(macro_f1(y_rec, pred_rec, k)), 4),
        "rec_macro_f1_ci95": [round(lo, 4), round(hi, 4)],
        "rec_accuracy": round(float(accuracy_score(y_rec, pred_rec)), 4),
        "rec_per_class_f1": {lab: round(float(f), 4) for lab, f in zip(labels, per_class)},
        "rec_macro_f1_by_quality": per_quality,
        "rec_confusion": confusion_matrix(y_rec, pred_rec, labels=range(k)).tolist(),
        "n_windows": int(len(y)),
        "n_recordings": int(len(recs)),
    }
