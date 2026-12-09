"""Run one experiment end to end: data -> model -> train -> evaluate -> save."""
import json
import time
from pathlib import Path

import keras
import numpy as np

from birdclf.evaluation.metrics import evaluate
from birdclf.models.build import BUILDERS, get_backbone
from birdclf.training.data import load_split, make_dataset, sample_weights


def _compile(model, lr):
    model.compile(
        optimizer=keras.optimizers.AdamW(lr, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=[keras.metrics.CategoricalAccuracy(name="acc"),
                 keras.metrics.F1Score(average="macro", name="f1")],
    )


def _callbacks(patience):
    # monitor val macro-F1 (the project metric), not val loss
    return [
        keras.callbacks.EarlyStopping(monitor="val_f1", mode="max", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_f1", mode="max", factor=0.5,
                                          patience=3, min_lr=1e-6),
    ]


def _history(*hists):
    out = {}
    for h in hists:
        for k, v in h.history.items():
            out.setdefault(k, []).extend(float(x) for x in v)
    return out


def fit_model(exp: dict, cfg: dict, tr: dict, va: dict):
    """Build + train one model on arrays tr/va (dicts from load_split). -> (model, history, minutes).

    Shared by the main experiments and the cross-validation, so both train identically.
    """
    t = cfg["train"]
    keras.utils.set_random_seed(cfg["seed"])
    k = len(tr["labels"])
    input_shape = (*tr["X"].shape[1:], 1)

    # Normalization statistics from TRAIN only (val/test never leak into training)
    norm = keras.layers.Normalization(axis=None, name="norm")
    idx = np.random.default_rng(cfg["seed"]).choice(len(tr["X"]), min(1000, len(tr["X"])), replace=False)
    norm.adapt(tr["X"][idx].astype(np.float32)[..., None])

    aug = exp["augment"]
    model = BUILDERS[exp["model"]](input_shape, k, norm, aug, t["augment"])

    w = sample_weights(tr["y"], tr["q"], k, t["quality_weight"])
    ds_tr = make_dataset(tr["X"], tr["y"], k, w, t["batch_size"], shuffle=True,
                         mixup_alpha=t["augment"]["mixup_alpha"] if aug else 0.0, seed=cfg["seed"])
    ds_va = make_dataset(va["X"], va["y"], k, batch_size=t["batch_size"])

    start = time.time()
    hists = []
    backbone = get_backbone(model)
    if backbone is not None:
        # phase 1: train only the new head; random head weights would wreck pretrained features
        _compile(model, t["lr"])
        hists.append(model.fit(ds_tr, validation_data=ds_va, epochs=t["head_epochs"], verbose=2))
        # phase 2: unfreeze backbone, small learning rate
        backbone.trainable = True
        _compile(model, t["finetune_lr"])
    else:
        _compile(model, t["lr"])
    hists.append(model.fit(ds_tr, validation_data=ds_va, epochs=t["epochs"],
                           callbacks=_callbacks(t["patience"]), verbose=2))
    return model, _history(*hists), (time.time() - start) / 60


def predict_windows(model, d: dict) -> np.ndarray:
    k = len(d["labels"])
    return model.predict(make_dataset(d["X"], d["y"], k, batch_size=64), verbose=0)


def run_experiment(name: str, exp: dict, cfg: dict, proc_dir: Path, out_dir: Path) -> dict:
    """exp: {model, feature, augment, exclude_quality?}. Saves to out_dir/name/."""
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    tr = load_split(proc_dir, "train", exp["feature"], exp.get("exclude_quality", ()))
    va = load_split(proc_dir, "val", exp["feature"])
    te = load_split(proc_dir, "test", exp["feature"])
    labels = tr["labels"]
    model, history, train_min = fit_model(exp, cfg, tr, va)

    results = {"name": name, **exp, "train_minutes": round(train_min, 1),
               "params": int(model.count_params()), "history": history}
    preds = {}
    for split, d in [("val", va), ("test", te)]:
        probs = predict_windows(model, d)
        results[split] = evaluate(probs, d["y"], d["rec_id"], d["q"], labels)
        preds[f"{split}_probs"], preds[f"{split}_y"], preds[f"{split}_rec"] = probs, d["y"], d["rec_id"]

    model.save(out / "model.keras")
    np.savez(out / "predictions.npz", **preds, labels=np.array(labels))
    meta = {"name": name, "model": exp["model"], "feature": exp["feature"], "labels": labels,
            "audio": cfg["audio"], "species": cfg["species"],
            "val_rec_macro_f1": results["val"]["rec_macro_f1"],
            "test_rec_macro_f1": results["test"]["rec_macro_f1"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"{name}: val rec-F1 {results['val']['rec_macro_f1']:.3f} | "
          f"test rec-F1 {results['test']['rec_macro_f1']:.3f} {results['test']['rec_macro_f1_ci95']} "
          f"| {train_min:.1f} min")
    return results
