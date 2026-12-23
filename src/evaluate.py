"""Metrics from the proposal 5.1/5.2: 4-class + binary-collapsed, frame- and patient-level, bootstrap CIs."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score
from dataset import CLASSES


def _div(a, b):
    return float(a / b) if b else float("nan")


def _rates(tp, fn, fp, tn):
    return {"sensitivity": _div(tp, tp + fn), "specificity": _div(tn, tn + fp),
            "ppv": _div(tp, tp + fp), "npv": _div(tn, tn + fn), "f1": _div(2 * tp, 2 * tp + fp + fn)}


def _core(y, pred, probs):
    n = len(CLASSES)
    cm = confusion_matrix(y, pred, labels=range(n))
    per = {}
    for c in range(n):
        tp = cm[c, c]; fn = cm[c].sum() - tp; fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
        per[CLASSES[c]] = _rates(tp, fn, fp, tn)
    # baseline's 6.4% cutoff puts Mild in the NAFLD group: Normal vs Mild+Moderate+Severe
    yb, pb = (y >= 1).astype(int), (pred >= 1).astype(int)
    tp = ((yb == 1) & (pb == 1)).sum(); fn = ((yb == 1) & (pb == 0)).sum()
    fp = ((yb == 0) & (pb == 1)).sum(); tn = ((yb == 0) & (pb == 0)).sum()
    binary = {**_rates(tp, fn, fp, tn), "accuracy": _div(tp + tn, len(y))}
    if 0 < yb.sum() < len(yb):
        binary["auc"] = float(roc_auc_score(yb, 1 - probs[:, 0]))
    return {"accuracy": float((y == pred).mean()),
            "kappa_quadratic": float(cohen_kappa_score(y, pred, weights="quadratic")),
            "per_class": per, "confusion_matrix": cm.tolist(), "binary": binary}


def _patient_level(y, probs, patients):
    ids = np.unique(patients)
    py = np.array([y[patients == i][0] for i in ids])
    pp = np.array([probs[patients == i].mean(0) for i in ids])  # average view probabilities per patient
    return py, pp, ids


def _bootstrap(py, pp, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    acc, kap = [], []
    for _ in range(n):
        i = rng.integers(0, len(py), len(py))
        pred = pp[i].argmax(1)
        acc.append((py[i] == pred).mean())
        kap.append(cohen_kappa_score(py[i], pred, weights="quadratic"))
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return {"accuracy_95ci": ci(acc), "kappa_95ci": ci(kap)}


def evaluate(y, probs, patients):
    y, probs, patients = map(np.asarray, (y, probs, patients))
    py, pp, _ = _patient_level(y, probs, patients)
    return {"frame_level": _core(y, probs.argmax(1), probs),
            "patient_level": {**_core(py, pp.argmax(1), pp), **_bootstrap(py, pp)},
            "n_images": int(len(y)), "n_patients": int(len(py))}


def save(res, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    cm = np.array(res["patient_level"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45); ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Radiologist grade (true)")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=200); plt.close(fig)
