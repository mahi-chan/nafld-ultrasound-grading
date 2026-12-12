"""Rough steatosis grade (1/2/3) per patient from image features, for pre-sorting only.

Usage: .venv/Scripts/python.exe src/guess_grade.py data/new
Copies each patient's folder img/<pid> to img/<grade>/<pid> and writes guess_grade.csv.
NOT ground truth: the radiologist's us_grade must replace these before training.

Per picture, inside the scan sector:
  echo   = median brightness of the near-field parenchyma (higher -> fattier)
  atten  = far-field / near-field brightness (lower -> fattier, beam attenuated)
  vessel = share of dark (anechoic) pixels in the parenchyma (lower -> vessels blurred)
  diaph  = brightest deep ridge / parenchyma (lower -> diaphragm blurred)
score = z(echo) - z(atten) - z(vessel) - z(diaph), averaged per patient, then cut in thirds.
Liver length is not used: it is only burned into some pictures as text.
"""
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def features(path):
    g = np.asarray(Image.open(path).convert("L"), float)
    rows = np.where((g > 8).mean(1) > 0.1)[0]
    top, h = rows[0], rows[-1] - rows[0]
    band = lambda a, b: g[top + int(a * h): top + int(b * h)]
    near, far, deep = band(0.2, 0.45), band(0.55, 0.75), band(0.6, 1.0)
    near_px = near[near > 8]
    med = np.median(near_px)
    return [med,
            far[far > 8].mean() / near_px.mean(),
            (near_px < 0.5 * med).mean(),
            np.percentile(deep[deep > 8], 99) / med]


def main(root):
    root = Path(root)
    rows = list(csv.DictReader((root / "metadata.csv").open()))
    f = np.array([features(root / r["image_file"]) for r in rows])
    z = (f - f.mean(0)) / f.std(0)
    s = z[:, 0] - z[:, 1] - z[:, 2] - z[:, 3]
    pids = sorted({r["patient_id"] for r in rows})
    score = {p: s[[r["patient_id"] == p for r in rows]].mean() for p in pids}
    cut = np.percentile(list(score.values()), [100 / 3, 200 / 3])
    with (root / "guess_grade.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["patient_id", "guess_grade", "score"])
        for p in sorted(pids, key=score.get):
            grade = 1 + int(np.searchsorted(cut, score[p]))
            w.writerow([p, grade, f"{score[p]:.2f}"])
            shutil.copytree(root / "img" / p, root / "img" / str(grade) / p, dirs_exist_ok=True)
    print(np.bincount([1 + int(np.searchsorted(cut, v)) for v in score.values()])[1:])


if __name__ == "__main__":
    main(sys.argv[1])
