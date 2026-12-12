"""python src/synthetic.py data/synthetic  -> fake patients (brighter speckle = higher grade) for smoke-testing the pipeline only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def make(out, n_patients=40, views=10, size=128, seed=0):
    rng, out, rows = np.random.default_rng(seed), Path(out), []
    (out / "img").mkdir(parents=True, exist_ok=True)
    for p in range(n_patients):
        pdff = max(0.5, float(rng.choice([2, 4, 8, 12, 18, 22, 28, 35]) + rng.normal(0, 1)))
        for v in range(views):
            img = np.clip(rng.normal(0.25 + 0.012 * pdff, 0.15, (size, size)), 0, 1)
            f = f"img/P{p:03d}_v{v}.png"
            Image.fromarray((img * 255).astype("uint8")).save(out / f)
            rows.append(dict(patient_id=f"P{p:03d}", view=v, image_file=f, us_grade=sum(pdff >= c for c in (5, 15, 25))))
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)


if __name__ == "__main__":
    make(sys.argv[1])
