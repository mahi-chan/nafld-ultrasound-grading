"""python src/gradcam.py configs/smoke.yaml   (needs results/<name>/final/model.pt from train.py --final)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import dataset as D, models as M


def target_layer(model):
    for attr in ("layer4", "blocks", "features"):  # resnet / efficientnet / densenet in timm
        if hasattr(model, attr):
            return getattr(model, attr)[-1]
    raise ValueError("add the last conv block for this backbone")


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path("results") / cfg["name"] / "final"
    model = M.build(cfg["model"], False, len(D.CLASSES), cfg["drop"])
    model.load_state_dict(torch.load(out / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    _, ext = D.external_split(D.load_table(cfg["csv"]), cfg["external_frac"], cfg["seed"])
    # first image of the first gradcam_n external patients of each grade
    sample = ext.groupby("patient_id").head(1).groupby("label").head(cfg["gradcam_n"]).reset_index(drop=True)
    ds = D.USDataset(sample, cfg["img_root"], False, cfg["size"], cfg.get("gain_norm", False), False, cfg.get("common_res", 0))
    (out / "gradcam").mkdir(exist_ok=True)
    rows = []
    with GradCAM(model=model, target_layers=[target_layer(model)]) as cam:
        for i, r in sample.iterrows():
            x, _ = ds[i]
            with torch.no_grad():
                pred = int(model(x[None]).argmax(1))
            rgb = np.asarray(Image.open(f"{cfg['img_root']}/{r.image_file}").convert("RGB").resize((cfg["size"],) * 2)) / 255
            vis = show_cam_on_image(rgb.astype(np.float32), cam(x[None], targets=None)[0], use_rgb=True)
            name = f"true{D.CLASSES[r.label]}_pred{D.CLASSES[pred]}_{r.patient_id}.png"  # no text drawn on the image itself
            Image.fromarray(np.hstack([(rgb * 255).astype(np.uint8), vis])).save(out / "gradcam" / name)
            rows.append((name, r.patient_id, r.image_file, D.CLASSES[r.label], D.CLASSES[pred]))
    pd.DataFrame(rows, columns=["file", "patient_id", "image_file", "true_grade", "predicted_grade"]).to_csv(out / "gradcam" / "index.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
