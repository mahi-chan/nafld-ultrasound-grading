"""timm backbone + helpers for the two-phase fine-tuning schedule."""
import timm
from torch import nn

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class ClipClassifier(nn.Module):
    """BiomedCLIP image tower (ViT-B/16 trained on PubMed figures, ultrasound included) + linear head."""

    def __init__(self, num_classes, drop):
        super().__init__()
        import open_clip
        self.backbone = open_clip.create_model_from_pretrained(BIOMEDCLIP)[0].visual  # 512-d image embedding
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(512, num_classes))  # registered last, so unfreeze_top reaches it

    def forward(self, x):
        return self.head(self.backbone(x))

    def get_classifier(self):
        return self.head


def build(name, pretrained=True, num_classes=4, drop=0.3):
    if name == "biomedclip":
        return ClipClassifier(num_classes, drop)
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop)


def freeze_backbone(model):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def unfreeze_top(model, n_tensors):
    # shortcut: unfreezes the last n parameter tensors, not whole blocks; fine for relative comparisons
    for p in list(model.parameters())[-n_tensors:]:
        p.requires_grad = True
