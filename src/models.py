"""timm backbone + helpers for the two-phase fine-tuning schedule."""
import timm


def build(name, pretrained=True, num_classes=4, drop=0.3):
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
