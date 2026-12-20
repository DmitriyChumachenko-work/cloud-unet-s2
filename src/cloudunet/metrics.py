"""Loss and metrics for binary cloud masks."""
import torch
import torch.nn.functional as F


def dice_bce_loss(logits, target, valid=None, bce_weight=0.5, eps=1.0):
    """BCE + soft Dice. ``valid`` (same shape, 0/1) excludes no-data pixels."""
    if valid is None:
        valid = torch.ones_like(target)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    t = target * valid
    dice = 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)
    return bce_weight * bce + (1 - bce_weight) * dice


@torch.no_grad()
def confusion(logits, target, valid=None, threshold=0.5):
    """(tp, fp, fn, tn) counts as Python ints."""
    pred = torch.sigmoid(logits) > threshold
    t = target > 0.5
    v = torch.ones_like(t) if valid is None else valid > 0.5
    return tuple(int(x) for x in ((pred & t & v).sum(), (pred & ~t & v).sum(),
                                  (~pred & t & v).sum(), (~pred & ~t & v).sum()))


def scores(tp, fp, fn, tn):
    """Overall accuracy, precision, recall, F1 and IoU of the cloud class."""
    div = lambda a, b: a / b if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {"accuracy": div(tp + tn, tp + fp + fn + tn), "precision": precision, "recall": recall,
            "f1": div(2 * precision * recall, precision + recall), "iou": div(tp, tp + fp + fn)}
