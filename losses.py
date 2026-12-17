
import torch
from torch import nn


def dice_loss(logits, targets, smooth=1e-6):
    probs = torch.sigmoid(logits)

    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dim=dims)
    total = probs.sum(dim=dims) + targets.sum(dim=dims)

    dice = (2 * intersection + smooth) / (total + smooth)
    return 1 - dice.mean()


def dice_score(logits, targets, smooth=1e-6):
    preds = (torch.sigmoid(logits) >= 0.5).float()

    dims = (1, 2, 3)
    intersection = (preds * targets).sum(dim=dims)
    total = preds.sum(dim=dims) + targets.sum(dim=dims)

    dice = (2 * intersection + smooth) / (total + smooth)
    return dice


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.last_bce = None
        self.last_dice = None

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice = dice_loss(logits, targets)

        self.last_bce = bce_loss.detach()
        self.last_dice = dice.detach()

        return bce_loss + dice

    
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, smooth=1e-6):
        super().__init__()

        if alpha < 0 or beta < 0:
            raise ValueError("alpha and beta must be nonnegative")

        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

        self.bce = nn.BCEWithLogitsLoss()
        self.last_bce = None
        self.last_tversky = None

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        prob_comp = 1.0 - probs
        target_comp = (target == 0).to(torch.float32)
        
        true_pos = (probs * target).sum(dim=(1, 2, 3))
        false_pos = (probs * target_comp).sum(dim=(1, 2, 3))
        false_neg = (prob_comp * target).sum(dim=(1, 2, 3))

        tversky_index = (
            (true_pos + self.smooth)
            / (
                true_pos
                + self.alpha * false_pos
                + self.beta * false_neg
                + self.smooth
            )
        )

        bce_loss = self.bce(logits, target)
        tversky_loss = (1 - tversky_index).mean()        
        self.last_bce = bce_loss.detach()
        self.last_tversky = tversky_loss.detach()

        return bce_loss + tversky_loss