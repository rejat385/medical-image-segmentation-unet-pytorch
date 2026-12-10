from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

from dataset import PolypDataset
from models.unet import UNet
from collections import defaultdict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VISUAL_CHECK = Path("manual")
VISUAL_CHECK.mkdir(exist_ok=True)
BATCH_SIZE = 8
PROB_THRESHOLD_BINARY_CLASS = 0.7

def calculate_metrics(pred, target, eps=1e-6):
    intersection = (pred * target).sum(dim=(1, 2, 3))
    pred_area = pred.sum(dim=(1, 2, 3))
    target_area = target.sum(dim=(1, 2, 3))

    dice = (
        (2 * intersection + eps)
        / (pred_area + target_area + eps)
    )

    union = pred_area + target_area - intersection
    iou = (intersection + eps) / (union + eps)

    return dice, iou

def classification_eval(pred, target):
    pred_comp = (pred == 0).to(torch.float32)
    target_comp = (target == 0).to(torch.float32)

    true_pos = (pred * target).sum(dim=(1, 2, 3))
    false_pos = (pred * target_comp).sum(dim=(1, 2, 3))
    false_neg = (pred_comp * target).sum(dim=(1, 2, 3))

    precision = true_pos / (true_pos + false_pos).clamp_min(1e-6)
    recall = true_pos / (true_pos + false_neg).clamp_min(1e-6)

    return precision, recall


def main():
    dataset = PolypDataset(size=128)

    splits = torch.load(
        "checkpoints/split_indices.pt",
        weights_only=True
    )
    val_set = Subset(dataset, splits["val"])
    loader = DataLoader(
            val_set, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=0
        )

    model = UNet().to(DEVICE)
    model.load_state_dict(
        torch.load(
            "checkpoints/unet_expB_best.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )
    model.eval()

    for threshold in [0.3, 0.5, 0.7]:
        # Initialize a dictionary where each key defaults to an empty list
        results = defaultdict(list)
        final_result = defaultdict(list)
        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(loader):
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                
                logits = model(images)
                probabilities = torch.sigmoid(logits)
                preds = (probabilities >= threshold).float()
                
                dice, iou = calculate_metrics(preds, masks)
                precision, recall = classification_eval(pred=preds, target=masks)

                results["probabilities"].append(probabilities.cpu())
                results["images"].append(images.cpu())
                results["masks"].append(masks.cpu())
                results["preds"].append(preds.cpu())
                results["dice"].append(dice.cpu())
                results["iou"].append(iou.cpu())
                results["precision"].append(precision.cpu())
                results["recall"].append(recall.cpu())


        keys = ["probabilities", "images", "masks", "preds", "dice", "iou", "precision", "recall"]
        final_result = {k: torch.cat(results[k], dim=0) for k in keys}

        '''
        print("Final Results Dict:")
        for key in [
            "probabilities",
            "images",
            "masks",
            "preds",
            "dice",
            "iou",
            "precision",
            "recall",
        ]:
            print(f"{key.capitalize()}: {final_result[key].shape}")
        '''
            
        sorted_indices = torch.argsort(final_result["dice"], descending=True)
        print_indices = [
            sorted_indices[idx_print] 
            for idx_print in (
                0, 1, 2, 3, 4,
                len(val_set)-1, len(val_set)-2, 
                len(val_set)-3, len(val_set)-4, 
                len(val_set)-5
            )
        ]
        avg_dice = final_result["dice"].mean().item()
        avg_iou = final_result["iou"].mean().item()
        avg_precision = final_result["precision"].mean().item()
        avg_recall = final_result["recall"].mean().item()

        print(f"\nBinary Threshold: {threshold}")
        print(f"Mean validation Dice: {avg_dice:.4f}")
        print(f"Mean validation IoU: {avg_iou:.4f}")
        print(f"Mean validation Precision: {avg_precision:.4f}")
        print(f"Mean validation Recall: {avg_recall:.4f}")
        # sorted_result = {k: v[sorted_indices] for k, v in final_result.items()}

        for idx in print_indices:

            prob_vis = final_result["probabilities"][idx].squeeze()
            img_vis = final_result["images"][idx].permute(1, 2, 0)
            mask_vis = final_result["masks"][idx].squeeze()
            pred_vis = final_result["preds"][idx].squeeze()
            
            sample_precision = final_result["precision"][idx]
            sample_dice = final_result["dice"][idx]
            sample_recall = final_result["recall"][idx]
            sample_iou = final_result["iou"][idx]

            fig, axes = plt.subplots(1, 5, figsize=(20, 6))
            fig.text(
                x=0.45, y=0.9,
                s=(
                    f"Precision: {sample_precision:.3f} | Dice: {sample_dice:.3f} |"
                    f" Recall: {sample_recall:.3f} | IoU: {sample_iou:.3f}"
                ),
                ha="center", fontsize=16,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="lightgray", alpha=0.5),
            )
            axes[0].imshow(img_vis)
            axes[0].set_title("Medical Image")
            axes[1].imshow(mask_vis.cpu(), cmap="gray")
            axes[1].set_title("Ground Truth")
            axes[2].imshow(pred_vis.cpu(), cmap="gray")
            axes[2].set_title("U-Net Prediction")

            axes[3].imshow(prob_vis, cmap="viridis", vmin=0, vmax=1)
            axes[3].set_title("Probability Heatmap")

            ground_truth = mask_vis.numpy().astype(bool)
            predicted = pred_vis.numpy().astype(bool)
            tp = predicted & ground_truth
            fp = predicted & ~ground_truth
            fn = ~predicted & ground_truth

            overlay = img_vis.numpy().copy()
            alpha = 0.45

            for region, color in [
                (tp, [0, 1, 0]),
                (fp, [1, 0, 0]),
                (fn, [1, 0.7, 0])
            ]:
                overlay[region] = (
                    (1 - alpha) * overlay[region]
                    + alpha * np.array(color)
                )

            axes[4].imshow(overlay)
            axes[4].set_title("Overlay TP, FP, FN")

            for ax in axes:
                ax.axis("off")
                
            plt.tight_layout()
            plt.savefig(VISUAL_CHECK / f"{idx}_{threshold}_prediction_example.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
