
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import PolypDataset
from models.unet import UNet
from losses import BCEDiceLoss, dice_score
import wandb

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
EPOCHS = 200
LEARNING_RATE = 1e-4
EXPERIMENT_NAME = "expD2"
EARLY_STOPPING_PATIENCE = 30
WANDB_BACKUP_INTERVAL = 5

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
MODEL_ALREADY_UNDER_TRAINING = CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_training_state.pth"

CHECKPOINT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

config = {
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "seed": SEED,
    "image_size": 256,
    "optimizer": "Adam",
    "loss": "BCE + Dice",
    "LR_Scheduler": "ReduceLROnPlateau",
    "Augmentation": "ROT, HF, VF",
    "initial_checkpoint": "unet_expD_best.pth",
    "training_type": "fine-tuning",
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "wandb_backup_interval": WANDB_BACKUP_INTERVAL
}

    
def main():
    # tell wandb to get started
    with wandb.init(project="medical-image-segmentation-unet-pytorch", name=f"unet-{EXPERIMENT_NAME}", config=config):      

        dataset_train = PolypDataset(size=256, augment=True)
        dataset_val = PolypDataset(size=256, augment=False)

        splits = torch.load(
            "checkpoints/split_indices.pt",
            weights_only=True
        )

        train_set = Subset(dataset_train, splits["train"])
        val_set = Subset(dataset_val, splits["val"])

        train_loader = DataLoader(
            train_set, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=0
        )

        val_loader = DataLoader(
            val_set, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=0
        )

        model = UNet().to(DEVICE)

        criterion = BCEDiceLoss()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LEARNING_RATE
        )

        # 4. Adaptive learning-rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=5,
            min_lr=1e-5
        )
        
        start_epoch = 0

        # Attempt cloud recovery when no local training state exists
        if not MODEL_ALREADY_UNDER_TRAINING.exists():
            try:
                cloud_artifact = wandb.run.use_artifact(
                    f"{EXPERIMENT_NAME}-training-state:latest",
                    type="checkpoint"
                )

                cloud_artifact.download(
                    root=str(CHECKPOINT_DIR)
                )

                print("Recovered checkpoint files from W&B.")

            except wandb.errors.CommError:
                print("No W&B training-state artifact was found.")

        if MODEL_ALREADY_UNDER_TRAINING.exists():
            best_model_path = (
                CHECKPOINT_DIR / f"unet_{EXPERIMENT_NAME}_best.pth"
            )

            if not best_model_path.exists():
                raise FileNotFoundError(
                    f"Best model checkpoint missing: {best_model_path}"
                )

            checkpoint = torch.load(
                MODEL_ALREADY_UNDER_TRAINING,
                map_location=DEVICE,
                weights_only=True
            )

            start_epoch = checkpoint["epoch"]
            best_dice = checkpoint["best_val_dice"]
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            model.load_state_dict(checkpoint["model_state_dict"])
            best_epoch = checkpoint["best_epoch"]
            history = checkpoint["history"]
            epochs_without_improvement = checkpoint[
                "epochs_without_improvement"
            ]

            random.setstate(checkpoint["python_rng_state"])
            torch.set_rng_state(
                checkpoint["torch_rng_state"].cpu()
            )

            if (
                DEVICE == "cuda"
                and checkpoint["cuda_rng_state"] is not None
            ):
                torch.cuda.set_rng_state_all(
                    [
                        state.cpu()
                        for state in checkpoint["cuda_rng_state"]
                    ]                
                )
            
            print(f"Resuming D2 from completed epoch {start_epoch}")

        else :
            model.load_state_dict(
                torch.load(
                    "checkpoints/unet_expD_best.pth",
                    map_location=DEVICE,
                    weights_only=True
                )
            )
            print("Starting D2 fine-tuning from Experiment D")

            model.eval()

            initial_dice_values = []

            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(DEVICE)
                    masks = masks.to(DEVICE)

                    logits = model(images)

                    initial_dice_values.extend(
                        dice_score(logits, masks).cpu().tolist()
                    )

            # Find out the existing dice score of the loaded model
            best_dice = float(np.mean(initial_dice_values))
            wandb.run.summary["initial_val_dice"] = best_dice
            scheduler.step(best_dice)
            best_epoch = 0
            epochs_without_improvement = 0
            print(f"Initial validation Dice: {best_dice:.4f}")
            history = {"train_loss": [], "val_dice": [], "learning_rate": []}
            torch.save(
                model.state_dict(),
                CHECKPOINT_DIR / f"unet_{EXPERIMENT_NAME}_best.pth"
            )

        print("Device:", DEVICE)
        print("Training images:", len(train_set))
        print("Validation images:", len(val_set))

        wandb.watch(model, criterion, log="all", log_freq=10)

        for epoch in range(start_epoch, EPOCHS):
            model.train()
            total_loss = 0.0
            total_bce = 0.0
            total_dice = 0.0

            for images, masks in tqdm(
                train_loader,
                desc=f"Epoch {epoch+1}/{EPOCHS}"
            ):

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                optimizer.zero_grad()

                logits = model(images)

                loss = criterion(logits, masks)

                bce_loss = criterion.last_bce
                dice_loss_val = criterion.last_dice

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * images.size(0)
                total_bce += bce_loss.item() * images.size(0)
                total_dice += dice_loss_val.item() * images.size(0)

            train_loss = total_loss / len(train_set)
            bce_avg = total_bce / len(train_set)
            dice_avg = total_dice / len(train_set)
        
            model.eval()
            dice_values = []

            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(DEVICE)
                    masks = masks.to(DEVICE)

                    logits = model(images)
                    dice_values.extend(
                        dice_score(logits, masks).cpu().tolist()
                    )

            val_dice = float(np.mean(dice_values))

            # Save best model BEFORE scheduler update

            epochs_without_improvement += 1
            if val_dice > best_dice:
                best_dice = val_dice
                best_epoch = epoch + 1
                epochs_without_improvement = 0
                torch.save(
                    model.state_dict(),
                    CHECKPOINT_DIR / f"unet_{EXPERIMENT_NAME}_best.pth"
                )                          

            # Adjust learning rate based on validation
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_dice)
            
            history["train_loss"].append(train_loss)
            history["val_dice"].append(val_dice)
            history["learning_rate"].append(current_lr)

            wandb.log({
                "epoch": epoch + 1,
                "train/total_loss": train_loss,
                "train/bce_loss": bce_avg,
                "train/dice_loss": dice_avg,
                "val/dice_score": val_dice,
                "val/best_dice": best_dice,
                "lr": current_lr
            })

            print(
                f"Epoch {epoch+1:02d} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val Dice: {val_dice:.4f} | "
                f"LR: {current_lr:.6f}"
            )

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_dice": best_dice,
                "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
                "python_rng_state": random.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None,
            }, MODEL_ALREADY_UNDER_TRAINING)

            if (
                (epoch + 1) % WANDB_BACKUP_INTERVAL == 0
                or epochs_without_improvement >= EARLY_STOPPING_PATIENCE
                or epoch + 1 == EPOCHS
            ):
                backup_artifact = wandb.Artifact(
                    name=f"{EXPERIMENT_NAME}-training-state",
                    type="checkpoint",
                    metadata={
                        "epoch": epoch + 1,
                        "best_val_dice": best_dice,
                        "best_epoch": best_epoch,
                    }
                )

                backup_artifact.add_file(
                    str(MODEL_ALREADY_UNDER_TRAINING)
                )

                backup_artifact.add_file(
                    str(
                        CHECKPOINT_DIR
                        / f"unet_{EXPERIMENT_NAME}_best.pth"
                    )
                )

                wandb.log_artifact(
                    backup_artifact,
                    aliases=["latest"]
                )

            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(
                    f"Early stopping at epoch {epoch + 1}. "
                    f"No validation Dice improvement for "
                    f"{EARLY_STOPPING_PATIENCE} epochs."
                )
                break

        print(f"\nExperiment {EXPERIMENT_NAME} finished")        
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation Dice: {best_dice:.4f}")

        # 7. Save results
        history_path = RESULTS_DIR / f"{EXPERIMENT_NAME}_history.npz"
        np.savez(
            history_path,
            train_loss=history["train_loss"],
            val_dice=history["val_dice"],
            learning_rate=history["learning_rate"]
        )

        artifact = wandb.Artifact(
            name=f"unet-best-model-{EXPERIMENT_NAME}",
            type="model",
            metadata={
                "best_val_dice": best_dice,
                "best_epoch": best_epoch,
                "architecture": "U-Net",
                "dataset": "Kvasir-SEG"
            }
        )
        artifact.add_file(
            str(
                CHECKPOINT_DIR
                / f"unet_{EXPERIMENT_NAME}_best.pth"
            )
        )
        artifact.add_file(str(history_path))      

        logged_artifact = wandb.log_artifact(
            backup_artifact,
            aliases=["latest"]
        )

        logged_artifact.wait()

        wandb.run.summary["best_val_dice"] = best_dice
        wandb.run.summary["best_epoch"] = best_epoch

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        axes[0].plot(history["train_loss"])
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Epoch")

        axes[1].plot(history["val_dice"])
        axes[1].set_title("Validation Dice")
        axes[1].set_xlabel("Epoch")

        axes[2].plot(history["learning_rate"])
        axes[2].set_title("Learning Rate")
        axes[2].set_xlabel("Epoch")

        for ax in axes:
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = RESULTS_DIR / f"training_curves_{EXPERIMENT_NAME}.png"
        plt.savefig(plot_path, dpi=150)
        wandb.log({
            "training_curves": wandb.Image(str(plot_path))
        })
        plt.show()


if __name__ == "__main__":
    main()
