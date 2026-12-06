"""
Usage:
    python3 -m homework.train_planner --model_name mlp_planner
    python3 -m homework.train_planner --model_name transformer_planner
    python3 -m homework.train_planner --model_name cnn_planner
"""

import argparse

import numpy as np
import torch

from .datasets.road_dataset import load_data
from .metrics import PlannerMetric
from .models import load_model, save_model


def masked_l1_loss(preds, labels, mask):
    # preds/labels: (b, n, 2), mask: (b, n)
    err = (preds - labels).abs() * mask[..., None]
    return err.sum() / (mask.sum() * 2).clamp(min=1)


def run_model(model, batch, model_name, device):
    if model_name == "cnn_planner":
        return model(image=batch["image"].to(device))
    return model(
        track_left=batch["track_left"].to(device),
        track_right=batch["track_right"].to(device),
    )


def train(
    model_name: str = "mlp_planner",
    num_epoch: int = 40,
    lr: float = 1e-3,
    batch_size: int = 128,
    seed: int = 2024,
    num_workers: int = 2,
    **kwargs,
):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    # MLP/Transformer only need lane boundaries; CNN needs images
    pipeline = "default" if model_name == "cnn_planner" else "state_only"

    train_data = load_data(
        "drive_data/train",
        transform_pipeline=pipeline,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    val_data = load_data(
        "drive_data/val",
        transform_pipeline=pipeline,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model = load_model(model_name, **kwargs).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epoch)

    metric = PlannerMetric()
    best_val = float("inf")

    for epoch in range(num_epoch):
        # ---- train ----
        model.train()
        train_losses = []
        for batch in train_data:
            labels = batch["waypoints"].to(device)
            mask = batch["waypoints_mask"].to(device)

            preds = run_model(model, batch, model_name, device)
            loss = masked_l1_loss(preds, labels, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        # ---- validate ----
        model.eval()
        metric.reset()
        with torch.inference_mode():
            for batch in val_data:
                labels = batch["waypoints"].to(device)
                mask = batch["waypoints_mask"].to(device)
                preds = run_model(model, batch, model_name, device)
                metric.add(preds, labels, mask)

        results = metric.compute()
        print(
            f"Epoch {epoch + 1:3d}/{num_epoch} | "
            f"train_loss={np.mean(train_losses):.4f} | "
            f"long_err={results['longitudinal_error']:.4f} | "
            f"lat_err={results['lateral_error']:.4f}"
        )

        # keep the best model by total L1 error
        if results["l1_error"] < best_val:
            best_val = results["l1_error"]
            save_model(model)
            print(f"  -> saved (best l1={best_val:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="mlp_planner")
    parser.add_argument("--num_epoch", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--num_workers", type=int, default=2)

    train(**vars(parser.parse_args()))