import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import ShapesYoloDataset
from src.models.yolo import TinyYolo
from src.utils.losses import yolo_loss


def make_loaders(root: Path, grid: int, batch: int, workers: int) -> tuple[DataLoader, DataLoader]:
    train_ds = ShapesYoloDataset(root / "train", grid_size=grid, augment=True)
    val_ds = ShapesYoloDataset(root / "val", grid_size=grid, augment=False)
    return (
        DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers),
        DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=workers),
    )


def run_epoch(model, loader, device, optimizer=None):
    train_mode = optimizer is not None
    model.train(train_mode)
    total = 0.0
    iterator = tqdm(loader, leave=False)
    for images, targets in iterator:
        images = images.to(device)
        targets = targets.to(device)
        predictions = model(images)
        loss, _ = yolo_loss(predictions, targets)
        if train_mode:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += loss.item()
        iterator.set_description(f"{'train' if train_mode else 'val'} {loss.item():.4f}")
    return total / max(1, len(loader))


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(args.dataset_path, args.grid_size, args.batch_size, args.num_workers)

    model = TinyYolo(grid_size=args.grid_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = float("inf")
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        print(f"train={train_loss:.4f} | val={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, args.checkpoint_path)
            print(f"Saved checkpoint -> {args.checkpoint_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=Path, default=Path("datasets/generated"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grid-size", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint-path", type=Path, default=Path("artifacts/tiny_yolo_shapes.pth"))
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
