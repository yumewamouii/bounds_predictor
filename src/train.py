import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from skimage import io
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.models.bboxnn import BBoxNN


def load_split(split_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    images = []
    boxes = []
    for img_path in sorted((split_dir / "images").glob("*.png")):
        lbl_path = split_dir / "labels" / img_path.name.replace(".png", ".txt")
        img = io.imread(img_path.as_posix()).astype(np.float32)
        if img.ndim == 3:
            img = img.mean(axis=2)
        img = torch.from_numpy(img).unsqueeze(0) / 255.0
        bbox = torch.tensor([float(v) for v in lbl_path.read_text().strip().split()], dtype=torch.float32)
        images.append(img)
        boxes.append(bbox)
    return torch.stack(images), torch.stack(boxes)


def make_loader(split_dir: Path, batch_size: int, shuffle: bool) -> DataLoader:
    imgs, boxes = load_split(split_dir)
    dataset = TensorDataset(imgs, boxes)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def run_epoch(model, loader, device, optimizer=None):
    criterion = nn.MSELoss()
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    iterator = tqdm(loader, leave=False)
    for images, targets in iterator:
        images = images.to(device)
        targets = targets.to(device)
        preds = model(images)
        loss = criterion(preds, targets)
        if train_mode:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item()
        iterator.set_description(f"{'train' if train_mode else 'val'} {loss.item():.4f}")
    return total_loss / max(1, len(loader))


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(args.dataset_path / "train", args.batch_size, shuffle=True)
    val_loader = make_loader(args.dataset_path / "val", args.batch_size, shuffle=False)

    model = BBoxNN(input_size=args.image_size).to(device)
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
    parser = argparse.ArgumentParser(description="Train bbox regressor on synthetic shapes.")
    parser.add_argument("--dataset-path", type=Path, default=Path("datasets/generated"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=128, help="Input resolution used during dataset generation.")
    parser.add_argument("--checkpoint-path", type=Path, default=Path("artifacts/bbox_regressor.pth"))
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
