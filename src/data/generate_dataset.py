import argparse
import json
import random
from pathlib import Path

import numpy as np
from skimage import draw, io
from tqdm import tqdm


SHAPES = ("triangle", "square", "circle")


def draw_shape(canvas: np.ndarray, name: str, x0: int, y0: int, size: int) -> None:
    if name == "triangle":
        points = np.array(
            [
                (y0 + size, x0),
                (y0, x0 + size // 2),
                (y0 + size, x0 + size),
            ]
        )
        rr, cc = draw.polygon(points[:, 0], points[:, 1], shape=canvas.shape)
    elif name == "square":
        rr, cc = draw.rectangle(start=(y0, x0), end=(y0 + size, x0 + size), shape=canvas.shape)
    else:
        rr, cc = draw.disk((y0 + size // 2, x0 + size // 2), radius=size // 2, shape=canvas.shape)
    canvas[rr, cc] = 255


def random_bbox(image_size: int) -> tuple[int, int, int]:
    size = random.randint(image_size // 5, image_size // 2)
    x0 = random.randint(0, image_size - size - 1)
    y0 = random.randint(0, image_size - size - 1)
    return x0, y0, size


def normalize_box(x0: int, y0: int, size: int, image_size: int) -> tuple[float, float, float, float]:
    x_center = (x0 + size / 2) / image_size
    y_center = (y0 + size / 2) / image_size
    wh = size / image_size
    return x_center, y_center, wh, wh


def generate_dataset(args: argparse.Namespace) -> None:
    root = Path(args.output)
    train_dir = root / "train"
    val_dir = root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    iterator = tqdm(range(args.num_images), desc="drawing") if not args.no_progress else range(args.num_images)
    split = int(args.num_images * args.train_split)

    for idx in iterator:
        canvas = np.zeros((args.image_size, args.image_size), dtype=np.uint8)
        shape_name = random.choice(SHAPES)
        x0, y0, size = random_bbox(args.image_size)
        draw_shape(canvas, shape_name, x0, y0, size)
        canvas = np.clip(canvas.astype(np.float32) + np.random.normal(0, args.noise_std, canvas.shape), 0, 255).astype(
            np.uint8
        )

        target_dir = train_dir if idx < split else val_dir
        img_dir = target_dir / "images"
        lbl_dir = target_dir / "labels"
        img_dir.mkdir(exist_ok=True, parents=True)
        lbl_dir.mkdir(exist_ok=True, parents=True)

        img_path = img_dir / f"{idx:05d}.png"
        lbl_path = lbl_dir / f"{idx:05d}.txt"
        io.imsave(img_path.as_posix(), canvas)

        x, y, w, h = normalize_box(x0, y0, size, args.image_size)
        lbl_path.write_text(f"{x:.4f} {y:.4f} {w:.4f} {h:.4f}\n", encoding="utf-8")

    meta = {
        "num_images": args.num_images,
        "image_size": args.image_size,
        "shapes": SHAPES,
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="datasets/generated")
    parser.add_argument("--num-images", type=int, default=1000)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--noise-std", type=float, default=5.0)
    parser.add_argument("--train-split", type=float, default=0.8)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    generate_dataset(parse_args())
