from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from skimage import io
from torch.utils.data import Dataset


class ShapesYoloDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        grid_size: int = 7,
        augment: bool = False,
    ) -> None:
        self.root = Path(root_dir)
        self.grid_size = grid_size
        self.augment = augment
        self.image_paths = sorted((self.root / "images").glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        lbl_path = (self.root / "labels" / img_path.name.replace(".png", ".txt"))
        bbox = self._load_label(lbl_path)

        image = io.imread(img_path.as_posix()).astype(np.float32)
        if image.ndim == 2:
            image = image[None, ...]
        else:
            image = image.mean(axis=2, keepdims=True)

        image /= 255.0
        bbox = list(bbox)
        if self.augment:
            image, bbox = self._apply_augmentations(image, bbox)

        target = self._build_target_tensor(bbox)
        image_tensor = torch.from_numpy(image).float()
        target_tensor = torch.from_numpy(target).float()
        return image_tensor, target_tensor

    def _load_label(self, label_path: Path) -> Tuple[float, float, float, float]:
        content = label_path.read_text(encoding="utf-8").strip().split()
        if len(content) != 4:
            raise ValueError(f"Label file {label_path} has unexpected format.")
        return tuple(float(v) for v in content)

    def _build_target_tensor(self, bbox: List[float]) -> np.ndarray:
        target = np.zeros((self.grid_size, self.grid_size, 5), dtype=np.float32)
        x_center, y_center, width, height = bbox
        cell_x = x_center * self.grid_size
        cell_y = y_center * self.grid_size
        cell_i = min(self.grid_size - 1, int(cell_x))
        cell_j = min(self.grid_size - 1, int(cell_y))

        target[cell_j, cell_i, 0] = cell_x - cell_i
        target[cell_j, cell_i, 1] = cell_y - cell_j
        target[cell_j, cell_i, 2] = width
        target[cell_j, cell_i, 3] = height
        target[cell_j, cell_i, 4] = 1.0
        return target

    def _apply_augmentations(
        self,
        image: np.ndarray,
        bbox: List[float],
    ) -> Tuple[np.ndarray, List[float]]:
        x_center, y_center, width, height = bbox
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=2)
            x_center = 1.0 - x_center
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=1)
            y_center = 1.0 - y_center

        noise = np.random.normal(0, 0.01, size=image.shape)
        image = np.clip(image + noise, 0.0, 1.0)
        return image, [x_center, y_center, width, height]
