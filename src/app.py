from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from src.models.yolo import TinyYolo


@dataclass
class Prediction:
    x_center: float
    y_center: float
    width: float
    height: float
    score: float


class DrawingApp:
    def __init__(self, checkpoint: Path, grid_size: int, image_size: int, canvas: int, brush: int, device: torch.device):
        self.canvas_size = canvas
        self.image_size = image_size
        self.brush = brush
        self.canvas = np.zeros((canvas, canvas, 3), dtype=np.uint8)
        self.drawing = False
        self.device = device

        checkpoint_data = torch.load(checkpoint, map_location=device)
        self.model = TinyYolo(grid_size=grid_size).to(device)
        self.model.load_state_dict(checkpoint_data["model_state"])
        self.model.eval()

        cv2.namedWindow("draw")
        cv2.setMouseCallback("draw", self._on_mouse)

    def _on_mouse(self, event: int, x: int, y: int, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
        if self.drawing and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN):
            cv2.circle(self.canvas, (x, y), self.brush, (255, 255, 255), -1)

    def _prepare(self) -> torch.Tensor:
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (self.image_size, self.image_size))
        tensor = torch.from_numpy(gray).float().unsqueeze(0).unsqueeze(0) / 255.0
        return tensor.to(self.device)

    def _decode(self, output: torch.Tensor) -> Optional[Prediction]:
        grid = output.shape[1]
        pred = output[0]
        obj = torch.sigmoid(pred[..., 4])
        score, idx = torch.max(obj.view(-1), dim=0)
        if score.item() < 0.15:
            return None
        cell_y = (idx // grid).item()
        cell_x = (idx % grid).item()
        cell = pred[cell_y, cell_x]
        x = (cell_x + torch.sigmoid(cell[0]).item()) / grid
        y = (cell_y + torch.sigmoid(cell[1]).item()) / grid
        w = torch.sigmoid(cell[2]).item()
        h = torch.sigmoid(cell[3]).item()
        return Prediction(x, y, w, h, score.item())

    def _draw_prediction(self, frame: np.ndarray, pred: Prediction) -> None:
        cx = pred.x_center * self.canvas_size
        cy = pred.y_center * self.canvas_size
        half_w = max(self.canvas_size * 0.02, pred.width * self.canvas_size / 2)
        half_h = max(self.canvas_size * 0.02, pred.height * self.canvas_size / 2)
        x1 = int(max(0, cx - half_w))
        y1 = int(max(0, cy - half_h))
        x2 = int(min(self.canvas_size - 1, cx + half_w))
        y2 = int(min(self.canvas_size - 1, cy + half_h))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{pred.score:.2f}", (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    def loop(self) -> None:
        while True:
            frame = self.canvas.copy()
            with torch.no_grad():
                pred = self._decode(self.model(self._prepare()))
            if pred:
                self._draw_prediction(frame, pred)
            cv2.putText(frame, "LMB draw | C clear | Q quit", (10, self.canvas_size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow("draw", frame)
            key = cv2.waitKey(16) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                self.canvas[:] = 0
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = DrawingApp(
        checkpoint=Path("artifacts/tiny_yolo_shapes.pth"),
        grid_size=7,
        image_size=128,
        canvas=512,
        brush=8,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    app.loop()
