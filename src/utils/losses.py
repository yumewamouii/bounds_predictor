from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def yolo_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    lambda_coord: float = 5.0,
    lambda_noobj: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pred_xy = torch.sigmoid(predictions[..., 0:2])
    pred_wh = torch.sigmoid(predictions[..., 2:4])
    pred_obj = torch.sigmoid(predictions[..., 4])

    target_xy = targets[..., 0:2]
    target_wh = targets[..., 2:4]
    target_obj = targets[..., 4]

    obj_mask = target_obj > 0.5
    noobj_mask = ~obj_mask

    def safe_mse(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        if pred.numel() == 0 or tgt.numel() == 0:
            return torch.tensor(0.0, device=predictions.device, dtype=predictions.dtype)
        return F.mse_loss(pred, tgt)

    coord_loss = safe_mse(pred_xy[obj_mask], target_xy[obj_mask])
    size_loss = safe_mse(pred_wh[obj_mask], target_wh[obj_mask])
    obj_loss = safe_mse(pred_obj[obj_mask], target_obj[obj_mask])
    noobj_loss = safe_mse(pred_obj[noobj_mask], target_obj[noobj_mask])

    total_loss = (
        lambda_coord * (coord_loss + size_loss)
        + obj_loss
        + lambda_noobj * noobj_loss
    )

    metrics = {
        "coord": coord_loss.item(),
        "size": size_loss.item(),
        "obj": obj_loss.item(),
        "noobj": noobj_loss.item(),
        "total": total_loss.item(),
    }
    return total_loss, metrics
