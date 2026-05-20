"""Loss functions for up-to-scale monocular VO training."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def downsample_flow(
    flow: torch.Tensor,
    target_h: int,
    target_w: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """
    Resize flow to target resolution and scale displacement magnitudes accordingly.
    """
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(f"Expected flow tensor [B,2,H,W], got {tuple(flow.shape)}")

    src_h, src_w = int(flow.shape[-2]), int(flow.shape[-1])
    if src_h == target_h and src_w == target_w:
        return flow

    sx = float(target_w) / float(max(src_w, 1))
    sy = float(target_h) / float(max(src_h, 1))

    out = F.interpolate(flow, size=(target_h, target_w), mode=mode, align_corners=False)
    out = out.clone()
    out[:, 0, :, :] *= sx
    out[:, 1, :, :] *= sy
    return out


def up_to_scale_pose_loss(
    pose_pred: torch.Tensor,
    pose_gt: torch.Tensor,
    trans_weight: float = 1.0,
    rot_weight: float = 1.0,
    trans_min_norm_m: float = 0.0,
    trans_scale_weight: float = 0.0,
    trans_scale_huber_beta_m: float = 0.05,
    trans_dir_loss_type: str = "l2",
    trans_dir_huber_beta: float = 0.10,
    rot_loss_type: str = "l2",
    rot_huber_beta_rad: float = 0.03,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Paper-consistent pose loss (Eq. 3):
      || T_hat/||T_hat|| - T/||T|| || + || R_hat - R ||
    """
    if pose_pred.shape != pose_gt.shape or pose_pred.shape[-1] != 6:
        raise ValueError(f"Expected pose tensors of shape [B,6], got {pose_pred.shape} and {pose_gt.shape}")

    t_pred = pose_pred[:, :3]
    r_pred = pose_pred[:, 3:]
    t_gt = pose_gt[:, :3]
    r_gt = pose_gt[:, 3:]

    gt_norm = torch.linalg.norm(t_gt, dim=1)
    if float(trans_min_norm_m) > 0.0:
        valid_mask = gt_norm > float(trans_min_norm_m)
    else:
        valid_mask = torch.ones_like(gt_norm, dtype=torch.bool)

    trans_dir_loss_type = str(trans_dir_loss_type).strip().lower()
    if trans_dir_loss_type not in {"l2", "smooth_l1"}:
        raise ValueError(f"Unsupported trans_dir_loss_type: {trans_dir_loss_type}")
    rot_loss_type = str(rot_loss_type).strip().lower()
    if rot_loss_type not in {"l2", "smooth_l1"}:
        raise ValueError(f"Unsupported rot_loss_type: {rot_loss_type}")

    if torch.any(valid_mask):
        t_pred_v = t_pred[valid_mask]
        t_gt_v = t_gt[valid_mask]
        t_pred_v_norm = torch.clamp(torch.linalg.norm(t_pred_v, dim=1, keepdim=True), min=eps)
        t_gt_v_norm = torch.clamp(torch.linalg.norm(t_gt_v, dim=1, keepdim=True), min=eps)
        t_pred_n = t_pred_v / t_pred_v_norm
        t_gt_n = t_gt_v / t_gt_v_norm

        if trans_dir_loss_type == "smooth_l1":
            trans_dir_loss = F.smooth_l1_loss(
                t_pred_n,
                t_gt_n,
                beta=max(float(trans_dir_huber_beta), float(eps)),
                reduction="mean",
            )
        else:
            trans_dir_loss = torch.linalg.norm(t_pred_n - t_gt_n, dim=1).mean()

        trans_scale_loss = F.smooth_l1_loss(
            t_pred_v_norm.squeeze(1),
            t_gt_v_norm.squeeze(1),
            beta=max(float(eps), float(trans_scale_huber_beta_m)),
            reduction="mean",
        )
    else:
        trans_dir_loss = torch.zeros((), dtype=pose_pred.dtype, device=pose_pred.device)
        trans_scale_loss = torch.zeros((), dtype=pose_pred.dtype, device=pose_pred.device)

    trans_loss = trans_dir_loss + float(trans_scale_weight) * trans_scale_loss
    if rot_loss_type == "smooth_l1":
        rot_loss = F.smooth_l1_loss(
            r_pred,
            r_gt,
            beta=max(float(rot_huber_beta_rad), float(eps)),
            reduction="mean",
        )
    else:
        rot_loss = torch.linalg.norm(r_pred - r_gt, dim=1).mean()
    total = float(trans_weight) * trans_loss + float(rot_weight) * rot_loss
    return total, {
        "pose_total": total.detach(),
        "pose_trans": trans_loss.detach(),
        "pose_trans_dir": trans_dir_loss.detach(),
        "pose_trans_scale": trans_scale_loss.detach(),
        "pose_rot": rot_loss.detach(),
    }


def flow_l1_loss(flow_pred: torch.Tensor, flow_gt: torch.Tensor) -> torch.Tensor:
    """Dense optical-flow L1 loss."""
    return torch.mean(torch.abs(flow_pred - flow_gt))


def flow_reconstruction_loss(
    flow_pred: torch.Tensor,
    flow_gt: torch.Tensor,
    loss_type: str = "l1",
    charbonnier_eps: float = 1e-3,
    huber_beta: float = 0.02,
) -> torch.Tensor:
    """Flow loss with configurable robust forms."""
    loss_mode = str(loss_type).strip().lower()
    if loss_mode == "l1":
        return flow_l1_loss(flow_pred, flow_gt)
    if loss_mode == "charbonnier":
        diff = flow_pred - flow_gt
        eps2 = float(charbonnier_eps) ** 2
        return torch.mean(torch.sqrt(diff * diff + eps2))
    if loss_mode == "smooth_l1":
        return F.smooth_l1_loss(
            flow_pred,
            flow_gt,
            beta=max(float(huber_beta), 1e-6),
            reduction="mean",
        )
    raise ValueError(f"Unsupported flow loss_type: {loss_type}")
