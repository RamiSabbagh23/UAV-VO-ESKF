#!/usr/bin/env python3
"""Evaluate a trained VO checkpoint in the paper's up-to-scale setting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vonet.config.config_manager import ConfigManager
from vonet.models import ModifiedResNet50PoseNet, PWCMatchingNet, TartanVOModel
from vonet.training.data import VOPairDataset
from vonet.utils.logging_utils import setup_logging
from vonet.utils.math_utils import ate_rmse_up_to_scale, poses_from_rel_motions


def _resolve_device(device_cfg: str) -> torch.device:
    mode = str(device_cfg).strip().lower()
    if mode in {"auto", ""}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device but CUDA is not available")
        return torch.device("cuda")
    if mode == "cpu":
        return torch.device("cpu")
    return torch.device(mode)


def _default_checkpoint(training_output_dir: Path) -> Path:
    packaged = PROJECT_ROOT / "checkpoints" / "joint_stage2.pt"
    if packaged.exists():
        return packaged
    ckpt_dir = training_output_dir / "checkpoints"
    joint = ckpt_dir / "joint_stage2.pt"
    stage1 = ckpt_dir / "pose_stage1.pt"
    if joint.exists():
        return joint
    if stage1.exists():
        return stage1
    raise FileNotFoundError(f"No checkpoint found in {ckpt_dir} (expected joint_stage2.pt or pose_stage1.pt)")


def _load_model_checkpoint(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> dict:
    # Load on the active runtime device instead of hard-coding CUDA.
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        meta = {
            "stage": ckpt.get("stage", ""),
            "step": int(ckpt.get("step", 0)),
            "flow_norm": float(ckpt.get("flow_norm", 20.0)),
        }
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
        meta = {"stage": "", "step": 0, "flow_norm": 20.0}
    elif isinstance(ckpt, dict):
        state = ckpt
        meta = {"stage": "", "step": 0, "flow_norm": 20.0}
    else:
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

    try:
        model.load_state_dict(state, strict=True)
        return meta
    except RuntimeError:
        # Handle DataParallel prefixes when needed.
        stripped = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(stripped, strict=True)
        return meta


def _evaluate(
    model: TartanVOModel,
    dataset: VOPairDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict:
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=max(0, int(num_workers)),
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model.eval()
    by_episode: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}

    with torch.no_grad():
        for batch in loader:
            image0 = batch["image0"].to(device, non_blocking=True)
            image1 = batch["image1"].to(device, non_blocking=True)
            intrinsics = batch["intrinsics"].to(device, non_blocking=True)
            rel_pose_gt = batch["rel_pose"].detach().cpu().numpy()

            _, rel_pose_pred = model(image0, image1, intrinsics)
            rel_pose_pred = rel_pose_pred.detach().cpu().numpy()

            frame0 = batch["frame0"].detach().cpu().numpy()
            episodes = batch["episode"]

            for i in range(rel_pose_pred.shape[0]):
                ep = str(episodes[i])
                by_episode.setdefault(ep, []).append(
                    (
                        int(frame0[i]),
                        rel_pose_pred[i].astype(np.float64),
                        rel_pose_gt[i].astype(np.float64),
                    )
                )

    ate_values = []
    dir_errors_deg_all = []
    rot_errors_deg_all = []
    per_episode = {}

    for ep, items in by_episode.items():
        if len(items) < 2:
            continue
        items_sorted = sorted(items, key=lambda x: x[0])
        pred_rel = np.stack([x[1] for x in items_sorted], axis=0)
        gt_rel = np.stack([x[2] for x in items_sorted], axis=0)

        gt_traj = poses_from_rel_motions(gt_rel)
        pred_traj = poses_from_rel_motions(pred_rel)
        ate = ate_rmse_up_to_scale(gt_traj, pred_traj)
        ate_values.append(float(ate["ate_rmse"]))

        pred_t = pred_rel[:, :3]
        gt_t = gt_rel[:, :3]
        pred_t_n = pred_t / np.clip(
            np.linalg.norm(pred_t, axis=1, keepdims=True),
            a_min=1e-6,
            a_max=None,
        )
        gt_t_n = gt_t / np.clip(
            np.linalg.norm(gt_t, axis=1, keepdims=True),
            a_min=1e-6,
            a_max=None,
        )
        cos_val = np.clip(np.sum(pred_t_n * gt_t_n, axis=1), -1.0, 1.0)
        dir_deg = np.degrees(np.arccos(cos_val))
        dir_errors_deg_all.extend(dir_deg.tolist())
        dir_mean = float(np.mean(dir_deg))
        dir_count = int(dir_deg.shape[0])

        rot_deg = np.degrees(np.linalg.norm(pred_rel[:, 3:] - gt_rel[:, 3:], axis=1))
        rot_errors_deg_all.extend(rot_deg.tolist())

        per_episode[ep] = {
            "num_pairs": int(len(items_sorted)),
            "num_direction_pairs": dir_count,
            "ate_rmse": float(ate["ate_rmse"]),
            "scale": float(ate["scale"]),
            "mean_translation_direction_error_deg": dir_mean,
            "mean_rotation_error_deg": float(np.mean(rot_deg)),
        }

    return {
        "num_episodes": int(len(per_episode)),
        "num_direction_pairs_total": int(len(dir_errors_deg_all)),
        "mean_ate_rmse": float(np.mean(ate_values)) if ate_values else float("nan"),
        "median_ate_rmse": float(np.median(ate_values)) if ate_values else float("nan"),
        "mean_translation_direction_error_deg": float(np.mean(dir_errors_deg_all))
        if dir_errors_deg_all
        else float("nan"),
        "mean_rotation_error_deg": float(np.mean(rot_errors_deg_all)) if rot_errors_deg_all else float("nan"),
        "per_episode": per_episode,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate VO model checkpoint with up-to-scale metrics")
    parser.add_argument("--config", type=Path, default=Path("configs/training_model.yaml"))
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val"],
        help="Which processed split manifest to evaluate.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to checkpoint (.pt/.pth). If omitted, auto-detect from training.output_dir/checkpoints.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Override manifest CSV path. Defaults to dataset.{split}_manifest from config.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override evaluation batch size.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path.")
    args = parser.parse_args()

    config = ConfigManager(args.config)
    output_dir = Path(config.get("training.output_dir", "outputs/training/tartanvo"))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(config.get("logging.log_file", str(output_dir / "train.log")))
    logger = setup_logging(level=str(config.get("logging.level", "INFO")), log_file=log_path)

    manifest = args.manifest
    if manifest is None:
        manifest_key = f"dataset.{args.split}_manifest"
        manifest = Path(config.get(manifest_key, ""))
    if not manifest or not manifest.exists():
        logger.error(f"Manifest not found: {manifest}")
        return 1

    image_h = int(config.get("dataset.image_height", 144))
    image_w = int(config.get("dataset.image_width", 256))
    dataset = VOPairDataset(
        manifest_csv=manifest,
        image_height=image_h,
        image_width=image_w,
        apply_rcr_augmentation=False,
        rcr_max_scale=float(config.get("augmentation.rcr.max_scale", 2.5)),
    )
    if len(dataset) == 0:
        logger.error(f"Empty dataset from manifest: {manifest}")
        return 1

    device = _resolve_device(str(config.get("training.device", "auto")))
    logger.info(f"Evaluation split={args.split} samples={len(dataset)} device={device}")

    model = TartanVOModel(
        matching_net=PWCMatchingNet(
            max_displacement=int(config.get("model.pwc.max_displacement", 4)),
            flow_norm=float(config.get("model.flow_norm", 20.0)),
        ),
        pose_net=ModifiedResNet50PoseNet(input_channels=4),
    ).to(device)

    checkpoint_path = args.checkpoint if args.checkpoint is not None else _default_checkpoint(output_dir)
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        return 1
    ckpt_meta = _load_model_checkpoint(model, checkpoint_path, device=device)
    logger.info(
        f"Loaded checkpoint={checkpoint_path} stage={ckpt_meta.get('stage','')} step={ckpt_meta.get('step',0)}"
    )

    results = _evaluate(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=int(args.batch_size) if args.batch_size is not None else int(config.get("evaluation.batch_size", 8)),
        num_workers=int(config.get("training.num_workers", 0)),
    )

    out_path = args.output
    if out_path is None:
        out_path = output_dir / "metrics" / f"{args.split}_up_to_scale_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": str(args.config.resolve()),
        "split": str(args.split),
        "manifest": str(manifest.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "image_height": int(image_h),
        "image_width": int(image_w),
        "checkpoint_meta": ckpt_meta,
        "results": results,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    logger.info(
        f"Eval done | episodes={results['num_episodes']} "
        f"mean_ate_rmse={results['mean_ate_rmse']:.6f} "
        f"mean_dir_err_deg={results['mean_translation_direction_error_deg']:.6f} "
        f"mean_rot_err_deg={results['mean_rotation_error_deg']:.6f}"
    )
    logger.info(f"Saved evaluation report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
