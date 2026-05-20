#!/usr/bin/env python3
"""Two-stage TartanVO training script."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vonet.config.config_manager import ConfigManager
from vonet.models import ModifiedResNet50PoseNet, PWCMatchingNet, TartanVOModel
from vonet.training.data import VOPairDataset
from vonet.training.pipeline import StageConfig, TwoStageTrainer
from vonet.utils.logging_utils import setup_logging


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


def _build_stage_config(cfg: ConfigManager, key: str, default_name: str) -> StageConfig:
    base = f"training.{key}"
    return StageConfig(
        name=str(cfg.get(f"{base}.name", default_name)),
        max_steps=int(cfg.get(f"{base}.max_steps", 0)),
        batch_size=int(cfg.get(f"{base}.batch_size", 1)),
        learning_rate=float(cfg.get(f"{base}.learning_rate", 1e-4)),
        weight_decay=float(cfg.get(f"{base}.weight_decay", 0.0)),
        lr_decay_gamma=float(cfg.get(f"{base}.lr_decay_gamma", 0.2)),
        log_every=int(cfg.get(f"{base}.log_every", 100)),
        save_every=int(cfg.get(f"{base}.save_every", 0)),
    )


def _load_model_init_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> dict:
    """Load model weights from a prior training checkpoint for warm-start."""
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    meta = {"stage": "", "step": 0}
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        meta["stage"] = str(ckpt.get("stage", ""))
        meta["step"] = int(ckpt.get("step", 0))
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        stripped = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(stripped, strict=True)
    return meta


def _load_training_resume_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[dict, dict]:
    """Load a training checkpoint for resume (model + optional optimizer/scheduler state)."""
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        stripped = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(stripped, strict=True)

    payload = dict(ckpt) if isinstance(ckpt, dict) else {"model": state}
    payload["_path"] = str(checkpoint_path.resolve())
    meta = {
        "stage": str(payload.get("stage", "")),
        "step": int(payload.get("step", 0)),
        "has_optimizer": isinstance(payload.get("optimizer"), dict),
        "has_scheduler": isinstance(payload.get("scheduler"), dict),
    }
    return meta, payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Train TartanVO model with paper-consistent two-stage pipeline")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "training_model.yaml")
    args = parser.parse_args()

    config = ConfigManager(args.config)
    output_dir = Path(config.get("training.output_dir", "outputs/training/tartanvo"))
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(
        level=str(config.get("logging.level", "INFO")),
        log_file=Path(config.get("logging.log_file", str(output_dir / "train.log"))),
    )
    logger.info(f"Loaded training config: {args.config}")

    train_manifest = Path(config.get("dataset.train_manifest", "outputs/datasets/processed/train/pairs.csv"))
    val_manifest = Path(config.get("dataset.val_manifest", "outputs/datasets/processed/val/pairs.csv"))
    if not train_manifest.exists() or not val_manifest.exists():
        logger.error(
            "Missing processed manifests. Expected:\n"
            f"  train: {train_manifest}\n"
            f"  val:   {val_manifest}"
        )
        return 1

    image_h = int(config.get("dataset.image_height", 144))
    image_w = int(config.get("dataset.image_width", 256))

    rcr_enabled = bool(config.get("augmentation.rcr.enabled", True))
    rcr_max_scale = float(config.get("augmentation.rcr.max_scale", 2.5))

    train_dataset = VOPairDataset(
        manifest_csv=train_manifest,
        image_height=image_h,
        image_width=image_w,
        apply_rcr_augmentation=rcr_enabled,
        rcr_max_scale=rcr_max_scale,
    )
    val_dataset = VOPairDataset(
        manifest_csv=val_manifest,
        image_height=image_h,
        image_width=image_w,
        apply_rcr_augmentation=False,
        rcr_max_scale=rcr_max_scale,
    )
    logger.info(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        logger.error("Empty train/val dataset after preprocessing. Check processed manifests.")
        return 1

    device = _resolve_device(str(config.get("training.device", "auto")))
    logger.info(f"Using device: {device}")

    pwc = PWCMatchingNet(
        max_displacement=int(config.get("model.pwc.max_displacement", 4)),
        flow_norm=float(config.get("model.flow_norm", 20.0)),
    )
    pwc_ckpt = str(config.get("model.pwc.pretrained_checkpoint", "")).strip()
    require_pwc_pretrained = bool(config.get("model.pwc.require_pretrained", True))
    if pwc_ckpt:
        pwc.load_pretrained(pwc_ckpt)
        logger.info(f"Loaded pretrained PWC-Net: {pwc_ckpt}")
    elif require_pwc_pretrained:
        logger.error(
            "model.pwc.require_pretrained is true but model.pwc.pretrained_checkpoint is empty. "
            "Paper-consistent stage-2 requires a pretrained PWC-Net initialization."
        )
        return 1
    else:
        logger.warning("Proceeding without pretrained PWC-Net weights.")

    pose_net = ModifiedResNet50PoseNet(input_channels=4)
    model = TartanVOModel(matching_net=pwc, pose_net=pose_net)
    resume_enabled = bool(config.get("training.resume", False))
    resume_ckpt = str(config.get("training.resume_checkpoint", "")).strip()
    resume_meta: dict = {}
    resume_state: dict | None = None

    init_ckpt = str(config.get("training.init_checkpoint", "")).strip()
    init_meta = {}
    if resume_enabled:
        if not resume_ckpt:
            logger.error("training.resume is true but training.resume_checkpoint is empty")
            return 1
        resume_path = Path(resume_ckpt)
        if not resume_path.exists():
            logger.error(f"training.resume_checkpoint not found: {resume_path}")
            return 1
        resume_meta, resume_state = _load_training_resume_checkpoint(model, resume_path, device=device)
        logger.info(
            "Loaded resume checkpoint: "
            f"{resume_path} (stage={resume_meta.get('stage','')}, step={resume_meta.get('step',0)}, "
            f"optimizer={resume_meta.get('has_optimizer', False)}, scheduler={resume_meta.get('has_scheduler', False)})"
        )
        if init_ckpt:
            logger.warning("Ignoring training.init_checkpoint because training.resume is enabled.")
    elif init_ckpt:
        init_path = Path(init_ckpt)
        if not init_path.exists():
            logger.error(f"training.init_checkpoint not found: {init_path}")
            return 1
        init_meta = _load_model_init_checkpoint(model, init_path, device=device)
        logger.info(
            "Loaded initialization checkpoint: "
            f"{init_path} (stage={init_meta.get('stage', '')}, step={init_meta.get('step', 0)})"
        )

    trainer = TwoStageTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir=output_dir,
        device=device,
        flow_norm=float(config.get("model.flow_norm", 20.0)),
        flow_loss_weight=float(config.get("training.flow_loss_weight", 1.0)),
        flow_loss_type=str(config.get("training.flow_loss_type", "l1")),
        flow_charbonnier_eps=float(config.get("training.flow_charbonnier_eps", 1e-3)),
        flow_huber_beta=float(config.get("training.flow_huber_beta", 0.02)),
        pose_trans_weight=float(config.get("training.pose_trans_weight", 1.0)),
        pose_rot_weight=float(config.get("training.pose_rot_weight", 1.0)),
        pose_trans_min_norm_m=float(config.get("training.pose_trans_min_norm_m", 0.0)),
        pose_trans_scale_weight=float(config.get("training.pose_trans_scale_weight", 0.0)),
        pose_trans_scale_huber_beta_m=float(config.get("training.pose_trans_scale_huber_beta_m", 0.05)),
        pose_trans_dir_loss_type=str(config.get("training.pose_trans_dir_loss_type", "l2")),
        pose_trans_dir_huber_beta=float(config.get("training.pose_trans_dir_huber_beta", 0.10)),
        pose_rot_loss_type=str(config.get("training.pose_rot_loss_type", "l2")),
        pose_rot_huber_beta_rad=float(config.get("training.pose_rot_huber_beta_rad", 0.03)),
        grad_clip_norm=float(config.get("training.grad_clip_norm", 0.0)),
        num_workers=int(config.get("training.num_workers", 0)),
    )

    stage1_cfg = _build_stage_config(config, "stage1", "stage1_pose_pretrain")
    stage2_cfg = _build_stage_config(config, "stage2", "stage2_joint_train")

    summary = {
        "config": str(args.config.resolve()),
        "train_manifest": str(train_manifest.resolve()),
        "val_manifest": str(val_manifest.resolve()),
        "image_height": image_h,
        "image_width": image_w,
        "rcr_enabled": rcr_enabled,
        "rcr_max_scale": rcr_max_scale,
        "device": str(device),
        "flow_loss_weight": float(config.get("training.flow_loss_weight", 1.0)),
        "flow_loss_type": str(config.get("training.flow_loss_type", "l1")),
        "flow_charbonnier_eps": float(config.get("training.flow_charbonnier_eps", 1e-3)),
        "flow_huber_beta": float(config.get("training.flow_huber_beta", 0.02)),
        "pose_trans_weight": float(config.get("training.pose_trans_weight", 1.0)),
        "pose_rot_weight": float(config.get("training.pose_rot_weight", 1.0)),
        "pose_trans_min_norm_m": float(config.get("training.pose_trans_min_norm_m", 0.0)),
        "pose_trans_scale_weight": float(config.get("training.pose_trans_scale_weight", 0.0)),
        "pose_trans_scale_huber_beta_m": float(config.get("training.pose_trans_scale_huber_beta_m", 0.05)),
        "pose_trans_dir_loss_type": str(config.get("training.pose_trans_dir_loss_type", "l2")),
        "pose_trans_dir_huber_beta": float(config.get("training.pose_trans_dir_huber_beta", 0.10)),
        "pose_rot_loss_type": str(config.get("training.pose_rot_loss_type", "l2")),
        "pose_rot_huber_beta_rad": float(config.get("training.pose_rot_huber_beta_rad", 0.03)),
        "grad_clip_norm": float(config.get("training.grad_clip_norm", 0.0)),
        "resume": bool(resume_enabled),
    }
    if resume_enabled:
        summary["resume_checkpoint"] = str(Path(resume_ckpt).resolve())
        summary["resume_checkpoint_stage"] = str(resume_meta.get("stage", ""))
        summary["resume_checkpoint_step"] = int(resume_meta.get("step", 0))
    if init_ckpt:
        summary["init_checkpoint"] = str(Path(init_ckpt).resolve())
        summary["init_checkpoint_stage"] = str(init_meta.get("stage", ""))
        summary["init_checkpoint_step"] = int(init_meta.get("step", 0))

    stage1_enabled = bool(config.get("training.stage1.enabled", True))
    stage2_enabled = bool(config.get("training.stage2.enabled", True))
    resume_stage = str(resume_meta.get("stage", "")) if resume_enabled else ""
    stage1_resume_state = None
    stage2_resume_state = None
    if resume_enabled and isinstance(resume_state, dict):
        if resume_stage == stage1_cfg.name:
            stage1_resume_state = resume_state
        elif resume_stage == stage2_cfg.name:
            stage2_resume_state = resume_state
            if stage1_enabled:
                logger.info("Resume checkpoint is stage-2; skipping stage-1.")
                stage1_enabled = False
        elif resume_stage:
            logger.warning(
                f"Resume checkpoint stage '{resume_stage}' does not match configured stage names "
                f"('{stage1_cfg.name}', '{stage2_cfg.name}'). Using checkpoint as model init only."
            )
        else:
            logger.warning("Resume checkpoint missing stage metadata; using checkpoint as model init only.")

    if stage1_enabled:
        if stage1_cfg.max_steps <= 0:
            logger.error("Stage-1 is enabled but max_steps <= 0")
            return 1
        summary["stage1"] = trainer.run_stage1(stage1_cfg, resume_state=stage1_resume_state)
        if bool(config.get("evaluation.run_after_stage1", False)):
            summary["eval_after_stage1"] = trainer.evaluate_up_to_scale(
                batch_size=int(config.get("evaluation.batch_size", 8)),
            )

    if stage2_enabled:
        if stage2_cfg.max_steps <= 0:
            logger.error("Stage-2 is enabled but max_steps <= 0")
            return 1
        summary["stage2"] = trainer.run_stage2(stage2_cfg, resume_state=stage2_resume_state)
        if bool(config.get("evaluation.run_after_stage2", True)):
            summary["eval_after_stage2"] = trainer.evaluate_up_to_scale(
                batch_size=int(config.get("evaluation.batch_size", 8)),
            )

    summary_path = output_dir / "run_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    logger.info(f"Training completed. Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
