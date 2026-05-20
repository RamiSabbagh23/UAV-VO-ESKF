"""Two-stage training and evaluation pipeline for TartanVO-style VO."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, Dataset

from vonet.models.vo_model import TartanVOModel
from vonet.training.losses import downsample_flow, flow_reconstruction_loss, up_to_scale_pose_loss
from vonet.utils.logging_utils import get_logger
from vonet.utils.math_utils import ate_rmse_up_to_scale, poses_from_rel_motions

logger = get_logger(__name__)


@dataclass
class StageConfig:
    name: str
    max_steps: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    lr_decay_gamma: float
    log_every: int
    save_every: int = 0


def _cycle(loader: Iterable) -> Iterable:
    while True:
        for batch in loader:
            yield batch


class TwoStageTrainer:
    """Implements paper-consistent stage-1 pretraining and stage-2 joint training."""

    def __init__(
        self,
        model: TartanVOModel,
        train_dataset: Dataset,
        val_dataset: Dataset,
        output_dir: Path,
        device: torch.device,
        flow_norm: float = 20.0,
        flow_loss_weight: float = 1.0,
        pose_trans_weight: float = 1.0,
        pose_rot_weight: float = 1.0,
        pose_trans_min_norm_m: float = 0.0,
        pose_trans_scale_weight: float = 0.0,
        pose_trans_scale_huber_beta_m: float = 0.05,
        pose_trans_dir_loss_type: str = "l2",
        pose_trans_dir_huber_beta: float = 0.10,
        pose_rot_loss_type: str = "l2",
        pose_rot_huber_beta_rad: float = 0.03,
        flow_loss_type: str = "l1",
        flow_charbonnier_eps: float = 1e-3,
        flow_huber_beta: float = 0.02,
        grad_clip_norm: float = 0.0,
        num_workers: int = 0,
    ):
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.output_dir = Path(output_dir)
        self.device = device
        self.flow_norm = float(flow_norm)
        self.flow_loss_weight = float(flow_loss_weight)
        self.pose_trans_weight = float(pose_trans_weight)
        self.pose_rot_weight = float(pose_rot_weight)
        self.pose_trans_min_norm_m = float(max(0.0, pose_trans_min_norm_m))
        self.pose_trans_scale_weight = float(max(0.0, pose_trans_scale_weight))
        self.pose_trans_scale_huber_beta_m = float(max(1e-6, pose_trans_scale_huber_beta_m))
        self.pose_trans_dir_loss_type = str(pose_trans_dir_loss_type).strip().lower()
        self.pose_trans_dir_huber_beta = float(max(1e-6, pose_trans_dir_huber_beta))
        self.pose_rot_loss_type = str(pose_rot_loss_type).strip().lower()
        self.pose_rot_huber_beta_rad = float(max(1e-6, pose_rot_huber_beta_rad))
        self.flow_loss_type = str(flow_loss_type).strip().lower()
        self.flow_charbonnier_eps = float(max(1e-8, flow_charbonnier_eps))
        self.flow_huber_beta = float(max(1e-6, flow_huber_beta))
        self.grad_clip_norm = float(max(0.0, grad_clip_norm))
        self.num_workers = int(num_workers)

        if self.pose_trans_dir_loss_type not in {"l2", "smooth_l1"}:
            raise ValueError(f"Unsupported pose_trans_dir_loss_type: {self.pose_trans_dir_loss_type}")
        if self.pose_rot_loss_type not in {"l2", "smooth_l1"}:
            raise ValueError(f"Unsupported pose_rot_loss_type: {self.pose_rot_loss_type}")
        if self.flow_loss_type not in {"l1", "charbonnier", "smooth_l1"}:
            raise ValueError(f"Unsupported flow_loss_type: {self.flow_loss_type}")

        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.metrics_dir = self.output_dir / "metrics"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    def _make_loader(self, dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )

    def _set_stage_trainability(self, joint: bool) -> None:
        for p in self.model.pose_net.parameters():
            p.requires_grad = True
        for p in self.model.matching_net.parameters():
            p.requires_grad = bool(joint)

    def _make_scheduler(self, optimizer: Adam, max_steps: int, gamma: float) -> MultiStepLR:
        milestones = sorted({max(1, int(max_steps * 0.5)), max(1, int(max_steps * 0.875))})
        return MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    def _save_checkpoint(
        self,
        filename: str,
        stage_name: str,
        step: int,
        optimizer: Adam | None = None,
        scheduler: MultiStepLR | None = None,
    ) -> Path:
        path = self.checkpoint_dir / filename
        payload = {
            "stage": stage_name,
            "step": int(step),
            "model": self.model.state_dict(),
            "flow_norm": float(self.flow_norm),
            "flow_loss_weight": float(self.flow_loss_weight),
            "flow_loss_type": str(self.flow_loss_type),
            "flow_charbonnier_eps": float(self.flow_charbonnier_eps),
            "flow_huber_beta": float(self.flow_huber_beta),
            "pose_trans_weight": float(self.pose_trans_weight),
            "pose_rot_weight": float(self.pose_rot_weight),
            "pose_trans_min_norm_m": float(self.pose_trans_min_norm_m),
            "pose_trans_scale_weight": float(self.pose_trans_scale_weight),
            "pose_trans_scale_huber_beta_m": float(self.pose_trans_scale_huber_beta_m),
            "pose_trans_dir_loss_type": str(self.pose_trans_dir_loss_type),
            "pose_trans_dir_huber_beta": float(self.pose_trans_dir_huber_beta),
            "pose_rot_loss_type": str(self.pose_rot_loss_type),
            "pose_rot_huber_beta_rad": float(self.pose_rot_huber_beta_rad),
            "grad_clip_norm": float(self.grad_clip_norm),
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, path)
        return path

    @staticmethod
    def _to_device(batch: dict, device: torch.device) -> dict:
        return {
            **batch,
            "image0": batch["image0"].to(device, non_blocking=True),
            "image1": batch["image1"].to(device, non_blocking=True),
            "flow_gt": batch["flow_gt"].to(device, non_blocking=True),
            "intrinsics": batch["intrinsics"].to(device, non_blocking=True),
            "rel_pose": batch["rel_pose"].to(device, non_blocking=True),
        }

    def run_stage1(self, cfg: StageConfig, resume_state: dict | None = None) -> Dict[str, float]:
        logger.info(f"Stage-1 start: {asdict(cfg)}")
        self._set_stage_trainability(joint=False)
        self.model.train()

        loader = self._make_loader(self.train_dataset, cfg.batch_size, shuffle=True)
        iterator = _cycle(loader)

        optim_params = [p for p in self.model.pose_net.parameters() if p.requires_grad]
        optimizer = Adam(optim_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = self._make_scheduler(optimizer, cfg.max_steps, cfg.lr_decay_gamma)
        start_step = 0
        if isinstance(resume_state, dict):
            start_step = max(0, int(resume_state.get("step", 0)))
            opt_state = resume_state.get("optimizer")
            sch_state = resume_state.get("scheduler")
            if isinstance(opt_state, dict):
                optimizer.load_state_dict(opt_state)
            if isinstance(sch_state, dict):
                scheduler.load_state_dict(sch_state)
            elif start_step > 0:
                for _ in range(start_step):
                    scheduler.step()
            logger.info(
                f"[stage1] Resuming from step={start_step} "
                f"checkpoint={resume_state.get('_path', '')}"
            )

        stats = []
        t0 = time.time()
        for step in range(start_step + 1, cfg.max_steps + 1):
            batch = self._to_device(next(iterator), self.device)
            image_h = int(batch["image0"].shape[-2])
            image_w = int(batch["image0"].shape[-1])

            # Pose pretraining uses GT optical flow only.
            flow_gt_norm = batch["flow_gt"] / self.flow_norm
            flow_pose = downsample_flow(flow_gt_norm, target_h=image_h // 4, target_w=image_w // 4)

            pose_pred = self.model.pose_from_flow(
                flow=flow_pose,
                intrinsics=batch["intrinsics"],
                image_height=image_h,
                image_width=image_w,
            )
            pose_loss, pose_terms = up_to_scale_pose_loss(
                pose_pred,
                batch["rel_pose"],
                trans_weight=self.pose_trans_weight,
                rot_weight=self.pose_rot_weight,
                trans_min_norm_m=self.pose_trans_min_norm_m,
                trans_scale_weight=self.pose_trans_scale_weight,
                trans_scale_huber_beta_m=self.pose_trans_scale_huber_beta_m,
                trans_dir_loss_type=self.pose_trans_dir_loss_type,
                trans_dir_huber_beta=self.pose_trans_dir_huber_beta,
                rot_loss_type=self.pose_rot_loss_type,
                rot_huber_beta_rad=self.pose_rot_huber_beta_rad,
            )

            optimizer.zero_grad(set_to_none=True)
            pose_loss.backward()
            grad_norm = float("nan")
            if self.grad_clip_norm > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(optim_params, self.grad_clip_norm).detach().cpu().item()
                )
            optimizer.step()
            scheduler.step()

            if cfg.save_every > 0 and (step % cfg.save_every == 0) and (step < cfg.max_steps):
                self._save_checkpoint(
                    filename=f"{cfg.name}_step_{step:07d}.pt",
                    stage_name=cfg.name,
                    step=step,
                    optimizer=optimizer,
                    scheduler=scheduler,
                )

            stats.append(float(pose_loss.item()))
            if step % cfg.log_every == 0 or step == 1 or step == cfg.max_steps:
                elapsed = time.time() - t0
                logger.info(
                    f"[stage1] step={step}/{cfg.max_steps} "
                    f"loss={pose_loss.item():.6f} "
                    f"trans={pose_terms['pose_trans'].item():.6f} "
                    f"(dir={pose_terms['pose_trans_dir'].item():.6f},scale={pose_terms['pose_trans_scale'].item():.6f}) "
                    f"rot={pose_terms['pose_rot'].item():.6f} "
                    f"lr={scheduler.get_last_lr()[0]:.6e} "
                    f"elapsed={elapsed:.1f}s "
                    + (
                        f"grad_norm={grad_norm:.4f}"
                        if self.grad_clip_norm > 0.0 and np.isfinite(grad_norm)
                        else ""
                    )
                )

        ckpt = self._save_checkpoint("pose_stage1.pt", stage_name=cfg.name, step=cfg.max_steps, optimizer=optimizer, scheduler=scheduler)
        metrics = {
            "stage": cfg.name,
            "final_loss": float(stats[-1]) if stats else float("nan"),
            "mean_loss": float(np.mean(stats)) if stats else float("nan"),
            "checkpoint": str(ckpt.resolve()),
        }
        with (self.metrics_dir / "stage1_train.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, sort_keys=True)
        return metrics

    def run_stage2(self, cfg: StageConfig, resume_state: dict | None = None) -> Dict[str, float]:
        logger.info(f"Stage-2 start: {asdict(cfg)}")
        self._set_stage_trainability(joint=True)
        self.model.train()

        loader = self._make_loader(self.train_dataset, cfg.batch_size, shuffle=True)
        iterator = _cycle(loader)

        optim_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = Adam(optim_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = self._make_scheduler(optimizer, cfg.max_steps, cfg.lr_decay_gamma)
        start_step = 0
        if isinstance(resume_state, dict):
            start_step = max(0, int(resume_state.get("step", 0)))
            opt_state = resume_state.get("optimizer")
            sch_state = resume_state.get("scheduler")
            if isinstance(opt_state, dict):
                optimizer.load_state_dict(opt_state)
            if isinstance(sch_state, dict):
                scheduler.load_state_dict(sch_state)
            elif start_step > 0:
                for _ in range(start_step):
                    scheduler.step()
            logger.info(
                f"[stage2] Resuming from step={start_step} "
                f"checkpoint={resume_state.get('_path', '')}"
            )

        stats_total = []
        stats_pose = []
        stats_flow = []
        t0 = time.time()

        for step in range(start_step + 1, cfg.max_steps + 1):
            batch = self._to_device(next(iterator), self.device)

            flow_pred, pose_pred = self.model(
                image1=batch["image0"],
                image2=batch["image1"],
                intrinsics=batch["intrinsics"],
            )
            flow_gt_norm = batch["flow_gt"] / self.flow_norm
            flow_gt_norm = downsample_flow(
                flow_gt_norm,
                target_h=int(flow_pred.shape[-2]),
                target_w=int(flow_pred.shape[-1]),
            )

            flow_loss = flow_reconstruction_loss(
                flow_pred,
                flow_gt_norm,
                loss_type=self.flow_loss_type,
                charbonnier_eps=self.flow_charbonnier_eps,
                huber_beta=self.flow_huber_beta,
            )
            pose_loss, pose_terms = up_to_scale_pose_loss(
                pose_pred,
                batch["rel_pose"],
                trans_weight=self.pose_trans_weight,
                rot_weight=self.pose_rot_weight,
                trans_min_norm_m=self.pose_trans_min_norm_m,
                trans_scale_weight=self.pose_trans_scale_weight,
                trans_scale_huber_beta_m=self.pose_trans_scale_huber_beta_m,
                trans_dir_loss_type=self.pose_trans_dir_loss_type,
                trans_dir_huber_beta=self.pose_trans_dir_huber_beta,
                rot_loss_type=self.pose_rot_loss_type,
                rot_huber_beta_rad=self.pose_rot_huber_beta_rad,
            )
            loss = self.flow_loss_weight * flow_loss + pose_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float("nan")
            if self.grad_clip_norm > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(optim_params, self.grad_clip_norm).detach().cpu().item()
                )
            optimizer.step()
            scheduler.step()

            if cfg.save_every > 0 and (step % cfg.save_every == 0) and (step < cfg.max_steps):
                self._save_checkpoint(
                    filename=f"{cfg.name}_step_{step:07d}.pt",
                    stage_name=cfg.name,
                    step=step,
                    optimizer=optimizer,
                    scheduler=scheduler,
                )

            stats_total.append(float(loss.item()))
            stats_pose.append(float(pose_loss.item()))
            stats_flow.append(float(flow_loss.item()))

            if step % cfg.log_every == 0 or step == 1 or step == cfg.max_steps:
                elapsed = time.time() - t0
                logger.info(
                    f"[stage2] step={step}/{cfg.max_steps} "
                    f"loss={loss.item():.6f} "
                    f"pose={pose_loss.item():.6f} "
                    f"(trans={pose_terms['pose_trans'].item():.6f},"
                    f"dir={pose_terms['pose_trans_dir'].item():.6f},"
                    f"scale={pose_terms['pose_trans_scale'].item():.6f},"
                    f"rot={pose_terms['pose_rot'].item():.6f}) "
                    f"flow={flow_loss.item():.6f} "
                    f"lr={scheduler.get_last_lr()[0]:.6e} "
                    f"elapsed={elapsed:.1f}s "
                    + (
                        f"grad_norm={grad_norm:.4f}"
                        if self.grad_clip_norm > 0.0 and np.isfinite(grad_norm)
                        else ""
                    )
                )

        ckpt = self._save_checkpoint("joint_stage2.pt", stage_name=cfg.name, step=cfg.max_steps, optimizer=optimizer, scheduler=scheduler)
        metrics = {
            "stage": cfg.name,
            "final_total_loss": float(stats_total[-1]) if stats_total else float("nan"),
            "mean_total_loss": float(np.mean(stats_total)) if stats_total else float("nan"),
            "mean_pose_loss": float(np.mean(stats_pose)) if stats_pose else float("nan"),
            "mean_flow_loss": float(np.mean(stats_flow)) if stats_flow else float("nan"),
            "checkpoint": str(ckpt.resolve()),
        }
        with (self.metrics_dir / "stage2_train.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, sort_keys=True)
        return metrics

    def evaluate_up_to_scale(
        self,
        batch_size: int = 8,
    ) -> Dict[str, float]:
        """Evaluate on val split with up-to-scale (scale-only) alignment."""
        logger.info("Running up-to-scale (scale-only) evaluation on validation split")
        self.model.eval()

        loader = self._make_loader(self.val_dataset, batch_size=batch_size, shuffle=False)
        by_episode: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}

        with torch.no_grad():
            for batch in loader:
                batch = self._to_device(batch, self.device)
                _, pose_pred = self.model(
                    image1=batch["image0"],
                    image2=batch["image1"],
                    intrinsics=batch["intrinsics"],
                )

                pose_pred_np = pose_pred.detach().cpu().numpy()
                pose_gt_np = batch["rel_pose"].detach().cpu().numpy()

                frame0 = batch["frame0"].detach().cpu().numpy() if torch.is_tensor(batch["frame0"]) else batch["frame0"]
                episodes = batch["episode"]
                if isinstance(episodes, tuple):
                    episodes = list(episodes)

                for i in range(len(pose_pred_np)):
                    ep = str(episodes[i])
                    by_episode.setdefault(ep, []).append(
                        (int(frame0[i]), pose_pred_np[i].astype(np.float64), pose_gt_np[i].astype(np.float64))
                    )

        ate_values = []
        dir_errors = []
        rot_errors_deg = []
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
            cos_val = np.sum(pred_t_n * gt_t_n, axis=1)
            cos_val = np.clip(cos_val, -1.0, 1.0)
            dir_deg = np.degrees(np.arccos(cos_val))
            dir_errors.extend(dir_deg.tolist())
            dir_mean = float(np.mean(dir_deg))
            dir_count = int(dir_deg.shape[0])

            rot_diff = np.linalg.norm(pred_rel[:, 3:] - gt_rel[:, 3:], axis=1)
            rot_deg = np.degrees(rot_diff)
            rot_errors_deg.extend(rot_deg.tolist())

            per_episode[ep] = {
                "num_pairs": int(len(items_sorted)),
                "num_direction_pairs": dir_count,
                "ate_rmse": float(ate["ate_rmse"]),
                "scale": float(ate["scale"]),
                "mean_translation_direction_error_deg": dir_mean,
                "mean_rotation_error_deg": float(np.mean(rot_deg)),
            }

        results = {
            "num_episodes": int(len(per_episode)),
            "num_direction_pairs_total": int(len(dir_errors)),
            "mean_ate_rmse": float(np.mean(ate_values)) if ate_values else float("nan"),
            "median_ate_rmse": float(np.median(ate_values)) if ate_values else float("nan"),
            "mean_translation_direction_error_deg": float(np.mean(dir_errors)) if dir_errors else float("nan"),
            "mean_rotation_error_deg": float(np.mean(rot_errors_deg)) if rot_errors_deg else float("nan"),
            "per_episode": per_episode,
        }
        with (self.metrics_dir / "val_up_to_scale.json").open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, sort_keys=True)

        logger.info(
            "Validation up-to-scale metrics | "
            f"episodes={results['num_episodes']} "
            f"mean_ate_rmse={results['mean_ate_rmse']:.6f} "
            f"mean_dir_err_deg={results['mean_translation_direction_error_deg']:.6f} "
            f"mean_rot_err_deg={results['mean_rotation_error_deg']:.6f}"
        )
        return results
