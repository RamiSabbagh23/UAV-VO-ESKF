"""Preprocessing for TartanVO-style monocular VO training."""

from __future__ import annotations

import json
import random
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from vonet.utils.file_utils import ensure_dir
from vonet.utils.logging_utils import get_logger
from vonet.utils.math_utils import quat_to_rotmat, quat_to_rotvec, relative_pose

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - optional runtime dependency
    tqdm = None

logger = get_logger(__name__)


class VOPreprocessor:
    """Convert collected episode folders into train/val pair manifests."""

    def __init__(
        self,
        dataset_dir: Path,
        output_dir: Path,
        stride: int = 1,
        train_split: float = 0.8,
        split_mode: str = "episode",
        random_seed: int = 42,
        min_episode_samples: int = 10,
        min_val_episodes: int = 1,
        exclude_collision_episodes: bool = True,
        min_translation_norm_m: float | None = None,
        min_rel_translation_m: float = 0.0,
        max_rel_translation_m: float = 0.0,
        max_rel_rotation_deg: float = 0.0,
        image_height: int = 144,
        image_width: int = 256,
        require_ground_truth_flow: bool = True,
        prefer_camera_pose_labels: bool = True,
        flow_supervision_mode: str = "auto",
        min_depth_m: float = 0.1,
        max_depth_m: float = 200.0,
        min_projected_x_m: float = 0.05,
        input_mode: str = "optical_flow",
        flow_clip: float = 60.0,
        flow_normalize: bool = True,
        flow_params: Dict | None = None,
        sequence_length: int = 2,
        min_direction_pairs_per_episode: int = 0,
        show_progress_bar: bool = True,
        use_exhaustive_motion_balanced_split: bool = True,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.stride = max(1, int(stride))
        self.train_split = float(train_split)
        self.split_mode = str(split_mode)
        self.random_seed = int(random_seed)
        self.min_episode_samples = int(min_episode_samples)
        self.min_val_episodes = max(1, int(min_val_episodes))
        self.exclude_collision_episodes = bool(exclude_collision_episodes)
        if min_translation_norm_m is None:
            min_translation_norm_m = min_rel_translation_m
        self.min_translation_norm_m = float(max(0.0, float(min_translation_norm_m)))
        # Backward-compatible alias retained for legacy callers/reports.
        self.min_rel_translation_m = float(self.min_translation_norm_m)
        self.max_rel_translation_m = float(max_rel_translation_m)
        self.max_rel_rotation_deg = float(max_rel_rotation_deg)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.require_ground_truth_flow = bool(require_ground_truth_flow)
        self.prefer_camera_pose_labels = bool(prefer_camera_pose_labels)
        flow_mode = str(flow_supervision_mode).strip().lower()
        if flow_mode not in {"episode_flow", "depth_pose", "auto"}:
            raise ValueError(
                f"Unsupported flow_supervision_mode={flow_supervision_mode}. "
                "Use one of: episode_flow, depth_pose, auto."
            )
        self.flow_supervision_mode = flow_mode
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.min_projected_x_m = max(float(min_projected_x_m), 1e-6)

        # Keep compatibility with previous configs; they are not used in this
        # exact-paper pipeline but accepted to avoid breaking callers.
        self.input_mode = str(input_mode)
        self.flow_clip = float(flow_clip)
        self.flow_normalize = bool(flow_normalize)
        self.flow_params = dict(flow_params or {})
        self.sequence_length = int(sequence_length)
        self.min_direction_pairs_per_episode = max(0, int(min_direction_pairs_per_episode))
        self.show_progress_bar = bool(show_progress_bar)
        self.use_exhaustive_motion_balanced_split = bool(use_exhaustive_motion_balanced_split)

        self.filtered_by_min_translation = 0
        self.filtered_by_translation = 0
        self.filtered_by_rotation = 0
        self.skipped_missing_flow = 0

        random.seed(self.random_seed)
        np.random.seed(self.random_seed)

        self.train_dir = ensure_dir(self.output_dir / "train")
        self.val_dir = ensure_dir(self.output_dir / "val")

    def _iter_progress(self, items, desc: str, unit: str = "it"):
        if not self.show_progress_bar or tqdm is None:
            return items
        return tqdm(items, desc=desc, unit=unit, dynamic_ncols=True, leave=True)

    def preprocess_dataset(self, validate_first: bool = True) -> bool:
        """Run full dataset preprocessing and write train/val manifests."""
        logger.info(f"Scanning dataset: {self.dataset_dir}")
        episodes = self._scan_episodes()
        if not episodes:
            logger.error("No valid episodes found.")
            return False

        logger.info(f"Found {len(episodes)} valid episodes")
        if validate_first:
            logger.info("Validating episodes...")
            if not self._validate_episodes(episodes):
                logger.error("Episode validation failed")
                return False
            logger.info("Validation passed")

        train_eps, val_eps = self._split_episodes(episodes)
        logger.info(f"Train episodes: {len(train_eps)} | Val episodes: {len(val_eps)}")

        ok_train = self._process_split(train_eps, self.train_dir, "train")
        ok_val = self._process_split(val_eps, self.val_dir, "val")
        return bool(ok_train and ok_val)

    def _scan_episodes(self) -> List[Path]:
        episodes: list[Path] = []
        if not self.dataset_dir.exists():
            logger.error(f"Dataset directory does not exist: {self.dataset_dir}")
            return episodes

        for ep_dir in sorted(self.dataset_dir.iterdir()):
            if not ep_dir.is_dir() or not ep_dir.name.startswith("episode_"):
                continue

            metadata_path = ep_dir / "metadata.json"
            camera_path = ep_dir / "camera.json"
            frames_path = ep_dir / "frames.csv"
            images_dir = ep_dir / "images"
            flows_dir = ep_dir / "flows"
            depths_dir = ep_dir / "depths"

            if not (metadata_path.exists() and camera_path.exists() and frames_path.exists() and images_dir.exists()):
                logger.warning(f"Skipping incomplete episode {ep_dir.name}")
                continue

            if self.require_ground_truth_flow:
                if self.flow_supervision_mode == "episode_flow" and not flows_dir.exists():
                    logger.warning(
                        f"Skipping {ep_dir.name}: missing flows/ directory required for GT flow supervision"
                    )
                    continue
                if self.flow_supervision_mode == "depth_pose" and not depths_dir.exists():
                    logger.warning(
                        f"Skipping {ep_dir.name}: missing depths/ directory required for depth+pose flow synthesis"
                    )
                    continue
                if self.flow_supervision_mode == "auto" and (not flows_dir.exists()) and (not depths_dir.exists()):
                    logger.warning(
                        f"Skipping {ep_dir.name}: missing both flows/ and depths/ required for GT flow supervision"
                    )
                    continue

            try:
                with metadata_path.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception as e:
                logger.warning(f"Skipping {ep_dir.name}: cannot read metadata.json ({e})")
                continue

            if self.exclude_collision_episodes and bool(meta.get("collision", False)):
                logger.info(f"Skipping collision episode: {ep_dir.name}")
                continue

            episodes.append(ep_dir)

        return episodes

    def _validate_episodes(self, episodes: List[Path]) -> bool:
        required_cols = {
            "frame_id",
            "timestamp",
            "pos_x",
            "pos_y",
            "pos_z",
            "q_x",
            "q_y",
            "q_z",
            "q_w",
        }
        camera_pose_cols = {
            "cam_pos_x",
            "cam_pos_y",
            "cam_pos_z",
            "cam_q_x",
            "cam_q_y",
            "cam_q_z",
            "cam_q_w",
        }
        if self.require_ground_truth_flow:
            if self.flow_supervision_mode == "episode_flow":
                required_cols.add("flow_file")
            elif self.flow_supervision_mode == "depth_pose":
                required_cols.add("depth_file")

        all_valid = True

        for ep_dir in self._iter_progress(episodes, desc="validate episodes", unit="ep"):
            frames_path = ep_dir / "frames.csv"
            images_dir = ep_dir / "images"
            flows_dir = ep_dir / "flows"
            depths_dir = ep_dir / "depths"
            camera_path = ep_dir / "camera.json"

            try:
                df = pd.read_csv(frames_path)
            except Exception as e:
                logger.error(f"{ep_dir.name}: cannot read frames.csv ({e})")
                all_valid = False
                continue

            missing = sorted(required_cols - set(df.columns))
            if missing:
                logger.error(f"{ep_dir.name}: missing frames.csv columns: {missing}")
                all_valid = False
                continue

            has_any_camera_pose = any(col in df.columns for col in camera_pose_cols)
            has_all_camera_pose = all(col in df.columns for col in camera_pose_cols)
            if has_any_camera_pose and not has_all_camera_pose:
                logger.error(
                    f"{ep_dir.name}: incomplete camera pose columns in frames.csv; "
                    "expected full set cam_pos_[xyz], cam_q_[xyzw]"
                )
                all_valid = False
                continue

            if len(df) < max(2, self.min_episode_samples):
                logger.warning(
                    f"{ep_dir.name}: too few frames ({len(df)}), expected >= {max(2, self.min_episode_samples)}"
                )
                continue

            try:
                with camera_path.open("r", encoding="utf-8") as f:
                    camera_data = json.load(f)
                intr = camera_data.get("intrinsics", {})
                for key in ("fx", "fy", "ox", "oy"):
                    if key not in intr:
                        raise ValueError(f"missing intrinsics.{key}")
            except Exception as e:
                logger.error(f"{ep_dir.name}: camera.json missing valid intrinsics ({e})")
                all_valid = False
                continue

            missing_images = 0
            missing_flows = 0
            missing_depths = 0
            valid_flow_paths: list[Path] = []
            valid_depth_paths: list[Path] = []
            has_flow_col = "flow_file" in df.columns
            has_depth_col = "depth_file" in df.columns

            if self.require_ground_truth_flow:
                if self.flow_supervision_mode == "episode_flow" and not has_flow_col:
                    logger.error(f"{ep_dir.name}: flow_supervision_mode=episode_flow but frames.csv lacks flow_file")
                    all_valid = False
                if self.flow_supervision_mode == "depth_pose" and not has_depth_col:
                    logger.error(f"{ep_dir.name}: flow_supervision_mode=depth_pose but frames.csv lacks depth_file")
                    all_valid = False
                if self.flow_supervision_mode == "auto" and (not has_flow_col) and (not has_depth_col):
                    logger.error(f"{ep_dir.name}: flow_supervision_mode=auto but frames.csv has neither flow_file nor depth_file")
                    all_valid = False

            for _, row in df.iterrows():
                frame_id = int(row["frame_id"])
                if not (images_dir / f"frame_{frame_id:06d}.png").exists():
                    missing_images += 1

                if has_flow_col:
                    flow_file = str(row.get("flow_file", "")).strip()
                    if flow_file and (flows_dir / flow_file).exists():
                        valid_flow_paths.append(flows_dir / flow_file)
                    elif self.require_ground_truth_flow and self.flow_supervision_mode == "episode_flow":
                        missing_flows += 1

                if has_depth_col:
                    depth_file = str(row.get("depth_file", "")).strip()
                    if depth_file and (depths_dir / depth_file).exists():
                        valid_depth_paths.append(depths_dir / depth_file)
                    elif self.require_ground_truth_flow and self.flow_supervision_mode == "depth_pose":
                        missing_depths += 1

            if missing_images > 0:
                logger.error(f"{ep_dir.name}: missing {missing_images} RGB frames referenced in frames.csv")
                all_valid = False

            if self.require_ground_truth_flow and self.flow_supervision_mode == "episode_flow" and missing_flows > 0:
                logger.error(f"{ep_dir.name}: missing {missing_flows} flow files referenced in frames.csv")
                all_valid = False

            if self.require_ground_truth_flow and self.flow_supervision_mode == "depth_pose" and missing_depths > 0:
                logger.error(f"{ep_dir.name}: missing {missing_depths} depth files referenced in frames.csv")
                all_valid = False

            if self.require_ground_truth_flow and self.flow_supervision_mode == "auto":
                if len(valid_flow_paths) == 0 and len(valid_depth_paths) == 0:
                    logger.error(
                        f"{ep_dir.name}: no usable GT flow supervision source found "
                        "(missing both valid episode flows and depth maps)"
                    )
                    all_valid = False

            if self.require_ground_truth_flow and len(valid_flow_paths) > 0:
                flow_probe_paths = valid_flow_paths[:: max(1, len(valid_flow_paths) // 8)]
                has_nonzero_v = False
                for flow_path in flow_probe_paths[:8]:
                    try:
                        flow_arr = np.asarray(np.load(flow_path), dtype=np.float32)
                    except Exception as e:
                        logger.error(f"{ep_dir.name}: failed to read flow file {flow_path.name} ({e})")
                        all_valid = False
                        break

                    if flow_arr.ndim != 3 or (flow_arr.shape[-1] != 2 and flow_arr.shape[0] != 2):
                        logger.error(
                            f"{ep_dir.name}: invalid flow shape {flow_arr.shape} in {flow_path.name}; "
                            "expected HxWx2 or 2xHxW"
                        )
                        all_valid = False
                        break
                    flow_hw2 = flow_arr if flow_arr.shape[-1] == 2 else np.transpose(flow_arr, (1, 2, 0))
                    if np.any(np.abs(flow_hw2[:, :, 1]) > 1e-6):
                        has_nonzero_v = True

                if (
                    self.flow_supervision_mode in {"episode_flow", "auto"}
                    and len(valid_depth_paths) == 0
                    and (not has_nonzero_v)
                ):
                    logger.error(
                        f"{ep_dir.name}: sampled episode flow files have zero vertical component in all probes; "
                        "this indicates degenerate single-channel flow, and no depth fallback is available."
                    )
                    all_valid = False

            if self.require_ground_truth_flow and len(valid_depth_paths) > 0:
                depth_probe_paths = valid_depth_paths[:: max(1, len(valid_depth_paths) // 8)]
                for depth_path in depth_probe_paths[:8]:
                    try:
                        depth_arr = np.asarray(np.load(depth_path), dtype=np.float32)
                    except Exception as e:
                        logger.error(f"{ep_dir.name}: failed to read depth file {depth_path.name} ({e})")
                        all_valid = False
                        break

                    if depth_arr.ndim != 2:
                        logger.error(
                            f"{ep_dir.name}: invalid depth shape {depth_arr.shape} in {depth_path.name}; "
                            "expected HxW"
                        )
                        all_valid = False
                        break

                    valid_depth_frac = float(
                        np.mean(
                            np.isfinite(depth_arr)
                            & (depth_arr > self.min_depth_m)
                            & (depth_arr < self.max_depth_m)
                        )
                    )
                    if valid_depth_frac < 0.05:
                        logger.error(
                            f"{ep_dir.name}: depth map {depth_path.name} has too few valid pixels "
                            f"within [{self.min_depth_m}, {self.max_depth_m}] m"
                        )
                        all_valid = False
                        break

        return all_valid

    def _split_episodes(self, episodes: List[Path]) -> Tuple[List[Path], List[Path]]:
        episodes_copy = list(episodes)
        random.shuffle(episodes_copy)
        if self.split_mode != "episode":
            raise ValueError(
                f"Unsupported split_mode={self.split_mode}. "
                "Use split_mode=episode for this pipeline."
            )

        if len(episodes_copy) <= 1:
            return episodes_copy, []

        # Keep at least 2 train episodes when possible to avoid pathological
        # 1-train-episode splits on small datasets.
        min_train = 2 if len(episodes_copy) >= 3 else 1
        split_idx = int(len(episodes_copy) * self.train_split)
        split_idx = max(min_train, min(split_idx, len(episodes_copy) - 1))

        max_val = len(episodes_copy) - min_train
        min_val = min(self.min_val_episodes, max_val)
        if (len(episodes_copy) - split_idx) < min_val:
            split_idx = len(episodes_copy) - min_val
            split_idx = max(min_train, split_idx)

        # Avoid a single narrow-motion validation episode when possible.
        val_count = len(episodes_copy) - split_idx
        if val_count == 1 and max_val >= 2:
            val_count = 2
            split_idx = len(episodes_copy) - val_count

        if self.use_exhaustive_motion_balanced_split:
            val_eps = self._select_val_episodes_motion_balanced(episodes_copy, val_count)
            logger.info(
                f"Split mode: exhaustive motion-balanced selection (episodes={len(episodes_copy)}, val={val_count})"
            )
        else:
            # Fast fallback: deterministic random split after shuffle (no combinatorial search).
            val_eps = list(episodes_copy[-val_count:])
            logger.info(
                f"Split mode: fast random selection (episodes={len(episodes_copy)}, val={val_count})"
            )
        val_set = set(val_eps)
        train_eps = [ep for ep in episodes_copy if ep not in val_set]
        return train_eps, val_eps

    @staticmethod
    def _unit_vec(v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float64).reshape(-1)
        n = float(np.linalg.norm(arr))
        if not np.isfinite(n) or n < 1e-12:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return arr / n

    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        ua = VOPreprocessor._unit_vec(a)
        ub = VOPreprocessor._unit_vec(b)
        cos_val = float(np.clip(float(np.dot(ua, ub)), -1.0, 1.0))
        return 1.0 - cos_val

    def _episode_motion_descriptor(self, ep_dir: Path) -> dict[str, object]:
        frames_df = pd.read_csv(ep_dir / "frames.csv")
        if len(frames_df) < 2:
            return {"pairs": 0, "t_mean": 0.0, "dir_mean": np.array([1.0, 0.0, 0.0], dtype=np.float64)}

        pos_cols, quat_cols = self._select_pose_columns(frames_df)
        trans_list: list[np.ndarray] = []
        for idx0 in range(len(frames_df) - 1):
            rel_pose = self._compute_relative_pose_6d(
                frames_df=frames_df,
                idx0=idx0,
                idx1=idx0 + 1,
                pos_cols=pos_cols,
                quat_cols=quat_cols,
            )
            t = np.asarray(rel_pose[:3], dtype=np.float64)
            if np.all(np.isfinite(t)):
                trans_list.append(t)

        if len(trans_list) == 0:
            return {"pairs": 0, "t_mean": 0.0, "dir_mean": np.array([1.0, 0.0, 0.0], dtype=np.float64)}

        trans = np.stack(trans_list, axis=0)
        norms = np.linalg.norm(trans, axis=1)
        trans_n = trans / np.clip(norms[:, None], a_min=1e-9, a_max=None)
        return {
            "pairs": int(len(trans)),
            "t_mean": float(np.mean(norms)),
            "dir_mean": self._unit_vec(np.mean(trans_n, axis=0)),
        }

    def _aggregate_motion_descriptor(self, descriptors: list[dict[str, object]]) -> dict[str, object]:
        if len(descriptors) == 0:
            return {"pairs": 0, "t_mean": 0.0, "dir_mean": np.array([1.0, 0.0, 0.0], dtype=np.float64)}

        weights = np.array([max(1, int(d["pairs"])) for d in descriptors], dtype=np.float64)
        t_mean = float(
            np.sum(np.array([float(d["t_mean"]) for d in descriptors], dtype=np.float64) * weights) / np.sum(weights)
        )
        dir_stack = np.stack([np.asarray(d["dir_mean"], dtype=np.float64) for d in descriptors], axis=0)
        dir_mean = self._unit_vec(np.sum(dir_stack * weights[:, None], axis=0))
        return {"pairs": int(np.sum(weights)), "t_mean": t_mean, "dir_mean": dir_mean}

    def _select_val_episodes_motion_balanced(self, episodes: List[Path], val_count: int) -> List[Path]:
        if val_count <= 0:
            return []
        if val_count >= len(episodes):
            return list(episodes)

        desc_map = {ep: self._episode_motion_descriptor(ep) for ep in episodes}
        global_desc = self._aggregate_motion_descriptor([desc_map[ep] for ep in episodes])
        global_t = float(global_desc["t_mean"])
        global_dir = np.asarray(global_desc["dir_mean"], dtype=np.float64)

        best_combo: tuple[Path, ...] | None = None
        best_score = float("inf")
        for combo in combinations(episodes, val_count):
            val_set = set(combo)
            train_eps = [ep for ep in episodes if ep not in val_set]
            if len(train_eps) == 0:
                continue

            val_desc = self._aggregate_motion_descriptor([desc_map[ep] for ep in combo])
            train_desc = self._aggregate_motion_descriptor([desc_map[ep] for ep in train_eps])

            score = 0.0
            score += abs(float(val_desc["t_mean"]) - global_t)
            score += abs(float(train_desc["t_mean"]) - global_t)
            score += self._cosine_distance(np.asarray(val_desc["dir_mean"], dtype=np.float64), global_dir)
            score += self._cosine_distance(np.asarray(train_desc["dir_mean"], dtype=np.float64), global_dir)
            score += 0.5 * self._cosine_distance(
                np.asarray(val_desc["dir_mean"], dtype=np.float64),
                np.asarray(train_desc["dir_mean"], dtype=np.float64),
            )

            if score < best_score:
                best_score = score
                best_combo = combo

        if best_combo is None:
            return list(episodes[-val_count:])
        return list(best_combo)

    def _process_split(self, episodes: List[Path], output_dir: Path, split_name: str) -> bool:
        self.filtered_by_min_translation = 0
        self.filtered_by_translation = 0
        self.filtered_by_rotation = 0
        self.skipped_missing_flow = 0
        self._clear_split_outputs(output_dir)
        split_flow_dir = ensure_dir(output_dir / "flows")

        records: list[dict] = []
        sample_idx = 0
        for ep_dir in self._iter_progress(episodes, desc=f"process {split_name}", unit="ep"):
            ep_records, sample_idx = self._process_episode(ep_dir, sample_idx, split_flow_dir=split_flow_dir)
            records.extend(ep_records)
            logger.info(f"{split_name}: {ep_dir.name} -> {len(ep_records)} pairs")

        if len(records) == 0:
            logger.error(f"{split_name}: no valid training pairs produced")
            return False

        df = pd.DataFrame(records)
        if not self._validate_split_output(df=df, split_name=split_name):
            logger.error(f"{split_name}: split output validation failed")
            return False
        df.to_csv(output_dir / "pairs.csv", index=False)

        split_stats = self._compute_split_motion_stats(df)
        coverage = self._compute_split_coverage(df)
        summary = {
            "split": split_name,
            "num_pairs": int(len(records)),
            "filtered_by_min_translation": int(self.filtered_by_min_translation),
            "filtered_by_translation": int(self.filtered_by_translation),
            "filtered_by_rotation": int(self.filtered_by_rotation),
            "skipped_missing_flow": int(self.skipped_missing_flow),
            "flow_supervision_mode": str(self.flow_supervision_mode),
            "target_image_height": int(self.image_height),
            "target_image_width": int(self.image_width),
            "require_ground_truth_flow": bool(self.require_ground_truth_flow),
            "min_translation_norm_m": float(self.min_translation_norm_m),
            "min_rel_translation_m": float(self.min_rel_translation_m),
            "min_direction_pairs_per_episode": int(self.min_direction_pairs_per_episode),
            "motion_stats": split_stats,
            "coverage": coverage,
        }
        with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)

        logger.info(
            f"{split_name}: wrote {len(records)} pairs | "
            f"filtered_min_trans={self.filtered_by_min_translation}, "
            f"filtered_trans={self.filtered_by_translation}, "
            f"filtered_rot={self.filtered_by_rotation}, "
            f"missing_flow={self.skipped_missing_flow}"
        )
        logger.info(
            f"{split_name}: motion_stats "
            f"t_mean={split_stats['translation_norm_m']['mean']:.6f} "
            f"t_p50={split_stats['translation_norm_m']['p50']:.6f} "
            f"t_p90={split_stats['translation_norm_m']['p90']:.6f} "
            f"r_mean_deg={split_stats['rotation_deg']['mean']:.6f} "
            f"dir_concentration={split_stats['translation_direction']['concentration']:.6f}"
        )
        logger.info(
            f"{split_name}: coverage episodes={coverage['num_episodes']} "
            f"maneuvers={coverage['maneuver_counts']}"
        )
        return True

    def _compute_split_motion_stats(self, df: pd.DataFrame) -> dict[str, object]:
        rel_t = df[["tx", "ty", "tz"]].to_numpy(dtype=np.float64)
        rel_r = df[["rx", "ry", "rz"]].to_numpy(dtype=np.float64)
        t_norm = np.linalg.norm(rel_t, axis=1)
        r_deg = np.degrees(np.linalg.norm(rel_r, axis=1))

        t_unit = rel_t / np.clip(t_norm[:, None], a_min=1e-9, a_max=None)
        dir_mean_vec = np.mean(t_unit, axis=0)
        dir_mean_unit = self._unit_vec(dir_mean_vec)
        dir_concentration = float(np.linalg.norm(dir_mean_vec))
        cos_vals = np.clip(np.sum(t_unit * dir_mean_unit.reshape(1, 3), axis=1), -1.0, 1.0)
        dir_dev_deg = np.degrees(np.arccos(cos_vals))

        def _stats(arr: np.ndarray) -> dict[str, float]:
            x = np.asarray(arr, dtype=np.float64)
            return {
                "min": float(np.min(x)),
                "mean": float(np.mean(x)),
                "p50": float(np.percentile(x, 50)),
                "p90": float(np.percentile(x, 90)),
                "max": float(np.max(x)),
            }

        return {
            "translation_norm_m": _stats(t_norm),
            "rotation_deg": _stats(r_deg),
            "translation_direction": {
                "mean_unit_xyz": [float(v) for v in dir_mean_unit.tolist()],
                "concentration": float(dir_concentration),
                "deviation_deg": _stats(dir_dev_deg),
            },
        }

    def _compute_split_coverage(self, df: pd.DataFrame) -> dict[str, object]:
        pairs_per_episode = {
            str(ep): int(count)
            for ep, count in df["episode"].astype(str).value_counts().sort_index().items()
        }
        maneuver_counts: dict[str, int] = {}
        primary_maneuvers: dict[str, str] = {}

        for ep in sorted(df["episode"].astype(str).unique().tolist()):
            meta_path = self.dataset_dir / ep / "metadata.json"
            maneuver = "unknown"
            if meta_path.exists():
                try:
                    with meta_path.open("r", encoding="utf-8") as f:
                        meta = json.load(f)
                    maneuver = str(meta.get("primary_maneuver", meta.get("maneuver_type", "unknown")))
                except Exception:
                    maneuver = "unknown"
            primary_maneuvers[ep] = maneuver
            maneuver_counts[maneuver] = maneuver_counts.get(maneuver, 0) + 1

        return {
            "num_episodes": int(len(pairs_per_episode)),
            "pairs_per_episode": pairs_per_episode,
            "primary_maneuver_per_episode": primary_maneuvers,
            "maneuver_counts": maneuver_counts,
        }

    def _validate_split_output(self, df: pd.DataFrame, split_name: str) -> bool:
        """Validate generated split manifest before writing it to disk."""
        if len(df) == 0:
            logger.error(f"{split_name}: empty split dataframe")
            return False

        required_cols = [
            "sample_id",
            "episode",
            "image0",
            "image1",
            "flow_gt",
            "fx",
            "fy",
            "ox",
            "oy",
            "tx",
            "ty",
            "tz",
            "rx",
            "ry",
            "rz",
        ]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            logger.error(f"{split_name}: missing required output columns: {missing}")
            return False

        num_cols = ["fx", "fy", "ox", "oy", "tx", "ty", "tz", "rx", "ry", "rz"]
        vals = df[num_cols].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            logger.error(f"{split_name}: non-finite values found in numeric output columns")
            return False

        if "frame0" not in df.columns or "frame1" not in df.columns:
            logger.error(f"{split_name}: missing frame0/frame1 columns required for pair validation")
            return False

        ep_cache: dict[str, dict[str, object]] = {}
        split_flow_dir = (self.output_dir / split_name / "flows").resolve()

        for row in df.itertuples(index=False):
            ep = str(getattr(row, "episode"))
            frame0 = int(getattr(row, "frame0"))
            frame1 = int(getattr(row, "frame1"))
            image0_path = Path(str(getattr(row, "image0"))).resolve()
            image1_path = Path(str(getattr(row, "image1"))).resolve()
            flow_str = str(getattr(row, "flow_gt"))
            flow_path = Path(flow_str).resolve() if flow_str.strip() else Path("")

            if ep not in ep_cache:
                ep_dir = (self.dataset_dir / ep).resolve()
                frames_path = ep_dir / "frames.csv"
                camera_path = ep_dir / "camera.json"
                if not ep_dir.exists() or not frames_path.exists() or not camera_path.exists():
                    logger.error(f"{split_name}: missing raw episode references for {ep}")
                    return False

                frames_df = pd.read_csv(frames_path)
                pos_cols, quat_cols = self._select_pose_columns(frames_df)
                frame_ids = frames_df["frame_id"].to_numpy(dtype=np.int64)
                if frame_ids.size != np.unique(frame_ids).size:
                    logger.error(f"{split_name}: duplicate frame_id entries in raw {ep}/frames.csv")
                    return False
                frame_to_idx = {int(fid): int(i) for i, fid in enumerate(frame_ids.tolist())}

                with camera_path.open("r", encoding="utf-8") as f:
                    cam = json.load(f).get("intrinsics", {})
                fx_raw = float(cam.get("fx", 0.0))
                fy_raw = float(cam.get("fy", 0.0))
                ox_raw = float(cam.get("ox", 0.0))
                oy_raw = float(cam.get("oy", 0.0))

                ep_cache[ep] = {
                    "ep_dir": ep_dir,
                    "frames_df": frames_df,
                    "frame_to_idx": frame_to_idx,
                    "pos_cols": pos_cols,
                    "quat_cols": quat_cols,
                    "fx_raw": fx_raw,
                    "fy_raw": fy_raw,
                    "ox_raw": ox_raw,
                    "oy_raw": oy_raw,
                }

            cache = ep_cache[ep]
            ep_dir = cache["ep_dir"]
            frames_df = cache["frames_df"]
            frame_to_idx = cache["frame_to_idx"]
            pos_cols = cache["pos_cols"]
            quat_cols = cache["quat_cols"]

            idx0 = frame_to_idx.get(frame0)
            idx1 = frame_to_idx.get(frame1)
            if idx0 is None or idx1 is None:
                logger.error(f"{split_name}: pair references missing raw frame ids in {ep}: {frame0}->{frame1}")
                return False
            if int(idx1) <= int(idx0):
                logger.error(f"{split_name}: non-forward frame order in {ep}: {frame0}->{frame1}")
                return False
            if self.stride == 1 and int(idx1) != int(idx0) + 1:
                logger.error(
                    f"{split_name}: non-consecutive raw frame rows for stride=1 in {ep}: "
                    f"frame {frame0} (idx={idx0}) -> {frame1} (idx={idx1})"
                )
                return False
            if self.stride == 1 and frame1 != frame0 + 1:
                logger.error(
                    f"{split_name}: non-consecutive frame ids for stride=1 in {ep}: "
                    f"{frame0}->{frame1}"
                )
                return False

            expected_img0 = (ep_dir / "images" / f"frame_{frame0:06d}.png").resolve()
            expected_img1 = (ep_dir / "images" / f"frame_{frame1:06d}.png").resolve()
            if image0_path != expected_img0 or image1_path != expected_img1:
                logger.error(
                    f"{split_name}: stale/mismatched image reference in {ep}: "
                    f"got ({image0_path.name},{image1_path.name}) expected "
                    f"({expected_img0.name},{expected_img1.name})"
                )
                return False
            if not image0_path.exists() or not image1_path.exists():
                logger.error(f"{split_name}: missing image files for {ep} pair {frame0}->{frame1}")
                return False

            if self.require_ground_truth_flow:
                if not flow_str.strip() or not flow_path.exists():
                    logger.error(f"{split_name}: missing generated flow file: {flow_str}")
                    return False
                try:
                    flow_arr = self._load_flow_hw2(flow_path)
                except Exception as e:
                    logger.error(f"{split_name}: failed reading flow file {flow_path.name} ({e})")
                    return False
                if not np.all(np.isfinite(flow_arr)):
                    logger.error(f"{split_name}: non-finite values in flow file {flow_path.name}")
                    return False

                raw_flow_dir = (ep_dir / "flows").resolve()
                if flow_path.parent == raw_flow_dir:
                    expected_flow_file = str(frames_df.iloc[int(idx1)].get("flow_file", "")).strip()
                    if expected_flow_file:
                        expected_flow = (raw_flow_dir / expected_flow_file).resolve()
                        if flow_path != expected_flow:
                            logger.error(
                                f"{split_name}: flow-file mismatch in {ep} pair {frame0}->{frame1}: "
                                f"got {flow_path.name}, expected {expected_flow.name}"
                            )
                            return False
                elif flow_path.parent != split_flow_dir:
                    logger.error(
                        f"{split_name}: flow file for {ep} pair {frame0}->{frame1} points to unexpected directory: "
                        f"{flow_path.parent}"
                    )
                    return False

            # Verify pose labels align with the exact raw pair.
            rel_expected = self._compute_relative_pose_6d(
                frames_df=frames_df,
                idx0=int(idx0),
                idx1=int(idx1),
                pos_cols=pos_cols,
                quat_cols=quat_cols,
            )
            rel_manifest = np.array(
                [
                    float(getattr(row, "tx")),
                    float(getattr(row, "ty")),
                    float(getattr(row, "tz")),
                    float(getattr(row, "rx")),
                    float(getattr(row, "ry")),
                    float(getattr(row, "rz")),
                ],
                dtype=np.float64,
            )
            if not np.allclose(rel_manifest, rel_expected.astype(np.float64), rtol=1e-4, atol=1e-4):
                logger.error(
                    f"{split_name}: pose-label mismatch in {ep} pair {frame0}->{frame1} "
                    f"(manifest vs recomputed raw pose)"
                )
                return False

            # Verify intrinsics are consistent with raw camera intrinsics and resize.
            source_w = int(round(float(getattr(row, "source_width", self.image_width))))
            source_h = int(round(float(getattr(row, "source_height", self.image_height))))
            target_w = int(round(float(getattr(row, "target_width", self.image_width))))
            target_h = int(round(float(getattr(row, "target_height", self.image_height))))
            exp_fx, exp_fy, exp_ox, exp_oy = self._scaled_intrinsics(
                fx=float(cache["fx_raw"]),
                fy=float(cache["fy_raw"]),
                ox=float(cache["ox_raw"]),
                oy=float(cache["oy_raw"]),
                source_w=source_w,
                source_h=source_h,
                target_w=target_w,
                target_h=target_h,
            )
            intr_manifest = np.array(
                [
                    float(getattr(row, "fx")),
                    float(getattr(row, "fy")),
                    float(getattr(row, "ox")),
                    float(getattr(row, "oy")),
                ],
                dtype=np.float64,
            )
            intr_expected = np.array([exp_fx, exp_fy, exp_ox, exp_oy], dtype=np.float64)
            if not np.allclose(intr_manifest, intr_expected, rtol=1e-5, atol=1e-3):
                logger.error(
                    f"{split_name}: intrinsics mismatch in {ep} pair {frame0}->{frame1} "
                    f"(manifest={intr_manifest.tolist()} expected={intr_expected.tolist()})"
                )
                return False

        if split_name == "val" and self.min_direction_pairs_per_episode > 0:
            rel_t = df[["tx", "ty", "tz"]].to_numpy(dtype=np.float64)
            norms = np.linalg.norm(rel_t, axis=1)
            threshold = float(max(self.min_translation_norm_m, 0.0))
            valid_mask = norms > threshold
            per_ep_counts = {}
            for ep, keep in zip(df["episode"].astype(str).tolist(), valid_mask.tolist()):
                per_ep_counts.setdefault(ep, 0)
                if keep:
                    per_ep_counts[ep] += 1
            bad = [
                f"{ep}({count})"
                for ep, count in sorted(per_ep_counts.items())
                if count < self.min_direction_pairs_per_episode
            ]
            if bad:
                logger.error(
                    f"{split_name}: episodes below min_direction_pairs_per_episode="
                    f"{self.min_direction_pairs_per_episode} at threshold={threshold:.3f} m: {bad}"
                )
                return False

        return True

    @staticmethod
    def _clear_split_outputs(output_dir: Path) -> None:
        for stale in (output_dir / "pairs.csv", output_dir / "summary.json"):
            if stale.exists():
                stale.unlink()
        # Remove old sequence artifacts from previous pipeline revisions.
        for stale_npz in output_dir.glob("sequence_*.npz"):
            stale_npz.unlink()
        flows_dir = output_dir / "flows"
        if flows_dir.exists():
            for stale_flow in flows_dir.glob("*.npy"):
                stale_flow.unlink()

    def _process_episode(self, ep_dir: Path, start_idx: int, split_flow_dir: Path) -> Tuple[List[dict], int]:
        frames_df = pd.read_csv(ep_dir / "frames.csv")
        if len(frames_df) < max(2, self.min_episode_samples):
            return [], start_idx

        images_dir = ep_dir / "images"
        flows_dir = ep_dir / "flows"
        depths_dir = ep_dir / "depths"
        with (ep_dir / "camera.json").open("r", encoding="utf-8") as f:
            camera_data = json.load(f)
        intr = camera_data.get("intrinsics", {})
        pos_cols, quat_cols = self._select_pose_columns(frames_df)

        # Infer source image size either from camera metadata or first frame.
        source_w = int(round(float(intr.get("width", 0))))
        source_h = int(round(float(intr.get("height", 0))))
        if source_w <= 0 or source_h <= 0:
            first_frame = images_dir / f"frame_{int(frames_df.iloc[0]['frame_id']):06d}.png"
            with Image.open(first_frame) as img:
                source_w, source_h = img.size

        fx_raw = float(intr.get("fx", 0.0))
        fy_raw = float(intr.get("fy", 0.0))
        ox_raw = float(intr.get("ox", (source_w - 1.0) * 0.5))
        oy_raw = float(intr.get("oy", (source_h - 1.0) * 0.5))
        fx, fy, ox, oy = self._scaled_intrinsics(
            fx=fx_raw,
            fy=fy_raw,
            ox=ox_raw,
            oy=oy_raw,
            source_w=source_w,
            source_h=source_h,
            target_w=self.image_width,
            target_h=self.image_height,
        )

        records: list[dict] = []
        sample_idx = start_idx
        for i in range(0, len(frames_df) - 1, self.stride):
            row0 = frames_df.iloc[i]
            row1 = frames_df.iloc[i + 1]

            frame0 = int(row0["frame_id"])
            frame1 = int(row1["frame_id"])
            if self.stride == 1 and frame1 != frame0 + 1:
                continue
            image0 = (images_dir / f"frame_{frame0:06d}.png").resolve()
            image1 = (images_dir / f"frame_{frame1:06d}.png").resolve()
            if not image0.exists() or not image1.exists():
                continue

            flow_path = self._resolve_flow_path_for_pair(
                row0=row0,
                row1=row1,
                flow_dir=flows_dir,
                depth_dir=depths_dir,
                split_flow_dir=split_flow_dir,
                sample_id=sample_idx,
                pos_cols=pos_cols,
                quat_cols=quat_cols,
                fx=float(fx_raw),
                fy=float(fy_raw),
                ox=float(ox_raw),
                oy=float(oy_raw),
            )
            if self.require_ground_truth_flow and flow_path is None:
                self.skipped_missing_flow += 1
                continue

            rel_pose = self._compute_relative_pose_6d(
                frames_df=frames_df,
                idx0=i,
                idx1=i + 1,
                pos_cols=pos_cols,
                quat_cols=quat_cols,
            )
            if not self._within_relative_motion_limits(rel_pose):
                continue

            t0 = pd.to_numeric(row0["timestamp"], errors="coerce")
            t1 = pd.to_numeric(row1["timestamp"], errors="coerce")
            dt_sec = float(max(t1 - t0, 0.0)) if np.isfinite(t0) and np.isfinite(t1) else float("nan")

            records.append(
                {
                    "sample_id": int(sample_idx),
                    "episode": str(ep_dir.name),
                    "frame0": int(frame0),
                    "frame1": int(frame1),
                    "image0": str(image0),
                    "image1": str(image1),
                    "flow_gt": str(flow_path) if flow_path is not None else "",
                    "fx": float(fx),
                    "fy": float(fy),
                    "ox": float(ox),
                    "oy": float(oy),
                    "source_width": int(source_w),
                    "source_height": int(source_h),
                    "target_width": int(self.image_width),
                    "target_height": int(self.image_height),
                    "tx": float(rel_pose[0]),
                    "ty": float(rel_pose[1]),
                    "tz": float(rel_pose[2]),
                    "rx": float(rel_pose[3]),
                    "ry": float(rel_pose[4]),
                    "rz": float(rel_pose[5]),
                    "dt_sec": float(dt_sec),
                }
            )
            sample_idx += 1

        return records, sample_idx

    @staticmethod
    def _row_pose(
        row: pd.Series,
        pos_cols: tuple[str, str, str],
        quat_cols: tuple[str, str, str, str],
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = np.array([row[pos_cols[0]], row[pos_cols[1]], row[pos_cols[2]]], dtype=np.float64)
        quat = np.array([row[quat_cols[0]], row[quat_cols[1]], row[quat_cols[2]], row[quat_cols[3]]], dtype=np.float64)
        qn = float(np.linalg.norm(quat))
        if not np.isfinite(qn) or qn < 1e-12:
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        else:
            quat = quat / qn
        return pos, quat

    @staticmethod
    def _load_flow_hw2(flow_path: Path) -> np.ndarray:
        flow_arr = np.asarray(np.load(flow_path), dtype=np.float32)
        if flow_arr.ndim != 3:
            raise ValueError(f"Expected 3D flow array, got shape {flow_arr.shape}")
        if flow_arr.shape[-1] == 2:
            return flow_arr
        if flow_arr.shape[0] == 2:
            return np.transpose(flow_arr, (1, 2, 0))
        raise ValueError(f"Unexpected flow shape {flow_arr.shape}; expected HxWx2 or 2xHxW")

    def _resolve_flow_path_for_pair(
        self,
        row0: pd.Series,
        row1: pd.Series,
        flow_dir: Path,
        depth_dir: Path,
        split_flow_dir: Path,
        sample_id: int,
        pos_cols: tuple[str, str, str],
        quat_cols: tuple[str, str, str, str],
        fx: float,
        fy: float,
        ox: float,
        oy: float,
    ) -> Path | None:
        if not self.require_ground_truth_flow:
            return None

        if self.flow_supervision_mode in {"episode_flow", "auto"}:
            # Flow corresponds to motion between consecutive captured frames.
            # Use row1 flow to align with pair (frame_i -> frame_{i+1}).
            flow_file = str(row1.get("flow_file", "")).strip()
            if flow_file:
                flow_path = flow_dir / flow_file
                if flow_path.exists():
                    try:
                        flow_hw2 = self._load_flow_hw2(flow_path)
                        if self.flow_supervision_mode == "auto":
                            if np.any(np.abs(flow_hw2[:, :, 1]) > 1e-6):
                                return flow_path.resolve()
                        else:
                            return flow_path.resolve()
                    except Exception:
                        if self.flow_supervision_mode == "episode_flow":
                            return None
                if self.flow_supervision_mode == "episode_flow":
                    return None
            elif self.flow_supervision_mode == "episode_flow":
                return None

        if self.flow_supervision_mode in {"depth_pose", "auto"}:
            depth_file = str(row0.get("depth_file", "")).strip()
            if not depth_file:
                return None
            depth_path = depth_dir / depth_file
            if not depth_path.exists():
                return None

            try:
                depth = np.asarray(np.load(depth_path), dtype=np.float32)
            except Exception:
                return None
            if depth.ndim != 2:
                return None

            p0, q0 = self._row_pose(row0, pos_cols=pos_cols, quat_cols=quat_cols)
            p1, q1 = self._row_pose(row1, pos_cols=pos_cols, quat_cols=quat_cols)

            flow_hw2 = self._synthesize_flow_from_depth_pose(
                depth0=depth,
                p0=p0,
                q0=q0,
                p1=p1,
                q1=q1,
                fx=fx,
                fy=fy,
                ox=ox,
                oy=oy,
            )
            out_path = (split_flow_dir / f"flow_{int(sample_id):09d}.npy").resolve()
            np.save(out_path, flow_hw2.astype(np.float32))
            return out_path

        return None

    def _synthesize_flow_from_depth_pose(
        self,
        depth0: np.ndarray,
        p0: np.ndarray,
        q0: np.ndarray,
        p1: np.ndarray,
        q1: np.ndarray,
        fx: float,
        fy: float,
        ox: float,
        oy: float,
    ) -> np.ndarray:
        """
        Synthesize dense optical flow from frame0 depth and camera poses.

        AirSim camera frame is treated as x-forward, y-right, z-down.
        Projection:
          u = fx * (Y / X) + ox
          v = fy * (Z / X) + oy
        """
        depth = np.asarray(depth0, dtype=np.float64)
        if depth.ndim != 2:
            raise ValueError(f"Expected depth shape HxW, got {depth.shape}")
        h, w = depth.shape

        u, v = np.meshgrid(
            np.arange(w, dtype=np.float64),
            np.arange(h, dtype=np.float64),
        )
        valid = (
            np.isfinite(depth)
            & (depth > float(self.min_depth_m))
            & (depth < float(self.max_depth_m))
        )
        # Back-project from image plane to frame0 camera coordinates (x-forward).
        x0 = depth
        y0 = ((u - float(ox)) / max(float(fx), 1e-9)) * depth
        z0 = ((v - float(oy)) / max(float(fy), 1e-9)) * depth
        pts0 = np.stack([x0, y0, z0], axis=-1).reshape(-1, 3)

        r_w0 = quat_to_rotmat(q0)
        r_w1 = quat_to_rotmat(q1)

        world = pts0 @ r_w0.T + p0.reshape(1, 3)
        pts1 = (world - p1.reshape(1, 3)) @ r_w1

        x1 = pts1[:, 0].reshape(h, w)
        y1 = pts1[:, 1].reshape(h, w)
        z1 = pts1[:, 2].reshape(h, w)

        valid = valid & np.isfinite(x1) & np.isfinite(y1) & np.isfinite(z1) & (x1 > self.min_projected_x_m)
        u1 = (float(fx) * (y1 / np.maximum(x1, self.min_projected_x_m))) + float(ox)
        v1 = (float(fy) * (z1 / np.maximum(x1, self.min_projected_x_m))) + float(oy)

        flow_u = u1 - u
        flow_v = v1 - v
        flow = np.stack([flow_u, flow_v], axis=-1).astype(np.float32)
        flow[~valid] = 0.0
        return flow

    def _select_pose_columns(self, frames_df: pd.DataFrame) -> tuple[tuple[str, str, str], tuple[str, str, str, str]]:
        cam_pos = ("cam_pos_x", "cam_pos_y", "cam_pos_z")
        cam_quat = ("cam_q_x", "cam_q_y", "cam_q_z", "cam_q_w")
        has_camera_pose = all(col in frames_df.columns for col in (*cam_pos, *cam_quat))
        if self.prefer_camera_pose_labels and has_camera_pose:
            return cam_pos, cam_quat
        return ("pos_x", "pos_y", "pos_z"), ("q_x", "q_y", "q_z", "q_w")

    @staticmethod
    def _scaled_intrinsics(
        fx: float,
        fy: float,
        ox: float,
        oy: float,
        source_w: int,
        source_h: int,
        target_w: int,
        target_h: int,
    ) -> tuple[float, float, float, float]:
        sx = float(target_w) / float(max(source_w, 1))
        sy = float(target_h) / float(max(source_h, 1))
        return float(fx * sx), float(fy * sy), float(ox * sx), float(oy * sy)

    @staticmethod
    def _compute_relative_pose_6d(
        frames_df: pd.DataFrame,
        idx0: int,
        idx1: int,
        pos_cols: tuple[str, str, str],
        quat_cols: tuple[str, str, str, str],
    ) -> np.ndarray:
        row0 = frames_df.iloc[idx0]
        row1 = frames_df.iloc[idx1]
        # Relative motion labels are computed from pose-to-pose geometry only
        # (not scaled by dt). Reuse row-pose normalization for robust quaternions.
        p0, q0 = VOPreprocessor._row_pose(row0, pos_cols=pos_cols, quat_cols=quat_cols)
        p1, q1 = VOPreprocessor._row_pose(row1, pos_cols=pos_cols, quat_cols=quat_cols)

        rel_t, rel_q = relative_pose((p0, q0), (p1, q1))
        rel_r = quat_to_rotvec(rel_q)
        return np.concatenate([rel_t, rel_r], axis=0).astype(np.float32)

    def _within_relative_motion_limits(self, rel_pose_6d: np.ndarray) -> bool:
        rel_t = np.asarray(rel_pose_6d[:3], dtype=np.float64)
        rel_r = np.asarray(rel_pose_6d[3:], dtype=np.float64)
        trans_norm = float(np.linalg.norm(rel_t))

        if self.min_translation_norm_m > 0.0 and trans_norm < self.min_translation_norm_m:
            self.filtered_by_min_translation += 1
            return False

        if self.max_rel_translation_m > 0.0:
            if trans_norm > self.max_rel_translation_m:
                self.filtered_by_translation += 1
                return False

        if self.max_rel_rotation_deg > 0.0:
            rot_deg = float(np.degrees(np.linalg.norm(rel_r)))
            if rot_deg > self.max_rel_rotation_deg:
                self.filtered_by_rotation += 1
                return False

        return True
