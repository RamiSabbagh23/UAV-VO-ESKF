#!/usr/bin/env python3
"""Preprocessing script for visual odometry."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vonet.config.config_manager import ConfigManager
from vonet.preprocessing.preprocessor import VOPreprocessor
from vonet.utils.logging_utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Preprocess dataset for VO training")
    parser.add_argument("--config", type=Path, default="configs/data_process.yaml")
    args = parser.parse_args()

    config = ConfigManager(args.config)

    log_file = Path(config.get("logging.log_file", "logs/data_preprocess.log"))
    logger = setup_logging(level=config.get("logging.level", "INFO"), log_file=log_file)
    logger.info(f"Configuration loaded from {args.config}")

    flow_params = config.get("preprocessing.flow_params", {})
    if not isinstance(flow_params, dict):
        logger.warning("preprocessing.flow_params is not a dictionary. Using defaults.")
        flow_params = {}
    min_translation_norm_m = config.get(
        "preprocessing.min_translation_norm_m",
        config.get("preprocessing.min_rel_translation_m", 0.0),
    )

    preprocessor = VOPreprocessor(
        dataset_dir=Path(config.get("dataset.input_dir", "outputs/datasets")),
        output_dir=Path(config.get("dataset.output_dir", "outputs/processed")),
        stride=config.get("preprocessing.stride", 2),
        train_split=config.get("preprocessing.train_split", 0.8),
        split_mode=config.get("preprocessing.split_mode", "episode"),
        random_seed=config.get("preprocessing.random_seed", 42),
        min_episode_samples=config.get("preprocessing.min_episode_samples", 10),
        min_val_episodes=config.get("preprocessing.min_val_episodes", 1),
        exclude_collision_episodes=config.get("preprocessing.exclude_collision_episodes", True),
        min_translation_norm_m=min_translation_norm_m,
        min_rel_translation_m=config.get("preprocessing.min_rel_translation_m", 0.0),
        max_rel_translation_m=config.get("preprocessing.max_rel_translation_m", 0.0),
        max_rel_rotation_deg=config.get("preprocessing.max_rel_rotation_deg", 0.0),
        sequence_length=config.get("preprocessing.sequence_length", 2),
        image_height=config.get("preprocessing.image_height", 144),
        image_width=config.get("preprocessing.image_width", 256),
        require_ground_truth_flow=config.get("preprocessing.require_ground_truth_flow", True),
        prefer_camera_pose_labels=config.get("preprocessing.prefer_camera_pose_labels", True),
        flow_supervision_mode=config.get("preprocessing.flow_supervision_mode", "auto"),
        min_depth_m=config.get("preprocessing.min_depth_m", 0.1),
        max_depth_m=config.get("preprocessing.max_depth_m", 200.0),
        min_projected_x_m=config.get("preprocessing.min_projected_x_m", 0.05),
        input_mode=config.get("preprocessing.input_mode", "optical_flow"),
        flow_clip=config.get("preprocessing.flow_clip", 60.0),
        flow_normalize=config.get("preprocessing.flow_normalize", True),
        flow_params=flow_params,
        min_direction_pairs_per_episode=config.get("preprocessing.min_direction_pairs_per_episode", 0),
        show_progress_bar=config.get("preprocessing.show_progress_bar", True),
        use_exhaustive_motion_balanced_split=config.get(
            "preprocessing.use_exhaustive_motion_balanced_split",
            True,
        ),
    )

    success = preprocessor.preprocess_dataset(validate_first=config.get("validation.validate_first", True))
    if not success:
        logger.error("Preprocessing failed")
        return 1

    logger.info("Preprocessing completed")
    return 0


if __name__ == "__main__":
    exit(main())
