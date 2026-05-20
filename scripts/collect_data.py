#!/usr/bin/env python3
"""Data collection script for AirSim."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vonet.collection.collector import DataCollector
from vonet.config.config_manager import ConfigManager
from vonet.utils.logging_utils import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect flight data from AirSim")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data_collections.yaml"),
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()

    config = ConfigManager(args.config)

    log_file = Path(config.get("logging.log_file", "logs/data_collection.log"))
    logger = setup_logging(
        level=config.get("logging.level", "INFO"),
        log_file=log_file,
    )
    logger.info(f"Configuration loaded from {args.config}")

    try:
        collector = DataCollector(
            airsim_ip=config.get("airsim.ip", "127.0.0.1"),
            airsim_port=config.get("airsim.port", 41451),
            output_dir=Path(config.get("collection.output_dir", "outputs/datasets")),
            clear_existing_data=bool(config.get("collection.clear_existing_data", False)),
            vehicle_name=config.get("airsim.vehicle_name", ""),
            camera_name=config.get("airsim.camera_name", "0"),
            image_rate=config.get("airsim.image_rate", 10.0),
            enforce_maneuver_coverage=bool(config.get("collection.enforce_maneuver_coverage", True)),
            maneuver_types=config.get("collection.maneuver_types", None),
            shuffle_maneuver_schedule=bool(config.get("collection.shuffle_maneuver_schedule", True)),
            random_seed=config.get("collection.random_seed", 42),
            maneuver_direction_policy=str(config.get("collection.maneuver_direction_policy", "canonical")),
            max_velocity_mps=float(config.get("collection.max_velocity_mps", 4.0)),
            max_angular_velocity_deg=float(config.get("collection.max_angular_velocity_deg", 30.0)),
            command_period_sec=float(config.get("collection.command_period_sec", 0.05)),
            linear_accel_limit_mps2=float(config.get("collection.linear_accel_limit_mps2", 3.0)),
            vertical_accel_limit_mps2=float(config.get("collection.vertical_accel_limit_mps2", 2.0)),
            yaw_accel_limit_degps2=float(config.get("collection.yaw_accel_limit_degps2", 45.0)),
            use_roll_pitch_commands=bool(config.get("collection.use_roll_pitch_commands", False)),
            max_roll_pitch_deg=float(config.get("collection.max_roll_pitch_deg", 12.0)),
            roll_pitch_accel_limit_degps=float(config.get("collection.roll_pitch_accel_limit_degps", 60.0)),
            command_frame=str(config.get("collection.command_frame", "body")),
            planar_altitude_hold=bool(config.get("collection.planar_altitude_hold", False)),
            takeoff_altitude_m=float(config.get("collection.takeoff_altitude_m", -2.0)),
            randomize_start_pose=bool(config.get("collection.randomize_start_pose", False)),
            start_xy_jitter_m=float(config.get("collection.start_xy_jitter_m", 0.0)),
            start_yaw_jitter_deg=float(config.get("collection.start_yaw_jitter_deg", 0.0)),
            capture_ground_truth_flow=bool(config.get("collection.capture_ground_truth_flow", True)),
            flow_supervision_mode=str(config.get("collection.flow_supervision_mode", "depth_pose")),
        )
    except Exception as e:
        logger.error(f"Failed to initialize DataCollector: {e}")
        return 1

    num_episodes = config.get("collection.num_episodes", 10)
    max_duration = config.get("collection.max_duration_per_episode", 60.0)

    summary = collector.collect_episodes(
        num_episodes=num_episodes,
        max_duration_per_episode=max_duration,
    )

    if summary["failed"] > 0:
        logger.error(f"Collection completed with failures: {summary['failed']}/{summary['total']} episodes failed")
        return 1

    logger.info("Collection completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
