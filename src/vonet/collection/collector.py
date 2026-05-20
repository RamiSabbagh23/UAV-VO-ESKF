"""Data collection from AirSim."""

from __future__ import annotations

import random
import shutil
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from vonet.airsim.client import AirSimClient, AirSimClientError
from vonet.utils.file_utils import ensure_dir, save_image, save_metadata
from vonet.utils.logging_utils import get_logger
from vonet.utils.types import EpisodeMetadata

logger = get_logger(__name__)


class ManeuverGenerator:
    """Generates randomized UAV maneuvers."""

    MANEUVER_TYPES = [
        "hover",
        "straight_line_slow",
        "straight_line_fast",
        "forward_motion",
        "lateral_motion",
        "pitch_excitation",
        "roll_excitation",
        "pitch_roll_coupled",
        "curved_motion_slow",
        "curved_motion_fast",
        "vertical_ascent",
        "vertical_descent",
        "yaw_in_place",
        "yaw_while_translating",
        "mixed_transition",
    ]

    def __init__(
        self,
        max_velocity: float = 4.0,
        max_angular_velocity_deg: float = 30.0,
        direction_policy: str = "canonical",
    ):
        self.max_velocity = max_velocity
        self.max_angular_velocity_deg = max_angular_velocity_deg
        policy = str(direction_policy).strip().lower()
        if policy not in {"canonical", "random", "balanced"}:
            raise ValueError(
                f"Unsupported direction_policy={direction_policy}. "
                "Use one of: canonical, random, balanced."
            )
        self.direction_policy = policy

    @staticmethod
    def _normalize_sign(sign: float | None) -> float | None:
        if sign is None:
            return None
        return 1.0 if float(sign) >= 0.0 else -1.0

    def _sample_sign(self, override: float | None = None) -> float:
        sign = self._normalize_sign(override)
        if sign is not None:
            return sign
        return 1.0 if self.direction_policy in {"canonical", "balanced"} else float(random.choice([-1.0, 1.0]))

    def _sample_vertical_sign(self, override: float | None = None) -> float:
        return self._sample_sign(override=override)

    def _sample_signed_component(self, max_abs: float, sign: float | None = None) -> float:
        """Sample a bounded component with optional enforced sign."""
        max_abs = float(max(0.0, max_abs))
        sign_n = self._normalize_sign(sign)
        if sign_n is None:
            return float(random.uniform(-max_abs, max_abs))
        return float(sign_n * random.uniform(0.0, max_abs))

    def _sample_planar_velocity(
        self,
        min_frac: float,
        max_frac: float,
        direction_sign: float | None = None,
    ) -> tuple:
        speed = random.uniform(self.max_velocity * min_frac, self.max_velocity * max_frac)
        sign = self._normalize_sign(direction_sign)
        if sign is not None:
            angle = random.uniform(0.0, 0.25 * np.pi)
            if sign < 0.0:
                angle += np.pi
            return float(speed * np.cos(angle)), float(speed * np.sin(angle))

        # Canonical policy keeps motion in a consistent directional quadrant to
        # avoid sign-flip ambiguity across episodes.
        if self.direction_policy in {"canonical", "balanced"}:
            angle = random.uniform(0.0, 0.5 * np.pi)
        else:
            angle = random.uniform(0.0, 2.0 * np.pi)
        return float(speed * np.cos(angle)), float(speed * np.sin(angle))

    def sample_maneuver(
        self,
        maneuver: Optional[str] = None,
        direction_sign: float | None = None,
        vertical_sign: float | None = None,
        yaw_sign: float | None = None,
    ) -> tuple:
        maneuver_type = maneuver if maneuver in self.MANEUVER_TYPES else random.choice(self.MANEUVER_TYPES)
        max_vertical_speed = max(0.4, min(1.5, 0.30 * self.max_velocity))
        direction_sign = self._normalize_sign(direction_sign)
        vertical_sign = self._normalize_sign(vertical_sign)
        yaw_sign = self._normalize_sign(yaw_sign)

        if maneuver_type == "hover":
            return (maneuver_type, random.uniform(1, 3), 0.0, 0.0, 0.0, 0.0)

        elif maneuver_type == "straight_line_slow":
            vx, vy = self._sample_planar_velocity(0.10, 0.30, direction_sign=direction_sign)
            vz = self._sample_vertical_sign(vertical_sign) * random.uniform(0.0, 0.15)
            return (maneuver_type, random.uniform(2, 4), vx, vy, vz, 0.0)

        elif maneuver_type == "straight_line_fast":
            vx, vy = self._sample_planar_velocity(0.35, 0.70, direction_sign=direction_sign)
            vz = self._sample_vertical_sign(vertical_sign) * random.uniform(0.0, 0.20)
            return (maneuver_type, random.uniform(3, 5), vx, vy, vz, 0.0)

        elif maneuver_type == "forward_motion":
            # Keep "forward_motion" strictly forward to avoid direction-label
            # ambiguity across episodes when training translation direction.
            vx = self._sample_sign(direction_sign) * random.uniform(self.max_velocity * 0.30, self.max_velocity * 0.65)
            vy = 0.0
            return (maneuver_type, random.uniform(2, 4), vx, vy, 0.0, 0.0)

        elif maneuver_type == "lateral_motion":
            vx = 0.0
            direction = self._sample_sign(direction_sign)
            vy = direction * random.uniform(self.max_velocity * 0.30, self.max_velocity * 0.65)
            return (maneuver_type, random.uniform(2, 4), vx, vy, 0.0, 0.0)

        elif maneuver_type == "pitch_excitation":
            # Dominant forward/backward command to excite pitch response.
            direction = self._sample_sign(direction_sign)
            vx = direction * random.uniform(self.max_velocity * 0.30, self.max_velocity * 0.70)
            vy = self._sample_signed_component(self.max_velocity * 0.08, sign=direction_sign)
            vz = self._sample_vertical_sign(vertical_sign) * random.uniform(0.0, 0.15)
            yaw_rate = self._sample_sign(yaw_sign) * random.uniform(
                0.0,
                0.15 * self.max_angular_velocity_deg,
            )
            return (maneuver_type, random.uniform(2, 4), vx, vy, vz, yaw_rate)

        elif maneuver_type == "roll_excitation":
            # Dominant lateral command to excite roll response.
            direction = self._sample_sign(direction_sign)
            vx = self._sample_signed_component(self.max_velocity * 0.08, sign=direction_sign)
            vy = direction * random.uniform(self.max_velocity * 0.30, self.max_velocity * 0.70)
            vz = self._sample_vertical_sign(vertical_sign) * random.uniform(0.0, 0.15)
            yaw_rate = self._sample_sign(yaw_sign) * random.uniform(
                0.0,
                0.15 * self.max_angular_velocity_deg,
            )
            return (maneuver_type, random.uniform(2, 4), vx, vy, vz, yaw_rate)

        elif maneuver_type == "pitch_roll_coupled":
            # Simultaneous pitch + roll excitation with moderate yaw.
            vx, vy = self._sample_planar_velocity(0.30, 0.65, direction_sign=direction_sign)
            vz = self._sample_vertical_sign(vertical_sign) * random.uniform(0.0, 0.20)
            yaw_rate = self._sample_sign(yaw_sign) * random.uniform(
                0.0,
                0.30 * self.max_angular_velocity_deg,
            )
            return (maneuver_type, random.uniform(2, 5), vx, vy, vz, yaw_rate)

        elif maneuver_type == "curved_motion_slow":
            vx, vy = self._sample_planar_velocity(0.18, 0.40, direction_sign=direction_sign)
            yaw_rate = self._sample_sign(yaw_sign if yaw_sign is not None else direction_sign) * random.uniform(
                0.05 * self.max_angular_velocity_deg,
                0.25 * self.max_angular_velocity_deg,
            )
            return (maneuver_type, random.uniform(2, 4), vx, vy, 0.0, yaw_rate)

        elif maneuver_type == "curved_motion_fast":
            vx, vy = self._sample_planar_velocity(0.40, 0.65, direction_sign=direction_sign)
            yaw_rate = self._sample_sign(yaw_sign if yaw_sign is not None else direction_sign) * random.uniform(
                0.10 * self.max_angular_velocity_deg,
                0.45 * self.max_angular_velocity_deg,
            )
            return (maneuver_type, random.uniform(3, 6), vx, vy, 0.0, yaw_rate)

        elif maneuver_type == "vertical_ascent":
            # AirSim uses NED velocity convention, so ascent is negative vz.
            return (
                maneuver_type,
                random.uniform(2, 4),
                0.0,
                0.0,
                -random.uniform(0.25 * max_vertical_speed, max_vertical_speed),
                0.0,
            )

        elif maneuver_type == "vertical_descent":
            # AirSim uses NED velocity convention, so descent is positive vz.
            return (
                maneuver_type,
                random.uniform(2, 4),
                0.0,
                0.0,
                random.uniform(0.25 * max_vertical_speed, max_vertical_speed),
                0.0,
            )

        elif maneuver_type == "yaw_in_place":
            yaw_rate = self._sample_sign(yaw_sign if yaw_sign is not None else direction_sign) * random.uniform(
                0.10 * self.max_angular_velocity_deg,
                0.85 * self.max_angular_velocity_deg,
            )
            return (maneuver_type, random.uniform(1, 3), 0.0, 0.0, 0.0, yaw_rate)

        elif maneuver_type == "yaw_while_translating":
            vx = self._sample_sign(direction_sign) * random.uniform(self.max_velocity * 0.25, self.max_velocity * 0.55)
            vy = self._sample_signed_component(self.max_velocity * 0.20, sign=direction_sign)
            yaw_rate = self._sample_sign(yaw_sign if yaw_sign is not None else direction_sign) * random.uniform(
                0.0,
                0.60 * self.max_angular_velocity_deg,
            )
            return (maneuver_type, random.uniform(2, 4), vx, vy, 0.0, yaw_rate)

        else:  # mixed_transition
            vx, vy = self._sample_planar_velocity(0.25, 0.55, direction_sign=direction_sign)
            vz = self._sample_vertical_sign(vertical_sign) * random.uniform(
                0.10 * max_vertical_speed,
                0.80 * max_vertical_speed,
            )
            yaw_rate = self._sample_sign(yaw_sign if yaw_sign is not None else direction_sign) * random.uniform(
                0.10 * self.max_angular_velocity_deg,
                0.40 * self.max_angular_velocity_deg,
            )
            return (maneuver_type, random.uniform(2, 5), vx, vy, vz, yaw_rate)


class DataCollector:
    """Collects flight data from AirSim."""

    @staticmethod
    def _move_towards(current: float, target: float, max_step: float) -> float:
        delta = float(target) - float(current)
        if abs(delta) <= max_step:
            return float(target)
        return float(current + np.sign(delta) * max_step)

    def __init__(
        self,
        airsim_ip: str = "127.0.0.1",
        airsim_port: int = 41451,
        output_dir: Path = Path("outputs/datasets"),
        clear_existing_data: bool = False,
        vehicle_name: str = "",
        camera_name: str = "0",
        image_rate: float = 10.0,
        enforce_maneuver_coverage: bool = True,
        maneuver_types: Optional[List[str]] = None,
        shuffle_maneuver_schedule: bool = True,
        random_seed: Optional[int] = 42,
        maneuver_direction_policy: str = "canonical",
        max_velocity_mps: float = 4.0,
        max_angular_velocity_deg: float = 30.0,
        command_period_sec: float = 0.05,
        linear_accel_limit_mps2: float = 3.0,
        vertical_accel_limit_mps2: float = 2.0,
        yaw_accel_limit_degps2: float = 45.0,
        use_roll_pitch_commands: bool = False,
        max_roll_pitch_deg: float = 12.0,
        roll_pitch_accel_limit_degps: float = 60.0,
        command_frame: str = "body",
        planar_altitude_hold: bool = False,
        takeoff_altitude_m: float = -2.0,
        randomize_start_pose: bool = False,
        start_xy_jitter_m: float = 0.0,
        start_yaw_jitter_deg: float = 0.0,
        capture_ground_truth_flow: bool = True,
        flow_supervision_mode: str = "depth_pose",
    ):
        self.client = AirSimClient(ip=airsim_ip, port=airsim_port)
        output_dir = Path(output_dir)
        self.clear_existing_data = bool(clear_existing_data)
        if self.clear_existing_data and output_dir.exists():
            logger.warning(f"clear_existing_data=true -> deleting existing dataset directory: {output_dir}")
            shutil.rmtree(output_dir)
        self.output_dir = ensure_dir(output_dir)
        self.vehicle_name = vehicle_name
        self.camera_name = str(camera_name)
        self.image_rate = image_rate
        self.frame_interval = 1.0 / image_rate
        self.command_period_sec = max(0.02, float(command_period_sec))
        self.linear_accel_limit_mps2 = max(0.1, float(linear_accel_limit_mps2))
        self.vertical_accel_limit_mps2 = max(0.1, float(vertical_accel_limit_mps2))
        self.yaw_accel_limit_degps2 = max(1.0, float(yaw_accel_limit_degps2))
        self.use_roll_pitch_commands = bool(use_roll_pitch_commands)
        self.max_roll_pitch_deg = max(0.0, float(max_roll_pitch_deg))
        self.roll_pitch_accel_limit_degps = max(1.0, float(roll_pitch_accel_limit_degps))
        command_frame_mode = str(command_frame).strip().lower()
        if command_frame_mode not in {"body", "world"}:
            raise ValueError(f"Unsupported command_frame={command_frame}. Use one of: body, world.")
        self.command_frame = command_frame_mode
        self.planar_altitude_hold = bool(planar_altitude_hold)
        self.takeoff_altitude_m = float(takeoff_altitude_m)
        self.randomize_start_pose = bool(randomize_start_pose)
        requested_xy_jitter = float(max(0.0, start_xy_jitter_m))
        self.start_xy_jitter_m = float(min(requested_xy_jitter, 10.0))
        if requested_xy_jitter > 10.0:
            logger.warning(
                f"start_xy_jitter_m={requested_xy_jitter:.2f} exceeds 10.0 m; clamping to 10.0 m."
            )
        self.start_yaw_jitter_deg = float(max(0.0, start_yaw_jitter_deg))
        self.capture_ground_truth_flow = bool(capture_ground_truth_flow)
        mode = str(flow_supervision_mode).strip().lower()
        if mode not in {"airsim_flow", "depth_pose", "auto"}:
            raise ValueError(
                f"Unsupported flow_supervision_mode={flow_supervision_mode}. "
                "Use one of: airsim_flow, depth_pose, auto."
            )
        self.flow_supervision_mode = mode
        self.enforce_maneuver_coverage = bool(enforce_maneuver_coverage)
        self.shuffle_maneuver_schedule = bool(shuffle_maneuver_schedule)
        self.random_seed = None if random_seed is None else int(random_seed)
        if self.random_seed is not None:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)

        self.maneuver_generator = ManeuverGenerator(
            max_velocity=float(max_velocity_mps),
            max_angular_velocity_deg=float(max_angular_velocity_deg),
            direction_policy=str(maneuver_direction_policy),
        )
        self.maneuver_direction_policy = str(maneuver_direction_policy).strip().lower()
        self._direction_variant_counts: dict[str, int] = {}
        self.max_velocity_mps = max(0.1, float(max_velocity_mps))
        expected_frame_displacement = float(max_velocity_mps) * float(self.frame_interval)
        if expected_frame_displacement > 1.0:
            logger.warning(
                f"High expected inter-frame displacement ({expected_frame_displacement:.2f} m/frame). "
                "This can degrade optical-flow quality."
            )
        if self.command_period_sec > self.frame_interval:
            logger.warning(
                f"command_period_sec ({self.command_period_sec:.3f}s) exceeds frame interval "
                f"({self.frame_interval:.3f}s). Motion commands may be too sparse."
            )
        if maneuver_types:
            valid = [m for m in maneuver_types if m in ManeuverGenerator.MANEUVER_TYPES]
            self.coverage_maneuvers = valid if valid else list(ManeuverGenerator.MANEUVER_TYPES)
        else:
            self.coverage_maneuvers = list(ManeuverGenerator.MANEUVER_TYPES)

        existing_episodes = sorted([
            d for d in self.output_dir.iterdir()
            if d.is_dir() and d.name.startswith("episode_")
        ])
        if existing_episodes:
            try:
                last_idx = max(int(d.name.split("_")[1]) for d in existing_episodes)
                self.episode_count = last_idx + 1
            except Exception:
                self.episode_count = len(existing_episodes)
        else:
            self.episode_count = 0

        logger.info(f"DataCollector initialized. Output: {self.output_dir}")
        logger.info(f"Connected to AirSim at {airsim_ip}:{airsim_port}")
        logger.info(f"Using vehicle='{self.vehicle_name or '<default>'}' camera='{self.camera_name}'")
        logger.info(
            "Command mode: "
            + (
                f"roll_pitch (max_roll_pitch_deg={self.max_roll_pitch_deg:.1f}, "
                f"roll_pitch_accel_limit_degps={self.roll_pitch_accel_limit_degps:.1f})"
                if self.use_roll_pitch_commands
                else f"velocity_{self.command_frame}"
            )
        )
        logger.info(f"Maneuver direction policy: {self.maneuver_direction_policy}")
        logger.info(
            "Start pose randomization: "
            f"enabled={self.randomize_start_pose} "
            f"xy_jitter_m={self.start_xy_jitter_m:.2f} "
            f"yaw_jitter_deg={self.start_yaw_jitter_deg:.1f}"
        )
        if self.capture_ground_truth_flow:
            logger.info(f"GT flow supervision mode: {self.flow_supervision_mode}")

    def _build_maneuver_schedule(self, num_episodes: int) -> List[Optional[str]]:
        if num_episodes <= 0:
            return []
        if not self.enforce_maneuver_coverage or len(self.coverage_maneuvers) == 0:
            return [None for _ in range(num_episodes)]

        repeats = int(np.ceil(float(num_episodes) / float(len(self.coverage_maneuvers))))
        schedule = (self.coverage_maneuvers * repeats)[:num_episodes]
        if self.shuffle_maneuver_schedule:
            random.shuffle(schedule)
        return [str(m) for m in schedule]

    def _episode_direction_overrides(
        self,
        primary_maneuver: Optional[str],
    ) -> tuple[float | None, float | None, float | None]:
        if primary_maneuver is None:
            return None, None, None

        maneuver_key = str(primary_maneuver)
        fixed_vertical_sign: float | None = None
        if maneuver_key == "vertical_ascent":
            # Keep ascent/descent labels sign-stable regardless of direction policy.
            fixed_vertical_sign = -1.0
        elif maneuver_key == "vertical_descent":
            fixed_vertical_sign = 1.0

        policy = self.maneuver_direction_policy
        if policy == "random":
            direction = float(random.choice([-1.0, 1.0]))
            vertical = (
                float(fixed_vertical_sign)
                if fixed_vertical_sign is not None
                else float(random.choice([-1.0, 1.0]))
            )
            yaw = float(random.choice([-1.0, 1.0]))
            return (
                direction,
                vertical,
                yaw,
            )
        if policy == "balanced":
            key = maneuver_key
            count = int(self._direction_variant_counts.get(key, 0))
            self._direction_variant_counts[key] = count + 1
            sign = 1.0 if (count % 2) == 0 else -1.0
            vertical = float(fixed_vertical_sign) if fixed_vertical_sign is not None else sign
            return sign, vertical, sign
        vertical = float(fixed_vertical_sign) if fixed_vertical_sign is not None else 1.0
        return 1.0, vertical, 1.0

    def _build_maneuver_plan(self, total_duration: float, primary_maneuver: Optional[str] = None) -> List[tuple]:
        total_duration = float(max(total_duration, 0.5))
        direction_sign, vertical_sign, yaw_sign = self._episode_direction_overrides(primary_maneuver)
        if total_duration <= 1.2:
            m = self.maneuver_generator.sample_maneuver(
                primary_maneuver,
                direction_sign=direction_sign,
                vertical_sign=vertical_sign,
                yaw_sign=yaw_sign,
            )
            return [(m[0], total_duration, float(m[2]), float(m[3]), float(m[4]), float(m[5]))]

        if primary_maneuver:
            max_segments = max(1, min(4, int(total_duration // 2.5)))
            num_segments = random.randint(1, max_segments)
            weights = np.random.uniform(0.8, 1.2, size=num_segments)
            seg_durations = (weights / np.sum(weights)) * total_duration
            plan = []
            for seg_dur in seg_durations:
                m = self.maneuver_generator.sample_maneuver(
                    primary_maneuver,
                    direction_sign=direction_sign,
                    vertical_sign=vertical_sign,
                    yaw_sign=yaw_sign,
                )
                plan.append((m[0], float(seg_dur), float(m[2]), float(m[3]), float(m[4]), float(m[5])))
            return plan

        max_segments = max(2, min(6, int(total_duration // 1.2)))
        num_segments = random.randint(2, max_segments)
        weights = np.random.uniform(0.6, 1.8, size=num_segments)
        seg_durations = (weights / np.sum(weights)) * total_duration

        plan = []
        forced_idx = random.randint(0, num_segments - 1) if primary_maneuver else -1
        for idx, seg_dur in enumerate(seg_durations):
            forced_type = primary_maneuver if idx == forced_idx else None
            m = self.maneuver_generator.sample_maneuver(forced_type)
            plan.append((m[0], float(seg_dur), float(m[2]), float(m[3]), float(m[4]), float(m[5])))
        return plan

    def _randomize_start_pose(self) -> None:
        if not self.randomize_start_pose:
            return

        dx = 0.0
        dy = 0.0
        if self.start_xy_jitter_m > 1e-6:
            # Uniform sample inside a disk of radius <= 10 m.
            radius = float(self.start_xy_jitter_m) * np.sqrt(random.random())
            theta = random.uniform(0.0, 2.0 * np.pi)
            dx = float(radius * np.cos(theta))
            dy = float(radius * np.sin(theta))
            dist = float(np.hypot(dx, dy))
            if dist > 1e-6:
                target_z = float(self.client.get_position(self.vehicle_name)[2])
                speed = float(max(0.2, min(self.max_velocity_mps * 0.6, 2.0)))
                duration = float(max(0.5, dist / speed))
                vx = float(dx / duration)
                vy = float(dy / duration)
                self.client.move_by_velocity_z(
                    vx=vx,
                    vy=vy,
                    z=target_z,
                    duration=duration,
                    vehicle_name=self.vehicle_name,
                    yaw_rate_deg=0.0,
                ).join()

        yaw_delta_deg = 0.0
        if self.start_yaw_jitter_deg > 1e-6:
            yaw_delta_deg = random.uniform(-self.start_yaw_jitter_deg, self.start_yaw_jitter_deg)
            if abs(yaw_delta_deg) > 0.1:
                duration = float(max(0.5, min(4.0, abs(yaw_delta_deg) / 45.0)))
                yaw_rate_deg = float(yaw_delta_deg / duration)
                self.client.move_by_velocity(
                    vx=0.0,
                    vy=0.0,
                    vz=0.0,
                    duration=duration,
                    vehicle_name=self.vehicle_name,
                    yaw_rate_deg=yaw_rate_deg,
                ).join()

        self.client.hover(self.vehicle_name)
        time.sleep(0.2)
        logger.info(
            "Applied start randomization | "
            f"dx={dx:.3f}m dy={dy:.3f}m yaw_delta={yaw_delta_deg:.2f}deg"
        )

    def collect_episode(self, max_duration: float = 10.0, primary_maneuver: Optional[str] = None) -> Optional[EpisodeMetadata]:
        episode_id = self.episode_count
        self.episode_count += 1

        episode_dir = self.output_dir / f"episode_{episode_id:06d}"
        if episode_dir.exists():
            logger.error(f"Episode directory already exists, refusing to reuse: {episode_dir}")
            return None
        episode_dir.mkdir(parents=True, exist_ok=False)

        logger.info(f"Starting episode {episode_id}")

        try:
            self._reset_drone()
            time.sleep(0.5)

            self.client.enable_api_control(self.vehicle_name)
            time.sleep(0.2)

            self.client.arm(self.vehicle_name)
            time.sleep(0.2)

            self.client.takeoff(self.vehicle_name)
            time.sleep(1.0)
            try:
                self.client.move_to_z(self.takeoff_altitude_m, velocity=1.0, vehicle_name=self.vehicle_name)
                self.client.hover(self.vehicle_name)
                time.sleep(0.5)
            except Exception as e:
                logger.warning(f"Failed to move to target altitude {self.takeoff_altitude_m:.2f} m: {e}")

            try:
                self._randomize_start_pose()
            except Exception as e:
                logger.warning(f"Start-pose randomization failed; continuing without it: {e}")

            duration = float(max_duration)
            maneuver_plan = self._build_maneuver_plan(duration, primary_maneuver=primary_maneuver)
            maneuver_type = str(primary_maneuver) if primary_maneuver is not None else ("multi" if len(maneuver_plan) > 1 else maneuver_plan[0][0])

            logger.info(f"Maneuver plan ({len(maneuver_plan)} segments, total {duration:.1f}s):")
            for idx, (m_type, m_dur, vx, vy, vz, yaw_rate_deg) in enumerate(maneuver_plan, start=1):
                logger.info(f"  {idx:02d}. {m_type:20s} | {m_dur:4.2f}s | vx={vx:5.2f} vy={vy:5.2f} vz={vz:5.2f} yaw={yaw_rate_deg:6.2f}")

            start_pos = self.client.get_position(self.vehicle_name)
            intrinsics = self.client.get_camera_intrinsics(
                vehicle_name=self.vehicle_name,
                camera_name=self.camera_name,
            )
            logger.info(
                "Camera intrinsics | "
                f"w={int(intrinsics.get('width', 0))} h={int(intrinsics.get('height', 0))} "
                f"fov={intrinsics.get('fov_deg', 0.0):.2f} "
                f"fx={intrinsics.get('fx', 0.0):.4f} fy={intrinsics.get('fy', 0.0):.4f} "
                f"ox={intrinsics.get('ox', 0.0):.4f} oy={intrinsics.get('oy', 0.0):.4f}"
            )

            images = []
            flows = []
            depths = []
            image_timestamps = []
            flow_timestamps = []
            depth_timestamps = []
            poses = []
            pose_timestamps = []
            velocities = []
            quaternions = []
            frame_camera_positions = []
            frame_camera_quaternions = []
            using_depth_fallback = False

            t_start_wall = time.time()
            wall_timeout_sec = max(float(duration) * 3.0, float(duration) + 10.0)
            last_frame_sim_time: Optional[float] = None
            sim_start_time: Optional[float] = None
            last_cmd_sim_time: Optional[float] = None
            collision = False
            collision_logged = False
            collision_grace_period = 2.5
            collision_arm_sim_time: Optional[float] = None
            collision_baseline = self.client.get_collision_info(self.vehicle_name)
            segment_end_times = np.cumsum([seg[1] for seg in maneuver_plan])
            segment_idx = 0
            cmd_vx, cmd_vy, cmd_vz, cmd_yaw = 0.0, 0.0, 0.0, 0.0
            cmd_roll, cmd_pitch = 0.0, 0.0
            target_hold_z = float(self.client.get_position(self.vehicle_name)[2])

            while True:
                now_wall = time.time()
                if (now_wall - t_start_wall) >= wall_timeout_sec:
                    logger.warning(
                        f"Wall-time safety timeout reached ({wall_timeout_sec:.1f}s); ending episode early."
                    )
                    break

                ts_pose = float("nan")
                elapsed_sim = float(now_wall - t_start_wall)
                sim_now_for_cmd = elapsed_sim

                try:
                    pos, vel, quat, ts_pose = self.client.get_kinematics_with_timestamp(self.vehicle_name)

                    poses.append(pos)
                    pose_timestamps.append(float(ts_pose))
                    velocities.append(vel)
                    quaternions.append(quat)

                    if np.isfinite(ts_pose):
                        if sim_start_time is None:
                            sim_start_time = float(ts_pose)
                            collision_arm_sim_time = float(sim_start_time + collision_grace_period)
                            last_cmd_sim_time = float(sim_start_time - self.command_period_sec)
                        elapsed_sim = max(float(ts_pose - sim_start_time), 0.0)
                        sim_now_for_cmd = float(ts_pose)
                except Exception as e:
                    logger.warning(f"Failed to capture pose: {e}")

                if elapsed_sim >= duration:
                    break

                while segment_idx < len(segment_end_times) - 1 and elapsed_sim > segment_end_times[segment_idx]:
                    segment_idx += 1

                should_try_capture = True

                if should_try_capture:
                    try:
                        img = None
                        flow = None
                        depth = None

                        if self.capture_ground_truth_flow:
                            if self.flow_supervision_mode == "airsim_flow":
                                img, flow, ts_frame = self.client.get_rgb_and_flow(
                                    vehicle_name=self.vehicle_name,
                                    camera_name=self.camera_name,
                                )
                            elif self.flow_supervision_mode == "depth_pose":
                                img, depth, ts_frame = self.client.get_rgb_and_depth(
                                    vehicle_name=self.vehicle_name,
                                    camera_name=self.camera_name,
                                )
                            else:  # auto
                                try:
                                    img, flow, ts_frame = self.client.get_rgb_and_flow(
                                        vehicle_name=self.vehicle_name,
                                        camera_name=self.camera_name,
                                    )
                                except AirSimClientError as flow_err:
                                    if "Unexpected optical-flow payload size" not in str(flow_err):
                                        raise
                                    img, depth, ts_frame = self.client.get_rgb_and_depth(
                                        vehicle_name=self.vehicle_name,
                                        camera_name=self.camera_name,
                                    )
                                    if not using_depth_fallback:
                                        logger.warning(
                                            "Optical-flow vector payload unavailable; "
                                            "falling back to depth+pose GT flow synthesis for this run."
                                        )
                                        using_depth_fallback = True
                        else:
                            img, ts_frame = self.client.get_image(
                                image_type="rgb",
                                vehicle_name=self.vehicle_name,
                                camera_name=self.camera_name,
                            )

                        ts_frame = float(ts_frame)
                        accept_frame = False
                        if np.isfinite(ts_frame):
                            if last_frame_sim_time is None:
                                accept_frame = True
                            elif ts_frame > float(last_frame_sim_time):
                                accept_frame = True

                        if accept_frame and img is not None:
                            images.append(img)
                            image_timestamps.append(ts_frame)
                            if flow is not None:
                                flows.append(flow.astype(np.float32))
                                flow_timestamps.append(ts_frame)
                            if depth is not None:
                                depths.append(depth.astype(np.float32))
                                depth_timestamps.append(ts_frame)

                            # Capture camera-center pose at the same sampling point as the RGB frame.
                            try:
                                cam_pos, cam_quat = self.client.get_camera_pose(
                                    vehicle_name=self.vehicle_name,
                                    camera_name=self.camera_name,
                                )
                            except Exception as cam_err:
                                logger.warning(f"Failed to capture camera pose at frame time: {cam_err}")
                                try:
                                    cam_pos = self.client.get_position(self.vehicle_name)
                                    cam_quat = self.client.get_orientation_quat(self.vehicle_name)
                                except Exception:
                                    cam_pos = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
                                    cam_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                            frame_camera_positions.append(np.asarray(cam_pos, dtype=np.float64))
                            frame_camera_quaternions.append(np.asarray(cam_quat, dtype=np.float64))
                            last_frame_sim_time = ts_frame
                    except Exception as e:
                        logger.warning(f"Failed to capture image: {e}")

                _, _, vx, vy, vz, yaw_rate_deg = maneuver_plan[segment_idx]
                if last_cmd_sim_time is None:
                    last_cmd_sim_time = float(sim_now_for_cmd - self.command_period_sec)
                if (sim_now_for_cmd - float(last_cmd_sim_time)) >= self.command_period_sec:
                    dt_cmd = max(sim_now_for_cmd - float(last_cmd_sim_time), self.command_period_sec)
                    cmd_vx = self._move_towards(cmd_vx, float(vx), self.linear_accel_limit_mps2 * dt_cmd)
                    cmd_vy = self._move_towards(cmd_vy, float(vy), self.linear_accel_limit_mps2 * dt_cmd)
                    cmd_vz = self._move_towards(cmd_vz, float(vz), self.vertical_accel_limit_mps2 * dt_cmd)
                    cmd_yaw = self._move_towards(cmd_yaw, float(yaw_rate_deg), self.yaw_accel_limit_degps2 * dt_cmd)
                    try:
                        if self.use_roll_pitch_commands:
                            target_pitch = np.clip(
                                (float(cmd_vx) / float(self.max_velocity_mps)) * self.max_roll_pitch_deg,
                                -self.max_roll_pitch_deg,
                                self.max_roll_pitch_deg,
                            )
                            target_roll = np.clip(
                                (float(cmd_vy) / float(self.max_velocity_mps)) * self.max_roll_pitch_deg,
                                -self.max_roll_pitch_deg,
                                self.max_roll_pitch_deg,
                            )
                            cmd_pitch = self._move_towards(
                                cmd_pitch,
                                float(target_pitch),
                                self.roll_pitch_accel_limit_degps * dt_cmd,
                            )
                            cmd_roll = self._move_towards(
                                cmd_roll,
                                float(target_roll),
                                self.roll_pitch_accel_limit_degps * dt_cmd,
                            )

                            if abs(cmd_vz) > 1e-4:
                                target_hold_z += float(cmd_vz) * float(dt_cmd)
                            self.client.move_by_roll_pitch_yawrate_z(
                                roll_deg=cmd_roll,
                                pitch_deg=cmd_pitch,
                                yaw_rate_deg=cmd_yaw,
                                z=target_hold_z,
                                duration=self.command_period_sec,
                                vehicle_name=self.vehicle_name,
                            )
                        else:
                            if self.command_frame == "body":
                                if self.planar_altitude_hold and abs(cmd_vz) <= 1e-4:
                                    self.client.move_by_velocity_z_body(
                                        cmd_vx,
                                        cmd_vy,
                                        target_hold_z,
                                        self.command_period_sec,
                                        self.vehicle_name,
                                        cmd_yaw,
                                    )
                                else:
                                    if abs(cmd_vz) > 1e-4:
                                        target_hold_z += float(cmd_vz) * float(dt_cmd)
                                    self.client.move_by_velocity_body(
                                        cmd_vx,
                                        cmd_vy,
                                        cmd_vz,
                                        self.command_period_sec,
                                        self.vehicle_name,
                                        cmd_yaw,
                                    )
                            else:
                                if self.planar_altitude_hold and abs(cmd_vz) <= 1e-4:
                                    self.client.move_by_velocity_z(
                                        cmd_vx,
                                        cmd_vy,
                                        target_hold_z,
                                        self.command_period_sec,
                                        self.vehicle_name,
                                        cmd_yaw,
                                    )
                                else:
                                    if abs(cmd_vz) > 1e-4:
                                        target_hold_z += float(cmd_vz) * float(dt_cmd)
                                    self.client.move_by_velocity(
                                        cmd_vx,
                                        cmd_vy,
                                        cmd_vz,
                                        self.command_period_sec,
                                        self.vehicle_name,
                                        cmd_yaw,
                                    )
                    except Exception as e:
                        logger.warning(f"Failed to send command: {e}")
                    last_cmd_sim_time = float(sim_now_for_cmd)

                try:
                    has_collision = self.client.get_collision_info(self.vehicle_name)
                    if collision_arm_sim_time is not None:
                        collision_armed = bool(sim_now_for_cmd >= float(collision_arm_sim_time))
                    else:
                        collision_armed = bool((now_wall - t_start_wall) >= collision_grace_period)
                    if collision_armed and (not collision_baseline) and has_collision:
                        collision = True
                        if not collision_logged:
                            logger.warning(f"Collision detected at {elapsed_sim:.2f}s!")
                            collision_logged = True
                        break
                    collision_baseline = has_collision
                except Exception as e:
                    logger.warning(f"Failed to check collision: {e}")

                time.sleep(0.005)

            try:
                self.client.land(self.vehicle_name)
                time.sleep(0.5)
            except Exception as e:
                logger.warning(f"Landing failed: {e}")

            try:
                end_pos = self.client.get_position(self.vehicle_name)
            except Exception:
                end_pos = start_pos

            elapsed = time.time() - t_start_wall
            capture_duration = (
                float(image_timestamps[-1] - image_timestamps[0]) if len(image_timestamps) >= 2 else float(elapsed)
            )
            logger.info(
                f"Collected {len(images)} RGB frames, {len(flows)} flow frames, {len(depths)} depth frames, "
                f"{len(frame_camera_positions)} camera-pose frames, collision={collision}"
            )

            if len(images) < 2:
                logger.error(f"Episode {episode_id} has insufficient data ({len(images)} frames)")
                self._cleanup_episode_dir(episode_dir)
                return None

            self._save_episode_data(
                episode_dir=episode_dir,
                images=images,
                image_timestamps=image_timestamps,
                flows=flows,
                flow_timestamps=flow_timestamps,
                depths=depths,
                depth_timestamps=depth_timestamps,
                poses=poses,
                pose_timestamps=pose_timestamps,
                velocities=velocities,
                quaternions=quaternions,
                frame_camera_positions=frame_camera_positions,
                frame_camera_quaternions=frame_camera_quaternions,
                intrinsics=intrinsics,
            )

            metadata = EpisodeMetadata(
                episode_id=episode_id,
                duration=capture_duration,
                num_frames=len(images),
                num_imu_samples=0,
                maneuver_type=maneuver_type,
                collision=collision,
                start_pos=start_pos,
                end_pos=end_pos,
                primary_maneuver=str(primary_maneuver) if primary_maneuver is not None else maneuver_type,
            )

            meta_dict = {
                "episode_id": metadata.episode_id,
                "duration": metadata.duration,
                "num_frames": metadata.num_frames,
                "num_imu_samples": metadata.num_imu_samples,
                "maneuver_type": metadata.maneuver_type,
                "primary_maneuver": metadata.primary_maneuver,
                "maneuver_sequence": [
                    {"maneuver_type": m_type, "duration_s": float(m_dur), "vx": float(vx), "vy": float(vy), "vz": float(vz), "yaw_rate_deg": float(yaw_rate_deg)}
                    for (m_type, m_dur, vx, vy, vz, yaw_rate_deg) in maneuver_plan
                ],
                "collision": metadata.collision,
                "start_pos": metadata.start_pos.tolist(),
                "end_pos": metadata.end_pos.tolist(),
                "capture_ground_truth_flow": bool(self.capture_ground_truth_flow),
                "flow_supervision_mode": self.flow_supervision_mode,
                "use_roll_pitch_commands": bool(self.use_roll_pitch_commands),
                "max_roll_pitch_deg": float(self.max_roll_pitch_deg),
                "roll_pitch_accel_limit_degps": float(self.roll_pitch_accel_limit_degps),
                "num_flow_frames": int(len(flows)),
                "num_depth_frames": int(len(depths)),
                "num_camera_pose_frames": int(len(frame_camera_positions)),
                "camera_intrinsics": intrinsics,
            }
            save_metadata(meta_dict, episode_dir / "metadata.json")

            logger.info(f"Episode {episode_id} completed successfully")
            return metadata

        except Exception as e:
            logger.error(f"Episode {episode_id} failed: {e}")
            try:
                self._reset_drone()
            except Exception as cleanup_err:
                logger.error(f"Cleanup failed: {cleanup_err}")
            return None

    def _reset_drone(self) -> None:
        try:
            self.client.move_by_velocity(0, 0, 0, 0.1, self.vehicle_name)
            time.sleep(0.2)
        except Exception:
            pass

        try:
            self.client.land(self.vehicle_name)
            time.sleep(0.5)
        except Exception:
            pass

        try:
            self.client.disarm(self.vehicle_name)
        except Exception:
            pass

        try:
            self.client.reset()
            time.sleep(0.5)
        except Exception:
            pass

    def _save_episode_data(
        self,
        episode_dir: Path,
        images,
        image_timestamps,
        flows,
        flow_timestamps,
        depths,
        depth_timestamps,
        poses,
        pose_timestamps,
        velocities,
        quaternions,
        frame_camera_positions,
        frame_camera_quaternions,
        intrinsics: dict,
    ) -> None:
        from vonet.utils.file_utils import save_dataframe
        import pandas as pd

        images_dir = ensure_dir(episode_dir / "images")
        flows_dir = ensure_dir(episode_dir / "flows")
        depths_dir = ensure_dir(episode_dir / "depths")

        for i, img in enumerate(images):
            save_image(img, images_dir / f"frame_{i:06d}.png")

        flow_files = []
        for i, flow in enumerate(flows):
            flow_name = f"flow_{i:06d}.npy"
            np.save(flows_dir / flow_name, np.asarray(flow, dtype=np.float32))
            flow_files.append(flow_name)

        depth_files = []
        for i, depth in enumerate(depths):
            depth_name = f"depth_{i:06d}.npy"
            np.save(depths_dir / depth_name, np.asarray(depth, dtype=np.float32))
            depth_files.append(depth_name)

        camera_data = {
            "timestamps": [float(t) for t in image_timestamps],
            "flow_timestamps": [float(t) for t in flow_timestamps],
            "depth_timestamps": [float(t) for t in depth_timestamps],
            "num_frames": int(len(images)),
            "num_flow_frames": int(len(flows)),
            "num_depth_frames": int(len(depths)),
            "intrinsics": {
                "fx": float(intrinsics.get("fx", 0.0)),
                "fy": float(intrinsics.get("fy", 0.0)),
                "ox": float(intrinsics.get("ox", 0.0)),
                "oy": float(intrinsics.get("oy", 0.0)),
                "width": int(round(float(intrinsics.get("width", 0.0)))),
                "height": int(round(float(intrinsics.get("height", 0.0)))),
                "fov_deg": float(intrinsics.get("fov_deg", 0.0)),
            },
        }
        save_metadata(camera_data, episode_dir / "camera.json")

        gt_dict = {
            "timestamps": [float(t) for t in pose_timestamps],
            "positions": [pos.tolist() for pos in poses],
            "velocities": [vel.tolist() for vel in velocities],
            "quaternions": {"format": "[qx, qy, qz, qw]", "values": [quat.tolist() for quat in quaternions]},
        }
        save_metadata(gt_dict, episode_dir / "ground_truth.json")

        frames_data = []
        pose_ts_np = np.asarray(pose_timestamps, dtype=np.float64) if len(pose_timestamps) > 0 else None

        for i in range(len(images)):
            frame_timestamp = float(image_timestamps[i]) if i < len(image_timestamps) else float("nan")
            flow_file = flow_files[i] if i < len(flow_files) else ""
            depth_file = depth_files[i] if i < len(depth_files) else ""

            if pose_ts_np is not None and pose_ts_np.size > 0:
                pose_idx = int(np.argmin(np.abs(pose_ts_np - frame_timestamp)))
                pos = poses[pose_idx] if pose_idx < len(poses) else np.array([0.0, 0.0, 0.0], dtype=np.float64)
                vel = velocities[pose_idx] if pose_idx < len(velocities) else np.array([0.0, 0.0, 0.0], dtype=np.float64)
                quat = (
                    quaternions[pose_idx]
                    if pose_idx < len(quaternions)
                    else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                )
            else:
                pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

            has_cam_pose = i < len(frame_camera_positions) and i < len(frame_camera_quaternions)
            if has_cam_pose:
                cam_pos = np.asarray(frame_camera_positions[i], dtype=np.float64).reshape(3)
                cam_quat = np.asarray(frame_camera_quaternions[i], dtype=np.float64).reshape(4)
                if not np.all(np.isfinite(cam_pos)):
                    cam_pos = pos.copy()
                if not np.all(np.isfinite(cam_quat)) or float(np.linalg.norm(cam_quat)) < 1e-12:
                    cam_quat = quat.copy()
                else:
                    cam_quat = cam_quat / float(np.linalg.norm(cam_quat))
            else:
                cam_pos = pos.copy()
                cam_quat = quat.copy()

            frames_data.append(
                {
                    "frame_id": int(i),
                    "timestamp": frame_timestamp,
                    "flow_file": str(flow_file),
                    "depth_file": str(depth_file),
                    # Vehicle-body pose at frame time (nearest state sample).
                    "pos_x": float(pos[0]),
                    "pos_y": float(pos[1]),
                    "pos_z": float(pos[2]),
                    "vel_x": float(vel[0]),
                    "vel_y": float(vel[1]),
                    "vel_z": float(vel[2]),
                    "q_x": float(quat[0]),
                    "q_y": float(quat[1]),
                    "q_z": float(quat[2]),
                    "q_w": float(quat[3]),
                    # Camera-center pose for VO label generation.
                    "cam_pos_x": float(cam_pos[0]),
                    "cam_pos_y": float(cam_pos[1]),
                    "cam_pos_z": float(cam_pos[2]),
                    "cam_q_x": float(cam_quat[0]),
                    "cam_q_y": float(cam_quat[1]),
                    "cam_q_z": float(cam_quat[2]),
                    "cam_q_w": float(cam_quat[3]),
                    "pose_label_source": "camera" if has_cam_pose else "body_fallback",
                }
            )

        frames_df = pd.DataFrame(frames_data)
        save_dataframe(frames_df, episode_dir / "frames.csv", format="csv")

    def _cleanup_episode_dir(self, episode_dir: Path) -> None:
        try:
            if episode_dir.exists():
                shutil.rmtree(episode_dir)
        except Exception as e:
            logger.warning(f"Failed to clean episode directory {episode_dir}: {e}")

    def collect_episodes(self, num_episodes: int = 10, max_duration_per_episode: float = 10.0) -> dict:
        logger.info(f"Starting collection of {num_episodes} episodes")

        schedule = self._build_maneuver_schedule(num_episodes)

        successful = 0
        failed = 0
        collision_count = 0
        scheduled_counts = {}
        collected_counts = {}

        for m in schedule:
            key = "unspecified" if m is None else str(m)
            scheduled_counts[key] = scheduled_counts.get(key, 0) + 1
            collected_counts.setdefault(key, 0)

        self.client.reset()

        for i in range(num_episodes):
            episode_num = i + 1
            primary_maneuver = schedule[i] if i < len(schedule) else None
            maneuver_label = "unspecified" if primary_maneuver is None else str(primary_maneuver)

            logger.info(f"\n{'='*60}")
            logger.info(f"Episode {episode_num}/{num_episodes} | target_maneuver={maneuver_label}")
            logger.info(f"{'='*60}")

            try:
                metadata = self.collect_episode(max_duration=max_duration_per_episode, primary_maneuver=primary_maneuver)
                if metadata is not None:
                    successful += 1
                    counted_key = str(metadata.primary_maneuver) if metadata.primary_maneuver is not None else "unspecified"
                    collected_counts[counted_key] = collected_counts.get(counted_key, 0) + 1
                    if metadata.collision:
                        collision_count += 1
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                logger.error(f"Episode crashed: {e}")
                try:
                    self._reset_drone()
                except Exception:
                    pass

            if episode_num < num_episodes:
                time.sleep(2)

        logger.info(f"\n{'='*60}")
        logger.info("COLLECTION SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Total: {num_episodes}, Successful: {successful}, Failed: {failed}, Collisions: {collision_count}")

        return {
            "total": num_episodes,
            "successful": successful,
            "failed": failed,
            "collisions": collision_count,
        }
