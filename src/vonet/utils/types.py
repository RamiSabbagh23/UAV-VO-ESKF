"""Common dataclasses used by collection/preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EpisodeMetadata:
    """Summary metadata for one collected episode."""

    episode_id: int
    duration: float
    num_frames: int
    num_imu_samples: int
    maneuver_type: str
    collision: bool
    start_pos: np.ndarray
    end_pos: np.ndarray
    primary_maneuver: str

