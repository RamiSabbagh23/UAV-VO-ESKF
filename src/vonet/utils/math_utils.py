"""Math helpers for rigid-body transforms and trajectories."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np


def normalize_quat(quat_xyzw: Iterable[float], eps: float = 1e-12) -> np.ndarray:
    """Normalize quaternion [x, y, z, w] and return float64 array."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    n = np.linalg.norm(q)
    if n < eps:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def quat_inverse(quat_xyzw: Iterable[float]) -> np.ndarray:
    """Quaternion inverse for normalized [x, y, z, w]."""
    q = normalize_quat(quat_xyzw)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_multiply(q1_xyzw: Iterable[float], q2_xyzw: Iterable[float]) -> np.ndarray:
    """Hamilton product q = q1 * q2 for [x, y, z, w] quaternions."""
    x1, y1, z1, w1 = normalize_quat(q1_xyzw)
    x2, y2, z2, w2 = normalize_quat(q2_xyzw)
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return normalize_quat([x, y, z, w])


def quat_to_rotmat(quat_xyzw: Iterable[float]) -> np.ndarray:
    """Convert [x, y, z, w] quaternion to 3x3 rotation matrix."""
    x, y, z, w = normalize_quat(quat_xyzw)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(rot: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert 3x3 rotation matrix to quaternion [x, y, z, w]."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    else:
        if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(max(eps, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
            w = (r[2, 1] - r[1, 2]) / s
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(max(eps, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
            w = (r[0, 2] - r[2, 0]) / s
        else:
            s = math.sqrt(max(eps, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
            w = (r[1, 0] - r[0, 1]) / s
    return normalize_quat([x, y, z, w])


def quat_to_rotvec(quat_xyzw: Iterable[float], eps: float = 1e-12) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to axis-angle rotation vector."""
    q = normalize_quat(quat_xyzw)
    # Canonicalize sign so angle is in [0, pi] and avoid 2*pi wrap jumps.
    if q[3] < 0.0:
        q = -q
    xyz = q[:3]
    w = float(np.clip(q[3], -1.0, 1.0))
    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(1.0 - w * w, 0.0))
    if s < eps or angle < eps:
        return np.zeros(3, dtype=np.float64)
    axis = xyz / s
    return (axis * angle).astype(np.float64)


def rotvec_to_quat(rotvec: Iterable[float], eps: float = 1e-12) -> np.ndarray:
    """Convert axis-angle rotation vector to quaternion [x, y, z, w]."""
    v = np.asarray(rotvec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(v))
    if angle < eps:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis = v / angle
    s = math.sin(angle / 2.0)
    c = math.cos(angle / 2.0)
    return normalize_quat([axis[0] * s, axis[1] * s, axis[2] * s, c])


def relative_pose(
    pose1: Tuple[Iterable[float], Iterable[float]],
    pose2: Tuple[Iterable[float], Iterable[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Relative pose from pose1 to pose2.

    Args:
        pose1: (position_xyz, quaternion_xyzw)
        pose2: (position_xyz, quaternion_xyzw)

    Returns:
        rel_translation_xyz_in_pose1_frame, rel_quaternion_xyzw
    """
    p1 = np.asarray(pose1[0], dtype=np.float64).reshape(3)
    q1 = normalize_quat(pose1[1])
    p2 = np.asarray(pose2[0], dtype=np.float64).reshape(3)
    q2 = normalize_quat(pose2[1])

    r1 = quat_to_rotmat(q1)
    rel_t = r1.T @ (p2 - p1)
    rel_q = quat_multiply(quat_inverse(q1), q2)
    return rel_t.astype(np.float64), rel_q.astype(np.float64)


def compose_pose(
    base_pos_xyz: Iterable[float],
    base_quat_xyzw: Iterable[float],
    rel_trans_xyz: Iterable[float],
    rel_rotvec_xyz: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compose base pose with a relative motion expressed in the base frame."""
    p = np.asarray(base_pos_xyz, dtype=np.float64).reshape(3)
    q = normalize_quat(base_quat_xyzw)
    rel_t = np.asarray(rel_trans_xyz, dtype=np.float64).reshape(3)
    rel_q = rotvec_to_quat(rel_rotvec_xyz)

    r = quat_to_rotmat(q)
    p_new = p + r @ rel_t
    q_new = quat_multiply(q, rel_q)
    return p_new.astype(np.float64), q_new.astype(np.float64)


def poses_from_rel_motions(rel_motions_6d: np.ndarray) -> np.ndarray:
    """Integrate relative motions [tx,ty,tz,rx,ry,rz] to absolute poses [x,y,z,qx,qy,qz,qw]."""
    motions = np.asarray(rel_motions_6d, dtype=np.float64)
    if motions.ndim != 2 or motions.shape[1] != 6:
        raise ValueError(f"Expected (N,6) relative motions, got {motions.shape}")

    poses: list[np.ndarray] = [np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)]
    pos = poses[0][:3].copy()
    quat = poses[0][3:].copy()
    for step in motions:
        pos, quat = compose_pose(pos, quat, step[:3], step[3:])
        poses.append(np.concatenate([pos, quat], axis=0))
    return np.stack(poses, axis=0)


def align_horn_scale(model_xyz: np.ndarray, data_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Align two trajectories with a global scale only (no rotation/translation).

    Args:
        model_xyz: estimated positions, shape (N,3)
        data_xyz: ground-truth positions, shape (N,3)

    Returns:
        aligned_model_xyz, translation_3, scale
    """
    model = np.asarray(model_xyz, dtype=np.float64)
    data = np.asarray(data_xyz, dtype=np.float64)
    if model.shape != data.shape:
        raise ValueError(f"Model/data shape mismatch: {model.shape} vs {data.shape}")

    # Least-squares scalar s minimizing ||s * model - data||^2.
    dots = float(np.sum(model * data))
    norms = float(np.sum(model * model))
    scale = 1.0 if abs(norms) < 1e-12 else float(dots / norms)

    aligned_model = scale * model
    trans = np.zeros(3, dtype=np.float64)
    return aligned_model.astype(np.float64), trans, scale


def ate_rmse_up_to_scale(gt_poses_7d: np.ndarray, est_poses_7d: np.ndarray) -> dict[str, float]:
    """Compute ATE RMSE after global scale-only alignment."""
    gt = np.asarray(gt_poses_7d, dtype=np.float64)
    est = np.asarray(est_poses_7d, dtype=np.float64)
    if gt.shape != est.shape or gt.ndim != 2 or gt.shape[1] != 7:
        raise ValueError(f"Expected matching (N,7) trajectories, got {gt.shape} and {est.shape}")

    aligned_est_xyz, _, scale = align_horn_scale(est[:, :3], gt[:, :3])
    errors = np.linalg.norm(aligned_est_xyz - gt[:, :3], axis=1)
    return {
        "ate_rmse": float(np.sqrt(np.mean(errors * errors))),
        "ate_mean": float(np.mean(errors)),
        "scale": float(scale),
    }
