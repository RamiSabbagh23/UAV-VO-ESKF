from __future__ import annotations

import numpy as np

from fusionUAV.eskf.state import ESKFState, IDX_BVO, IDX_P, IDX_THETA, IDX_V
from fusionUAV.utils.rotations import quat_to_rotmat, skew


def update_vo_relative_translation(
    state: ESKFState,
    z_vo_rel_t: np.ndarray,
    anchor_pos: np.ndarray,
    anchor_quat_wxyz: np.ndarray,
    R_vo_rel: np.ndarray,
    cam_pos_body_m: np.ndarray | None = None,
    cam_quat_body_from_camera_wxyz: np.ndarray | None = None,
    max_position_correction_m: float = 0.0,
) -> tuple[ESKFState, np.ndarray, np.ndarray, np.ndarray]:
    """
    Relative-translation VO update for ESKF with in-state VO bias.

    Measurement model:
        z = R_nca^T * (p_c - p_ca) + bvo_a + v

    where bvo_a is a slowly varying VO translation bias expressed in the
    active anchor camera frame, p_c is the current camera position predicted
    from the body state and camera extrinsics, and (p_ca, R_nca) is the anchor
    camera pose in navigation coordinates.
    """
    x = state.copy()

    z = np.asarray(z_vo_rel_t, dtype=float).reshape(3)
    p_anchor_cam = np.asarray(anchor_pos, dtype=float).reshape(3)
    q_anchor_cam = np.asarray(anchor_quat_wxyz, dtype=float).reshape(4)
    R = np.asarray(R_vo_rel, dtype=float).reshape(3, 3)
    p_bc_b = (
        np.zeros(3, dtype=float)
        if cam_pos_body_m is None
        else np.asarray(cam_pos_body_m, dtype=float).reshape(3)
    )
    q_bc = (
        np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        if cam_quat_body_from_camera_wxyz is None
        else np.asarray(cam_quat_body_from_camera_wxyz, dtype=float).reshape(4)
    )

    R_nb = quat_to_rotmat(x.q)
    R_bc = quat_to_rotmat(q_bc)
    R_nc = R_nb @ R_bc
    p_cam = x.p + R_nb @ p_bc_b

    R_anchor_cam = quat_to_rotmat(q_anchor_cam)
    z_hat = R_anchor_cam.T @ (p_cam - p_anchor_cam) + x.bvo
    innovation = z - z_hat

    state_size = ESKFState.error_size()
    H = np.zeros((3, state_size), dtype=float)
    H[:, IDX_P] = R_anchor_cam.T
    H[:, IDX_THETA] = -R_anchor_cam.T @ R_nb @ skew(p_bc_b)
    H[:, IDX_BVO] = np.eye(3, dtype=float)

    S = H @ x.P @ H.T + R
    K = x.P @ H.T @ np.linalg.inv(S)

    # Keep VO fusion conservative, but allow velocity to be corrected through the
    # filter covariance. Position-only injection leaves the underlying inertial
    # drift source mostly untouched when GPS is unavailable.
    K_masked = np.zeros_like(K)
    K_masked[IDX_P, :] = K[IDX_P, :]
    K_masked[IDX_V, :] = K[IDX_V, :]
    K_masked[IDX_BVO, :] = K[IDX_BVO, :]
    delta_x_hat = K_masked @ innovation

    max_corr = float(max_position_correction_m)
    if max_corr > 0.0:
        dp = delta_x_hat[IDX_P]
        dp_norm = float(np.linalg.norm(dp))
        if dp_norm > max_corr and dp_norm > 1e-12:
            delta_x_hat[IDX_P] = dp * (max_corr / dp_norm)

    I = np.eye(state_size, dtype=float)
    x.P = (I - K_masked @ H) @ x.P @ (I - K_masked @ H).T + K_masked @ R @ K_masked.T
    x.P = 0.5 * (x.P + x.P.T)

    return x, delta_x_hat, K_masked, innovation
