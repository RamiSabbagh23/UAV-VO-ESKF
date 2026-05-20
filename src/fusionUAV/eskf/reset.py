from __future__ import annotations

import numpy as np

from fusionUAV.eskf.state import ESKFState, IDX_THETA
from fusionUAV.utils.rotations import skew


def reset_error_state_covariance(
    state: ESKFState,
    delta_x_hat: np.ndarray,
    use_exact_reset_jacobian: bool = True,
) -> ESKFState:
    """
    Reset the error-state mean to zero after injection and update the covariance.

    Error-state ordering:
        [dp, dv, dtheta, dba, dbw, dg, dbvo]

    If use_exact_reset_jacobian is False, use G = I as the common approximation.
    """
    state_size = ESKFState.error_size()
    dx = np.asarray(delta_x_hat, dtype=float).reshape(state_size)

    x = state.copy()

    G = np.eye(state_size, dtype=float)

    if use_exact_reset_jacobian:
        dtheta_hat = dx[IDX_THETA]
        G[IDX_THETA, IDX_THETA] = np.eye(3) - 0.5 * skew(dtheta_hat)

    x.P = G @ x.P @ G.T
    x.P = 0.5 * (x.P + x.P.T)  # enforce symmetry numerically

    return x
