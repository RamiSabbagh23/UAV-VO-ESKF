from __future__ import annotations

import numpy as np

from fusionUAV.eskf.state import ESKFState
from fusionUAV.eskf.state import IDX_BA, IDX_BVO, IDX_BW, IDX_G, IDX_P, IDX_THETA, IDX_V
from fusionUAV.utils.rotations import quat_multiply, quat_normalize, rotvec_to_quat


def inject_error(state: ESKFState, delta_x_hat: np.ndarray) -> ESKFState:
    """
    Inject the estimated error-state mean into the nominal state.

    Error-state ordering:
        delta_x = [dp, dv, dtheta, dba, dbw, dg, dbvo]
    """
    dx = np.asarray(delta_x_hat, dtype=float).reshape(ESKFState.error_size())

    x = state.copy()

    dp = dx[IDX_P]
    dv = dx[IDX_V]
    dtheta = dx[IDX_THETA]
    dba = dx[IDX_BA]
    dbw = dx[IDX_BW]
    dg = dx[IDX_G]
    dbvo = dx[IDX_BVO]

    x.p = x.p + dp
    x.v = x.v + dv
    x.q = quat_normalize(quat_multiply(x.q, rotvec_to_quat(dtheta)))
    x.ba = x.ba + dba
    x.bw = x.bw + dbw
    x.g = x.g + dg
    x.bvo = x.bvo + dbvo

    return x
