from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import airsim
import numpy as np
import yaml

from fusionUAV.runtime.automatic_control import (
    AutomaticControlConfig,
    AutomaticControlStep,
)
from fusionUAV.eskf.eskf_filter import ESKF
from fusionUAV.eskf.state import ESKFState, IDX_BVO
from fusionUAV.runtime.dl_vo import DLVOPoseEstimator, VOMeasurement
from fusionUAV.runtime.manual_control import ManualControlConfig, ManualControlKeysConfig
from fusionUAV.visualization.live_plot import LivePlotConfig, LivePositionPlotter
from fusionUAV.sensors.airsim_io import (
    read_baro_sample,
    read_gps_sample,
    read_imu_sample,
    read_mag_sample,
)
from fusionUAV.sensors.build_from_settings import build_sensor_configs
from fusionUAV.utils.rotations import quat_conj, quat_multiply, quat_normalize, quat_to_rotmat


@dataclass
class PathsConfig:
    airsim_settings: str


@dataclass
class VehicleConfig:
    name: str


@dataclass
class SensorsConfig:
    use_gps: bool
    use_baro: bool
    use_mag: bool
    use_vo: bool


@dataclass
class PeriodsConfig:
    imu: float
    gps: float
    baro: float
    mag: float


@dataclass
class InitialCovarianceConfig:
    sigma_p: float
    sigma_v: float
    sigma_theta: float
    sigma_ba: float
    sigma_bw: float
    sigma_g: float
    sigma_bvo: float = 0.3


@dataclass
class ControlConfig:
    mode: str = "manual"


@dataclass
class PrintingConfig:
    state_period: float = 1.0


@dataclass
class PlottingConfig:
    airsim_enable: bool = True
    airsim_period: float = 0.2
    max_points: int = 2000
    duration: float = 0.35
    live_enable: bool = True
    live_max_points: int = 1000
    live_title: str = "Live ESKF vs Ground Truth"


@dataclass
class AppConfig:
    paths: PathsConfig
    vehicle: VehicleConfig
    sensors: SensorsConfig
    periods: PeriodsConfig
    initial_covariance: InitialCovarianceConfig
    control: ControlConfig
    manual_control: ManualControlConfig
    automatic_control: AutomaticControlConfig
    printing: PrintingConfig
    plotting: PlottingConfig
    vo: dict[str, Any]


def _resolve_optional_path(path_value: Any, base_dir: Path) -> str:
    if path_value is None or str(path_value).strip() == "":
        return ""

    path = Path(str(path_value)).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return str(path)


def _parse_manual_control(
    raw: dict[str, Any],
    base_dir: Path,
) -> ManualControlConfig:
    manual_raw = raw.get("manual_control")
    if manual_raw is None:
        # Backward-compat fallback for accidentally nested config.
        manual_raw = raw.get("initial_covariance", {}).get("manual_control", {})

    manual_raw = dict(manual_raw or {})
    if "record_path" in manual_raw:
        manual_raw["record_path"] = _resolve_optional_path(
            manual_raw.get("record_path"),
            base_dir=base_dir,
        )
    keys_raw = dict(manual_raw.pop("keys", {}) or {})
    keys = ManualControlKeysConfig(**keys_raw)
    return ManualControlConfig(keys=keys, **manual_raw)


def _parse_control(raw: dict[str, Any]) -> ControlConfig:
    control_raw = dict(raw.get("control", {}) or {})
    if "mode" not in control_raw:
        manual_enabled = bool(raw.get("manual_control", {}).get("enable", False))
        control_raw["mode"] = "manual" if manual_enabled else "off"
    return ControlConfig(**control_raw)


def _parse_automatic_control(
    raw: dict[str, Any],
    base_dir: Path,
) -> AutomaticControlConfig:
    automatic_raw = dict(raw.get("automatic_control", {}) or {})
    if "recorded_commands_path" in automatic_raw:
        automatic_raw["recorded_commands_path"] = _resolve_optional_path(
            automatic_raw.get("recorded_commands_path"),
            base_dir=base_dir,
        )
    steps_raw = automatic_raw.pop("steps", []) or []
    steps = [AutomaticControlStep(**dict(step)) for step in steps_raw]
    return AutomaticControlConfig(steps=steps, **automatic_raw)


def _parse_vo(raw: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    vo_raw = dict(raw.get("vo", {}) or {})
    if "checkpoint" in vo_raw:
        checkpoint_raw = vo_raw.get("checkpoint")
        checkpoint_resolved = _resolve_optional_path(
            checkpoint_raw,
            base_dir=base_dir,
        )
        if checkpoint_raw is not None:
            checkpoint_path = Path(str(checkpoint_raw)).expanduser()
            if not checkpoint_path.is_absolute():
                resolved_path = Path(checkpoint_resolved)
                if not resolved_path.exists():
                    project_root = Path(__file__).resolve().parents[3]
                    project_candidate = (project_root / checkpoint_path).resolve()
                    if project_candidate.exists():
                        checkpoint_resolved = str(project_candidate)
        vo_raw["checkpoint"] = checkpoint_resolved
    return vo_raw


def _load_yaml_config(config_path: str | Path) -> AppConfig:
    config_path = Path(config_path).expanduser().resolve()
    base_dir = config_path.parent

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    paths_raw = dict(raw["paths"])
    vehicle_raw = dict(raw["vehicle"])
    sensors_raw = dict(raw["sensors"])
    periods_raw = dict(raw["periods"])
    cov_raw = dict(raw["initial_covariance"])

    vo_cfg = _parse_vo(raw, base_dir=base_dir)
    if "use_vo" in sensors_raw:
        vo_cfg["enabled"] = bool(sensors_raw.get("use_vo"))
    elif "enabled" not in vo_cfg:
        vo_cfg["enabled"] = False

    return AppConfig(
        paths=PathsConfig(
            airsim_settings=paths_raw["airsim_settings"],
        ),
        vehicle=VehicleConfig(
            name=vehicle_raw["name"],
        ),
        sensors=SensorsConfig(
            use_gps=bool(sensors_raw["use_gps"]),
            use_baro=bool(sensors_raw["use_baro"]),
            use_mag=bool(sensors_raw["use_mag"]),
            use_vo=bool(sensors_raw.get("use_vo", vo_cfg.get("enabled", False))),
        ),
        periods=PeriodsConfig(
            imu=float(periods_raw["imu"]),
            gps=float(periods_raw["gps"]),
            baro=float(periods_raw["baro"]),
            mag=float(periods_raw["mag"]),
        ),
        initial_covariance=InitialCovarianceConfig(
            sigma_p=float(cov_raw["sigma_p"]),
            sigma_v=float(cov_raw["sigma_v"]),
            sigma_theta=float(cov_raw["sigma_theta"]),
            sigma_ba=float(cov_raw["sigma_ba"]),
            sigma_bw=float(cov_raw["sigma_bw"]),
            sigma_g=float(cov_raw["sigma_g"]),
            sigma_bvo=float(cov_raw.get("sigma_bvo", 0.3)),
        ),
        control=_parse_control(raw),
        manual_control=_parse_manual_control(raw, base_dir=base_dir),
        automatic_control=_parse_automatic_control(raw, base_dir=base_dir),
        printing=PrintingConfig(**dict(raw.get("printing", {}) or {})),
        plotting=PlottingConfig(**dict(raw.get("plotting", {}) or {})),
        vo=vo_cfg,
    )


def load_app_config(config_path: str | Path) -> AppConfig:
    return _load_yaml_config(config_path)


def ned_position_from_gps(
    latitude_deg: float,
    longitude_deg: float,
    altitude_m: float,
    home_geopoint: Any,
) -> np.ndarray:
    lat0 = np.deg2rad(float(home_geopoint.latitude))
    h0 = float(home_geopoint.altitude)

    lat = np.deg2rad(latitude_deg)
    lon = np.deg2rad(longitude_deg)
    lon0 = np.deg2rad(float(home_geopoint.longitude))
    h = float(altitude_m)

    r_earth = 6378137.0
    d_north = (lat - lat0) * r_earth
    d_east = (lon - lon0) * r_earth * np.cos(lat0)
    d_down = -(h - h0)

    return np.array([d_north, d_east, d_down], dtype=float)


class LiveESKFRunner:
    def __init__(self, config_path: str | Path, create_live_plotter: bool = True):
        self.app_cfg = _load_yaml_config(config_path)

        self.vehicle_name = self.app_cfg.vehicle.name
        self.sensor_cfg = build_sensor_configs(
            settings_path=str(Path(self.app_cfg.paths.airsim_settings).expanduser()),
            vehicle_name=self.vehicle_name,
        )

        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()

        self.home_origin = self.client.getHomeGeoPoint(vehicle_name=self.vehicle_name)
        self.baro_alt_offset = self.home_origin.altitude
        self._vo_cam_pos_body_m = np.zeros(3, dtype=float)
        self._vo_cam_quat_body_from_camera_wxyz = np.array(
            [1.0, 0.0, 0.0, 0.0],
            dtype=float,
        )

        # Estimated constant translation between:
        # - GPS/home-referenced NED frame (used by filter state p)
        # - AirSim ground-truth position frame (vehicle start frame).
        self.gt_to_gps_ned_offset = np.zeros(3, dtype=float)

        self.state = ESKFState()
        imu0 = read_imu_sample(self.client, vehicle_name=self.vehicle_name)

        if self.app_cfg.sensors.use_gps:
            gps0 = self._read_startup_gps_sample()
            if gps0.valid:
                self.state.p = gps0.position_ned_m.copy()

                gt0 = self.client.simGetGroundTruthKinematics(vehicle_name=self.vehicle_name)
                gt0_p = np.array(
                    [gt0.position.x_val, gt0.position.y_val, gt0.position.z_val],
                    dtype=float,
                )
                self.gt_to_gps_ned_offset = gps0.position_ned_m - gt0_p
        else:
            gt0 = self.client.simGetGroundTruthKinematics(vehicle_name=self.vehicle_name)
            self.state.p = np.array(
                [gt0.position.x_val, gt0.position.y_val, gt0.position.z_val],
                dtype=float,
            )

        self.state.reset_covariance(
            sigma_p=self.app_cfg.initial_covariance.sigma_p,
            sigma_v=self.app_cfg.initial_covariance.sigma_v,
            sigma_theta=self.app_cfg.initial_covariance.sigma_theta,
            sigma_ba=self.app_cfg.initial_covariance.sigma_ba,
            sigma_bw=self.app_cfg.initial_covariance.sigma_bw,
            sigma_g=self.app_cfg.initial_covariance.sigma_g,
            sigma_bvo=self.app_cfg.initial_covariance.sigma_bvo,
        )

        vo_cfg = dict(self.app_cfg.vo or {})
        sigma_vo_bias_rw = float(vo_cfg.get("sigma_vo_bias_rw", 0.01))

        self.eskf = ESKF(
            state=self.state,
            sigma_acc_white=self.sensor_cfg.imu.sigma_acc_white,
            sigma_gyro_white=self.sensor_cfg.imu.sigma_gyro_white,
            sigma_acc_bias_rw=self.sensor_cfg.imu.sigma_acc_bias_rw,
            sigma_gyro_bias_rw=self.sensor_cfg.imu.sigma_gyro_bias_rw,
            sigma_vo_bias_rw=sigma_vo_bias_rw,
            use_exact_reset_jacobian=True,
        )

        self.prev_imu_t = imu0.t
        self.prev_gps_t = imu0.t
        self.prev_baro_t = imu0.t
        self.prev_mag_t = imu0.t
        self.prev_vo_t = imu0.t

        self.last_imu = imu0
        self.last_gps = None
        self.last_baro = None
        self.last_mag = None
        self.last_gt = None
        self.last_vo: VOMeasurement | None = None
        self.live_plotter: LivePositionPlotter | None = None
        self._plot_t0 = float(imu0.t)
        self._last_live_plot_wall = time.time()
        self._live_plot_period = max(0.0, float(self.app_cfg.plotting.airsim_period))
        self._create_live_plotter = bool(create_live_plotter)

        self.vo_estimator: DLVOPoseEstimator | None = None
        self._vo_client: airsim.MultirotorClient | None = None
        self._vo_lock = threading.Lock()
        self._vo_stop_event = threading.Event()
        self._vo_thread: threading.Thread | None = None
        self._vo_latest_measurement: VOMeasurement | None = None
        self._vo_ref_pos = self.state.p.copy()
        self._vo_ref_quat = self.state.q.copy()
        self.vo_period = 0.0
        self._vo_async_worker = False
        self.vo_measurement_covariance = np.diag([0.3**2, 0.3**2, 0.3**2]).astype(float)
        self.vo_absolute_position_covariance = np.diag([0.6**2, 0.6**2, 1e6]).astype(float)
        self._vo_anchor_pos: np.ndarray | None = None
        self._vo_anchor_quat_wxyz: np.ndarray | None = None
        self._vo_fusion_mode = "relative"
        self._vo_gate_enabled = False
        self._vo_gate_max_rel_t_norm_m = 0.0
        self._vo_gate_max_innovation_norm_m = 0.0
        self._vo_gate_max_mahalanobis_sq = 0.0
        self._vo_gate_max_position_correction_m = 0.0
        self._vo_relative_velocity_blend = 0.0
        self._vo_measurements_seen = 0
        self._vo_updates_accepted = 0
        self._vo_updates_rejected = 0
        self._vo_reject_rel_norm = 0
        self._vo_reject_innovation = 0
        self._vo_reject_mahalanobis = 0
        self._vo_worker_errors = 0
        self._vo_last_error: str | None = None
        if bool(vo_cfg.get("enabled", False)):
            self._resolve_vo_camera_extrinsics(vo_cfg)
            self._vo_client = airsim.MultirotorClient()
            self._vo_client.confirmConnection()
            self.vo_estimator = DLVOPoseEstimator(
                client=self._vo_client,
                vehicle_name=self.vehicle_name,
                config=vo_cfg,
            )
            self.vo_period = max(0.0, float(vo_cfg.get("period", 0.0)))
            self._vo_async_worker = bool(vo_cfg.get("async_worker", False))
            self.vo_measurement_covariance = self.vo_estimator.measurement_covariance.copy()
            abs_sigma_cfg = vo_cfg.get("absolute_position_sigma_xyz_m", [0.6, 0.6, 1e6])
            abs_sigma_xyz = np.asarray(abs_sigma_cfg, dtype=float).reshape(3)
            abs_sigma_xyz = np.maximum(abs_sigma_xyz, 1e-6)
            self.vo_absolute_position_covariance = np.diag(np.square(abs_sigma_xyz))
            fusion_mode_default = "absolute_position" if not self.app_cfg.sensors.use_gps else "relative"
            self._vo_fusion_mode = str(vo_cfg.get("fusion_mode", fusion_mode_default)).strip().lower()
            gate_cfg = dict(vo_cfg.get("relative_update_gate", {}) or {})
            self._vo_gate_enabled = bool(gate_cfg.get("enabled", False))
            self._vo_gate_max_rel_t_norm_m = max(
                0.0,
                float(gate_cfg.get("max_rel_t_norm_m", 0.0)),
            )
            self._vo_gate_max_innovation_norm_m = max(
                0.0,
                float(gate_cfg.get("max_innovation_norm_m", 0.0)),
            )
            self._vo_gate_max_mahalanobis_sq = max(
                0.0,
                float(gate_cfg.get("max_mahalanobis_sq", 0.0)),
            )
            self._vo_gate_max_position_correction_m = max(
                0.0,
                float(gate_cfg.get("max_position_correction_m", 0.0)),
            )
            self._vo_relative_velocity_blend = float(
                np.clip(vo_cfg.get("relative_update_velocity_blend", 0.0), 0.0, 1.0)
            )
            if self._vo_async_worker:
                self._start_vo_worker()

        if self._create_live_plotter and bool(self.app_cfg.plotting.live_enable):
            try:
                self.live_plotter = LivePositionPlotter(
                    cfg=LivePlotConfig(
                        enable=True,
                        max_points=int(self.app_cfg.plotting.live_max_points),
                        figure_title=str(self.app_cfg.plotting.live_title),
                    )
                )
                self.live_plotter.show(block=False)
            except Exception:
                self.live_plotter = None

    def _read_startup_gps_sample(self, timeout_s: float = 2.0):
        gps = read_gps_sample(
            client=self.client,
            home_geopoint=self.home_origin,
            ned_position_from_gps_fn=ned_position_from_gps,
            vehicle_name=self.vehicle_name,
        )
        if gps.valid:
            return gps

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            time.sleep(0.05)
            gps = read_gps_sample(
                client=self.client,
                home_geopoint=self.home_origin,
                ned_position_from_gps_fn=ned_position_from_gps,
                vehicle_name=self.vehicle_name,
            )
            if gps.valid:
                return gps

        return gps

    def _resolve_vo_camera_extrinsics(self, vo_cfg: dict[str, Any]) -> None:
        extr_cfg = dict(vo_cfg.get("camera_extrinsics", {}) or {})
        if extr_cfg:
            self._vo_cam_pos_body_m = np.asarray(
                extr_cfg.get("translation_body_m", [0.0, 0.0, 0.0]),
                dtype=float,
            ).reshape(3)
            self._vo_cam_quat_body_from_camera_wxyz = quat_normalize(
                np.asarray(
                    extr_cfg.get("quat_body_from_camera_wxyz", [1.0, 0.0, 0.0, 0.0]),
                    dtype=float,
                ).reshape(4)
            )
            return

        try:
            gt = self.client.simGetGroundTruthKinematics(vehicle_name=self.vehicle_name)
            p_body_n = np.array(
                [gt.position.x_val, gt.position.y_val, gt.position.z_val],
                dtype=float,
            )
            q_nb = quat_normalize(
                np.array(
                    [
                        gt.orientation.w_val,
                        gt.orientation.x_val,
                        gt.orientation.y_val,
                        gt.orientation.z_val,
                    ],
                    dtype=float,
                )
            )

            camera_name = str(vo_cfg.get("camera_name", "0"))
            camera_pose = self.client.simGetCameraInfo(
                camera_name,
                vehicle_name=self.vehicle_name,
            ).pose
            p_cam_n = np.array(
                [
                    camera_pose.position.x_val,
                    camera_pose.position.y_val,
                    camera_pose.position.z_val,
                ],
                dtype=float,
            )
            q_nc = quat_normalize(
                np.array(
                    [
                        camera_pose.orientation.w_val,
                        camera_pose.orientation.x_val,
                        camera_pose.orientation.y_val,
                        camera_pose.orientation.z_val,
                    ],
                    dtype=float,
                )
            )

            R_nb = quat_to_rotmat(q_nb)
            self._vo_cam_pos_body_m = R_nb.T @ (p_cam_n - p_body_n)
            self._vo_cam_quat_body_from_camera_wxyz = quat_normalize(
                quat_multiply(quat_conj(q_nb), q_nc)
            )
        except Exception as exc:
            print(
                "Warning: failed to estimate VO camera extrinsics from AirSim "
                f"({exc}); assuming camera frame equals body frame."
            )
            self._vo_cam_pos_body_m = np.zeros(3, dtype=float)
            self._vo_cam_quat_body_from_camera_wxyz = np.array(
                [1.0, 0.0, 0.0, 0.0],
                dtype=float,
            )

    def _body_pose_to_camera_pose(
        self,
        body_pos_n: np.ndarray,
        body_quat_wxyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        p_body_n = np.asarray(body_pos_n, dtype=float).reshape(3)
        q_nb = quat_normalize(np.asarray(body_quat_wxyz, dtype=float).reshape(4))
        R_nb = quat_to_rotmat(q_nb)

        p_cam_n = p_body_n + R_nb @ self._vo_cam_pos_body_m
        q_nc = quat_normalize(
            quat_multiply(q_nb, self._vo_cam_quat_body_from_camera_wxyz)
        )
        return p_cam_n, q_nc

    def _start_vo_worker(self) -> None:
        if self.vo_estimator is None:
            return
        if self._vo_thread is not None:
            return
        self._vo_stop_event.clear()
        self._vo_thread = threading.Thread(
            target=self._vo_worker_loop,
            name="fusion_vo_worker",
            daemon=True,
        )
        self._vo_thread.start()

    def _vo_worker_loop(self) -> None:
        next_due = time.monotonic()
        while not self._vo_stop_event.is_set():
            estimator = self.vo_estimator
            if estimator is None or not estimator.enabled:
                time.sleep(0.01)
                continue

            period = max(0.0, float(self.vo_period))
            if period > 0.0:
                now = time.monotonic()
                if now < next_due:
                    time.sleep(min(next_due - now, 0.01))
                    continue
                next_due = now + period

            with self._vo_lock:
                ref_pos = self._vo_ref_pos.copy()
                ref_quat = self._vo_ref_quat.copy()

            try:
                vo_meas = estimator.step(
                    reference_pos_ned=ref_pos,
                    reference_quat_wxyz=ref_quat,
                )
            except Exception as exc:
                self._vo_worker_errors += 1
                self._vo_last_error = f"{type(exc).__name__}: {exc}"
                if self._vo_worker_errors <= 3:
                    print(f"VO worker error: {self._vo_last_error}")
                time.sleep(0.01)
                continue

            if vo_meas is not None:
                with self._vo_lock:
                    self._vo_latest_measurement = vo_meas
            else:
                # Avoid busy spinning when no valid measurement is produced.
                time.sleep(0.001)

    def _update_vo_reference(self, ref_pos: np.ndarray, ref_quat: np.ndarray) -> None:
        with self._vo_lock:
            self._vo_ref_pos = np.asarray(ref_pos, dtype=float).reshape(3).copy()
            self._vo_ref_quat = np.asarray(ref_quat, dtype=float).reshape(4).copy()

    def _consume_vo_measurement(self) -> VOMeasurement | None:
        with self._vo_lock:
            vo_meas = self._vo_latest_measurement
            self._vo_latest_measurement = None
        return vo_meas

    def _reexpress_vo_bias_to_anchor(self, new_anchor_quat_wxyz: np.ndarray) -> ESKFState:
        state = self.eskf.get_state()

        if self._vo_anchor_quat_wxyz is None:
            return state

        q_old = np.asarray(self._vo_anchor_quat_wxyz, dtype=float).reshape(4)
        q_new = np.asarray(new_anchor_quat_wxyz, dtype=float).reshape(4)

        R_old = quat_to_rotmat(q_old)
        R_new = quat_to_rotmat(q_new)
        T_new_old = R_new.T @ R_old

        state.bvo = T_new_old @ state.bvo

        G = np.eye(ESKFState.error_size(), dtype=float)
        G[IDX_BVO, IDX_BVO] = T_new_old
        state.P = G @ state.P @ G.T
        state.P = 0.5 * (state.P + state.P.T)

        self.eskf.set_state(state)
        return state

    def synchronize_after_external_motion(self) -> None:
        imu = read_imu_sample(self.client, vehicle_name=self.vehicle_name)
        self.last_imu = imu
        self.prev_imu_t = imu.t
        self.prev_gps_t = imu.t
        self.prev_baro_t = imu.t
        self.prev_mag_t = imu.t
        self.prev_vo_t = imu.t

        state = self.eskf.get_state()
        if self.app_cfg.sensors.use_gps:
            gps = self._read_startup_gps_sample()
            self.last_gps = gps
            if gps.valid:
                state.p = gps.position_ned_m.copy()
        else:
            gt = self.client.simGetGroundTruthKinematics(vehicle_name=self.vehicle_name)
            self.last_gt = gt
            state.p = np.array(
                [gt.position.x_val, gt.position.y_val, gt.position.z_val],
                dtype=float,
            ) + self.gt_to_gps_ned_offset

        state.v = np.zeros(3, dtype=float)
        self.eskf.set_state(state)

        state = self.eskf.get_state()
        est_cam_pos, est_cam_quat_wxyz = self._body_pose_to_camera_pose(
            state.p,
            state.q,
        )
        self._update_vo_reference(ref_pos=est_cam_pos, ref_quat=est_cam_quat_wxyz)
        self._vo_anchor_pos = None
        self._vo_anchor_quat_wxyz = None
        with self._vo_lock:
            self._vo_latest_measurement = None
        if self.vo_estimator is not None and self.vo_estimator.enabled:
            self.vo_estimator.reset(
                reference_pos_ned=est_cam_pos,
                reference_quat_wxyz=est_cam_quat_wxyz,
                clear_bias=False,
            )

    def step(self) -> None:
        imu = read_imu_sample(self.client, vehicle_name=self.vehicle_name)
        self.last_imu = imu

        dt = imu.t - self.prev_imu_t
        if dt > 0.0 and dt >= self.app_cfg.periods.imu:
            max_predict_dt = max(float(self.app_cfg.periods.imu), 0.01)
            n_steps = max(1, int(np.ceil(dt / max_predict_dt)))
            dt_step = float(dt) / float(n_steps)
            for _ in range(n_steps):
                self.eskf.predict(
                    acc_m=imu.acc_mps2,
                    gyro_m=imu.gyro_rps,
                    dt=dt_step,
                )
            self.prev_imu_t = imu.t

        if self.app_cfg.sensors.use_gps:
            gps = read_gps_sample(
                client=self.client,
                home_geopoint=self.home_origin,
                ned_position_from_gps_fn=ned_position_from_gps,
                vehicle_name=self.vehicle_name,
            )
            self.last_gps = gps

            dt_gps = gps.t - self.prev_gps_t
            if gps.valid and dt_gps > 0.0 and dt_gps >= self.app_cfg.periods.gps:
                self.eskf.update_gps(
                    z_gps_pos=gps.position_ned_m,
                    R_gps=self.sensor_cfg.gps.R_gps,
                )
                self.prev_gps_t = gps.t

        if self.app_cfg.sensors.use_baro:
            baro = read_baro_sample(self.client, vehicle_name=self.vehicle_name)
            self.last_baro = baro

            dt_baro = baro.t - self.prev_baro_t
            if dt_baro > 0.0 and dt_baro >= self.app_cfg.periods.baro:
                self.eskf.update_baro(
                    z_baro_alt_m=(baro.altitude_m - self.baro_alt_offset),
                    sigma_baro_alt_m=self.sensor_cfg.baro.sigma_baro_alt_m,
                )
                self.prev_baro_t = baro.t

        if self.app_cfg.sensors.use_mag:
            mag = read_mag_sample(self.client, vehicle_name=self.vehicle_name)
            self.last_mag = mag

            dt_mag = mag.t - self.prev_mag_t
            if dt_mag > 0.0 and dt_mag >= self.app_cfg.periods.mag:
                if np.linalg.norm(mag.field_body) > 1e-9:
                    self.eskf.update_mag(
                        z_mag_b=mag.field_body,
                        mag_n=self.sensor_cfg.mag.mag_n,
                        R_mag=self.sensor_cfg.mag.R_mag,
                    )
                    self.prev_mag_t = mag.t

        if self.vo_estimator is not None and self.vo_estimator.enabled:
            est_state = self.eskf.get_state()
            est_cam_pos, est_cam_quat_wxyz = self._body_pose_to_camera_pose(
                est_state.p,
                est_state.q,
            )
            self._update_vo_reference(ref_pos=est_cam_pos, ref_quat=est_cam_quat_wxyz)

            if self._vo_async_worker:
                vo_meas = self._consume_vo_measurement()
            else:
                try:
                    vo_meas = self.vo_estimator.step(
                        reference_pos_ned=est_cam_pos,
                        reference_quat_wxyz=est_cam_quat_wxyz,
                    )
                except Exception as exc:
                    self._vo_worker_errors += 1
                    self._vo_last_error = f"{type(exc).__name__}: {exc}"
                    if self._vo_worker_errors <= 3:
                        print(f"VO step error: {self._vo_last_error}")
                    vo_meas = None
            self.last_vo = vo_meas
            if vo_meas is not None:
                self._vo_measurements_seen += 1
                dt_vo = vo_meas.timestamp_sec - self.prev_vo_t
                # VO measurements are already consecutive camera-frame deltas.
                # Do not downsample them here, otherwise the relative motion and
                # anchor interval become inconsistent.
                if dt_vo > 0.0:
                    if self._vo_anchor_pos is None:
                        self._vo_anchor_pos = est_cam_pos.copy()
                    if self._vo_anchor_quat_wxyz is None:
                        self._vo_anchor_quat_wxyz = est_cam_quat_wxyz.copy()

                    accept_vo_update = True
                    vo_anchor_quat_wxyz = np.asarray(
                        self._vo_anchor_quat_wxyz,
                        dtype=float,
                    ).reshape(4)
                    if self._vo_gate_enabled:
                        rel_t_norm = float(np.linalg.norm(vo_meas.rel_t_xyz))
                        if (
                            self._vo_gate_max_rel_t_norm_m > 0.0
                            and rel_t_norm > self._vo_gate_max_rel_t_norm_m
                        ):
                            accept_vo_update = False
                            self._vo_reject_rel_norm += 1

                        R_anchor = quat_to_rotmat(vo_anchor_quat_wxyz)
                        pred_rel_t = R_anchor.T @ (est_cam_pos - self._vo_anchor_pos)
                        pred_meas = pred_rel_t + est_state.bvo
                        innovation = vo_meas.rel_t_xyz - pred_meas
                        innov_norm = float(np.linalg.norm(innovation))
                        if (
                            self._vo_gate_max_innovation_norm_m > 0.0
                            and innov_norm > self._vo_gate_max_innovation_norm_m
                        ):
                            accept_vo_update = False
                            self._vo_reject_innovation += 1

                        if self._vo_gate_max_mahalanobis_sq > 0.0:
                            try:
                                innov_maha_sq = float(
                                    innovation.T
                                    @ np.linalg.inv(self.vo_measurement_covariance)
                                    @ innovation
                                )
                            except np.linalg.LinAlgError:
                                innov_maha_sq = float("inf")
                            if innov_maha_sq > self._vo_gate_max_mahalanobis_sq:
                                accept_vo_update = False
                                self._vo_reject_mahalanobis += 1

                    if accept_vo_update:
                        self._vo_updates_accepted += 1
                        if self._vo_fusion_mode == "absolute_position":
                            self.eskf.update_gps(
                                z_gps_pos=np.asarray(vo_meas.position_ned_m, dtype=float).reshape(3),
                                R_gps=self.vo_absolute_position_covariance,
                            )
                        else:
                            self.eskf.update_vo_relative(
                                z_vo_rel_t=vo_meas.rel_t_xyz,
                                anchor_pos=self._vo_anchor_pos,
                                anchor_quat_wxyz=vo_anchor_quat_wxyz,
                                R_vo_rel=self.vo_measurement_covariance,
                                cam_pos_body_m=self._vo_cam_pos_body_m,
                                cam_quat_body_from_camera_wxyz=self._vo_cam_quat_body_from_camera_wxyz,
                                max_position_correction_m=self._vo_gate_max_position_correction_m,
                            )
                        anchor_state = self.eskf.get_state()
                        if (
                            self._vo_fusion_mode == "relative"
                            and self._vo_relative_velocity_blend > 0.0
                            and dt_vo > 1e-6
                        ):
                            # Remove current VO-bias estimate before optional velocity blending.
                            rel_t_unbiased = vo_meas.rel_t_xyz - anchor_state.bvo
                            vel_vo_n = (quat_to_rotmat(vo_anchor_quat_wxyz) @ rel_t_unbiased) / dt_vo
                            state_blended = anchor_state.copy()
                            state_blended.v = (
                                (1.0 - self._vo_relative_velocity_blend) * state_blended.v
                                + self._vo_relative_velocity_blend * vel_vo_n
                            )
                            self.eskf.set_state(state_blended)
                            anchor_state = state_blended
                    else:
                        self._vo_updates_rejected += 1
                        anchor_state = est_state

                    anchor_cam_pos, anchor_cam_quat_wxyz = self._body_pose_to_camera_pose(
                        anchor_state.p,
                        anchor_state.q,
                    )
                    anchor_state = self._reexpress_vo_bias_to_anchor(
                        new_anchor_quat_wxyz=anchor_cam_quat_wxyz
                    )
                    self._vo_anchor_pos = anchor_cam_pos.copy()
                    self._vo_anchor_quat_wxyz = anchor_cam_quat_wxyz.copy()
                    self.prev_vo_t = vo_meas.timestamp_sec

        self.last_gt = self.client.simGetGroundTruthKinematics(
            vehicle_name=self.vehicle_name
        )

        if self.live_plotter is not None:
            now_wall = time.time()
            if self._live_plot_period <= 0.0 or (now_wall - self._last_live_plot_wall) >= self._live_plot_period:
                x = self.eskf.get_state()
                p_est = np.asarray(x.p, dtype=float).reshape(3)
                p_gt = np.array(
                    [
                        self.last_gt.position.x_val,
                        self.last_gt.position.y_val,
                        self.last_gt.position.z_val,
                    ],
                    dtype=float,
                ) + self.gt_to_gps_ned_offset
                t_plot = float(imu.t - self._plot_t0)
                self.live_plotter.update(t=t_plot, p_est=p_est, p_gt=p_gt)
                self._last_live_plot_wall = now_wall

    def get_estimate(self):
        return self.eskf.get_state()

    def close(self) -> None:
        self._vo_stop_event.set()
        if self._vo_thread is not None:
            self._vo_thread.join(timeout=1.0)
            self._vo_thread = None
        if self.vo_estimator is not None:
            self.vo_estimator.close()
        if self.live_plotter is not None:
            self.live_plotter.close()

    def get_ground_truth_arrays(self):
        if self.last_gt is None:
            self.last_gt = self.client.simGetGroundTruthKinematics(
                vehicle_name=self.vehicle_name
            )

        p_gt = np.array(
            [
                self.last_gt.position.x_val,
                self.last_gt.position.y_val,
                self.last_gt.position.z_val,
            ],
            dtype=float,
        )
        # Align AirSim GT frame to filter's GPS/home NED frame for fair comparison.
        p_gt = p_gt + self.gt_to_gps_ned_offset
        v_gt = np.array(
            [
                self.last_gt.linear_velocity.x_val,
                self.last_gt.linear_velocity.y_val,
                self.last_gt.linear_velocity.z_val,
            ],
            dtype=float,
        )
        q_gt = np.array(
            [
                self.last_gt.orientation.w_val,
                self.last_gt.orientation.x_val,
                self.last_gt.orientation.y_val,
                self.last_gt.orientation.z_val,
            ],
            dtype=float,
        )
        return p_gt, v_gt, q_gt
