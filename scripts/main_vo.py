from __future__ import annotations

import csv
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import airsim
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionUAV.runtime.automatic_control import AutomaticControlRunner
from fusionUAV.runtime.dl_vo import DLVOPoseEstimator, VOMeasurement
from fusionUAV.runtime.eskf_runtime import load_app_config
from fusionUAV.runtime.manual_control import ManualControlRunner
from fusionUAV.utils.rotations import quat_normalize
from fusionUAV.visualization.airsim_plot import AirSimPlotConfig, AirSimTrajectoryPlotter
from fusionUAV.visualization.live_plot import LivePlotConfig, LivePositionPlotter


def _reset_airsim(vehicle_name: str, timeout_s: float = 5.0) -> None:
    client = airsim.MultirotorClient()
    client.confirmConnection()
    try:
        pre_reset_gps_ts = float(client.getGpsData(vehicle_name=vehicle_name).time_stamp)
    except Exception:
        pre_reset_gps_ts = -1.0

    try:
        client.armDisarm(False, vehicle_name=vehicle_name)
        client.enableApiControl(False, vehicle_name=vehicle_name)
    except Exception:
        pass

    client.reset()

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        gt = client.simGetGroundTruthKinematics(vehicle_name=vehicle_name)
        p_gt = np.array([gt.position.x_val, gt.position.y_val, gt.position.z_val], dtype=float)
        gt_reset = np.linalg.norm(p_gt[:2]) <= 0.25 and abs(p_gt[2]) <= 1.0
        try:
            gps_ts = float(client.getGpsData(vehicle_name=vehicle_name).time_stamp)
            gps_fresh = gps_ts > pre_reset_gps_ts
        except Exception:
            gps_fresh = True
        if gt_reset and gps_fresh:
            return
        time.sleep(0.05)

    print("Warning: AirSim reset finished before GPS refreshed; startup alignment may be stale.")


def _ground_truth_pose(client: airsim.MultirotorClient, vehicle_name: str) -> tuple[np.ndarray, np.ndarray]:
    gt = client.simGetGroundTruthKinematics(vehicle_name=vehicle_name)
    p = np.array([gt.position.x_val, gt.position.y_val, gt.position.z_val], dtype=float)
    q = quat_normalize(
        np.array(
            [gt.orientation.w_val, gt.orientation.x_val, gt.orientation.y_val, gt.orientation.z_val],
            dtype=float,
        )
    )
    return p, q


def _start_controller_thread(controller) -> tuple[threading.Event, threading.Thread]:
    stop_event = threading.Event()

    def _loop() -> None:
        loop_sleep = float(getattr(controller.cfg, "loop_sleep", 0.02))
        sleep_sec = max(0.001, 0.5 * loop_sleep)
        while not stop_event.is_set() and not controller.stop_requested:
            controller.update()
            time.sleep(sleep_sec)

    thread = threading.Thread(
        target=_loop,
        name="dlvision_vo_control",
        daemon=True,
    )
    thread.start()
    return stop_event, thread


@dataclass
class VOLiveLogger:
    t_data: list[float] = field(default_factory=list)
    est_p: list[np.ndarray] = field(default_factory=list)
    gt_p: list[np.ndarray] = field(default_factory=list)
    est_q: list[np.ndarray] = field(default_factory=list)
    gt_q: list[np.ndarray] = field(default_factory=list)
    rel_t: list[np.ndarray] = field(default_factory=list)
    rel_r: list[np.ndarray] = field(default_factory=list)
    dt_sec: list[float] = field(default_factory=list)
    model_dt_sec: list[float] = field(default_factory=list)
    scale_factor: list[float] = field(default_factory=list)
    rel_t_norm_m: list[float] = field(default_factory=list)
    rel_rot_deg: list[float] = field(default_factory=list)
    bias_ready: list[int] = field(default_factory=list)
    bias_pairs: list[int] = field(default_factory=list)

    def append(
        self,
        t: float,
        p_est: np.ndarray,
        p_gt: np.ndarray,
        q_est: np.ndarray,
        q_gt: np.ndarray,
        vo_meas: VOMeasurement | None,
        estimator: DLVOPoseEstimator,
    ) -> None:
        self.t_data.append(float(t))
        self.est_p.append(np.asarray(p_est, dtype=float).reshape(3).copy())
        self.gt_p.append(np.asarray(p_gt, dtype=float).reshape(3).copy())
        self.est_q.append(np.asarray(q_est, dtype=float).reshape(4).copy())
        self.gt_q.append(np.asarray(q_gt, dtype=float).reshape(4).copy())

        if vo_meas is None:
            self.rel_t.append(np.full(3, np.nan, dtype=float))
            self.rel_r.append(np.full(3, np.nan, dtype=float))
            self.dt_sec.append(float("nan"))
            self.model_dt_sec.append(float("nan"))
            self.scale_factor.append(float("nan"))
            self.rel_t_norm_m.append(float("nan"))
            self.rel_rot_deg.append(float("nan"))
        else:
            self.rel_t.append(np.asarray(vo_meas.rel_t_xyz, dtype=float).reshape(3).copy())
            self.rel_r.append(np.asarray(vo_meas.rel_r_xyz, dtype=float).reshape(3).copy())
            self.dt_sec.append(float(vo_meas.dt_sec))
            self.model_dt_sec.append(float(vo_meas.model_dt_sec))
            self.scale_factor.append(float(vo_meas.scale_factor))
            self.rel_t_norm_m.append(float(vo_meas.rel_t_norm_m))
            self.rel_rot_deg.append(float(vo_meas.rel_rot_deg))

        self.bias_ready.append(int(bool(estimator._bias_ready)))
        self.bias_pairs.append(int(estimator._bias_pairs))

    def is_empty(self) -> bool:
        return len(self.t_data) == 0

    def finalize(self, root: Path, live_plotter: LivePositionPlotter | None = None) -> Path | None:
        if self.is_empty():
            return None

        output_dir = root / "outputs" / "live_vo" / datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir.mkdir(parents=True, exist_ok=True)
        self._save_csv(output_dir / "state_log.csv")
        self._save_position_plot(output_dir / "position_est_vs_gt.png")
        if live_plotter is not None:
            live_plotter.save_png(output_dir / "live_position_plot.png")
        return output_dir

    def _save_csv(self, output_path: Path) -> None:
        header = [
            "t",
            "p_est_x", "p_est_y", "p_est_z",
            "p_gt_x", "p_gt_y", "p_gt_z",
            "q_est_w", "q_est_x", "q_est_y", "q_est_z",
            "q_gt_w", "q_gt_x", "q_gt_y", "q_gt_z",
            "rel_t_x", "rel_t_y", "rel_t_z",
            "rel_r_x", "rel_r_y", "rel_r_z",
            "dt_sec", "model_dt_sec", "scale_factor",
            "rel_t_norm_m", "rel_rot_deg",
            "bias_ready", "bias_pairs",
        ]
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for idx, t in enumerate(self.t_data):
                writer.writerow(
                    [
                        t,
                        *self.est_p[idx],
                        *self.gt_p[idx],
                        *self.est_q[idx],
                        *self.gt_q[idx],
                        *self.rel_t[idx],
                        *self.rel_r[idx],
                        self.dt_sec[idx],
                        self.model_dt_sec[idx],
                        self.scale_factor[idx],
                        self.rel_t_norm_m[idx],
                        self.rel_rot_deg[idx],
                        self.bias_ready[idx],
                        self.bias_pairs[idx],
                    ]
                )

    def _save_position_plot(self, output_path: Path) -> None:
        t = np.asarray(self.t_data, dtype=float)
        est = np.asarray(self.est_p, dtype=float)
        gt = np.asarray(self.gt_p, dtype=float)

        fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
        ax_xy = axes[0, 0]
        ax_x = axes[0, 1]
        ax_y = axes[1, 0]
        ax_z = axes[1, 1]

        ax_xy.plot(gt[:, 0], gt[:, 1], color="black", linewidth=2.0, label="GT")
        ax_xy.plot(est[:, 0], est[:, 1], color="#d62728", linewidth=1.8, label="VO")
        ax_xy.set_title("XY Trajectory")
        ax_xy.set_xlabel("x [m]")
        ax_xy.set_ylabel("y [m]")
        ax_xy.grid(True, alpha=0.3)
        ax_xy.axis("equal")
        ax_xy.legend()

        series = [(ax_x, 0, "x [m]"), (ax_y, 1, "y [m]"), (ax_z, 2, "z [m]")]
        for ax, idx, ylabel in series:
            ax.plot(t, gt[:, idx], color="black", linewidth=2.0, linestyle="--", label="GT")
            ax.plot(t, est[:, idx], color="#d62728", linewidth=1.6, label="VO")
            ax.set_xlabel("time [s]")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

        ax_x.set_title("x vs time")
        ax_y.set_title("y vs time")
        ax_z.set_title("z vs time")
        fig.suptitle("Live VO Only: Estimate vs Ground Truth", fontsize=14)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)


def main() -> None:
    config_override = os.environ.get("DLVISION_CONFIG", "").strip()
    if config_override:
        config_path = Path(config_override).expanduser().resolve()
    else:
        config_path = ROOT / "configs" / "vo_only_live.yaml"

    app_cfg = load_app_config(config_path)
    _reset_airsim(vehicle_name=app_cfg.vehicle.name)

    vo_client = airsim.MultirotorClient()
    vo_client.confirmConnection()
    gt_client = airsim.MultirotorClient()
    gt_client.confirmConnection()

    vo_cfg = dict(app_cfg.vo or {})
    vo_cfg["enabled"] = True
    try:
        scale_xyz = np.asarray(vo_cfg.get("translation_scale_xyz", [1.0, 1.0, 1.0]), dtype=float).reshape(3)
        if abs(float(scale_xyz[2])) < 1e-9:
            print("Warning: VO-only config has z translation scale set to 0.0; z estimate will be invalid.")
    except Exception:
        pass
    estimator = DLVOPoseEstimator(
        client=vo_client,
        vehicle_name=app_cfg.vehicle.name,
        config=vo_cfg,
    )
    logger = VOLiveLogger()

    max_runtime_override = os.environ.get("DLVISION_MAX_RUNTIME_SEC", "").strip()
    max_runtime_sec = float(max_runtime_override) if max_runtime_override else 0.0
    control_loop_sleep = 0.001
    live_plot_period = 0.001

    airsim_plotter = AirSimTrajectoryPlotter(
        client=gt_client,
        cfg=AirSimPlotConfig(
            enable=app_cfg.plotting.airsim_enable,
            period=app_cfg.plotting.airsim_period,
            max_points=app_cfg.plotting.max_points,
            duration=app_cfg.plotting.duration,
        ),
    )

    live_plotter: LivePositionPlotter | None = None
    if app_cfg.plotting.live_enable:
        live_plotter = LivePositionPlotter(
            cfg=LivePlotConfig(
                enable=app_cfg.plotting.live_enable,
                max_points=app_cfg.plotting.live_max_points,
                figure_title="Live VO Only vs Ground Truth",
            )
        )
        live_plotter.show(block=False)

    controller = None
    controller_stop_event: threading.Event | None = None
    controller_thread: threading.Thread | None = None
    control_mode = app_cfg.control.mode.strip().lower()
    if control_mode in {"manual", "automatic"}:
        control_client = airsim.MultirotorClient()
        control_client.confirmConnection()
        if control_mode == "manual":
            controller = ManualControlRunner(
                client=control_client,
                vehicle_name=app_cfg.vehicle.name,
                cfg=app_cfg.manual_control,
            )
        else:
            controller = AutomaticControlRunner(
                client=control_client,
                vehicle_name=app_cfg.vehicle.name,
                cfg=app_cfg.automatic_control,
            )
        controller.start()
        gt_p0, gt_q0 = _ground_truth_pose(gt_client, app_cfg.vehicle.name)
        estimator.reset(reference_pos_ned=gt_p0, reference_quat_wxyz=gt_q0, clear_bias=False)
        controller_stop_event, controller_thread = _start_controller_thread(controller)
    elif control_mode != "off":
        raise ValueError(f"Unsupported control mode: {app_cfg.control.mode}")

    if controller is None:
        gt_p0, gt_q0 = _ground_truth_pose(gt_client, app_cfg.vehicle.name)
        estimator.reset(reference_pos_ned=gt_p0, reference_quat_wxyz=gt_q0, clear_bias=False)

    est_p, seed_q = _ground_truth_pose(gt_client, app_cfg.vehicle.name)

    start_t = time.time()
    last_airsim_plot_t = 0.0
    last_live_plot_t = 0.0
    last_state_print_t = 0.0

    try:
        while True:
            if max_runtime_sec > 0.0 and (time.time() - start_t) >= max_runtime_sec:
                print(f"Reached max runtime of {max_runtime_sec:.1f} s.")
                break
            if controller is not None and controller.stop_requested:
                print(f"{control_mode} control requested stop.")
                break

            vo_meas = estimator.step(reference_pos_ned=est_p, reference_quat_wxyz=seed_q)
            if vo_meas is not None:
                est_p = np.asarray(vo_meas.position_ned_m, dtype=float).reshape(3).copy()

            p_gt, q_gt = _ground_truth_pose(gt_client, app_cfg.vehicle.name)
            _, q_est = estimator.get_pose()
            if q_est is None:
                q_est = seed_q.copy()
            wall_t = time.time()
            sample_t = wall_t - start_t

            logger.append(
                t=sample_t,
                p_est=est_p,
                p_gt=p_gt,
                q_est=q_est,
                q_gt=q_gt,
                vo_meas=vo_meas,
                estimator=estimator,
            )

            do_live_plot = (
                live_plotter is not None
                and (wall_t - last_live_plot_t) >= live_plot_period
            )
            do_airsim_plot = (
                airsim_plotter.cfg.enable
                and (wall_t - last_airsim_plot_t) >= airsim_plotter.cfg.period
            )
            do_state_print = (
                (wall_t - last_state_print_t) >= app_cfg.printing.state_period
            )

            if do_live_plot or do_airsim_plot or do_state_print:
                if do_live_plot and live_plotter is not None:
                    live_plotter.update(
                        t=sample_t,
                        p_est=est_p,
                        p_gt=p_gt,
                    )
                    last_live_plot_t = wall_t

                if do_airsim_plot:
                    airsim_plotter.update(
                        p_gt=p_gt,
                        p_est=est_p,
                    )
                    last_airsim_plot_t = wall_t

                if do_state_print:
                    pos_err = est_p - p_gt
                    if vo_meas is None:
                        print(
                            f"p_est={np.round(est_p, 3)} | "
                            f"p_gt={np.round(p_gt, 3)} | "
                            f"err={np.round(pos_err, 3)} | "
                            f"vo=waiting | bias_ready={estimator._bias_ready} pairs={estimator._bias_pairs}"
                        )
                    else:
                        print(
                            f"p_est={np.round(est_p, 3)} | "
                            f"p_gt={np.round(p_gt, 3)} | "
                            f"err={np.round(pos_err, 3)} | "
                            f"rel_t={np.round(vo_meas.rel_t_xyz, 3)} dt={vo_meas.dt_sec:.3f}s "
                            f"model_dt={vo_meas.model_dt_sec:.3f}s"
                        )
                    last_state_print_t = wall_t

            time.sleep(control_loop_sleep)

    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if controller_stop_event is not None:
            controller_stop_event.set()
        if controller_thread is not None:
            controller_thread.join(timeout=1.0)
        if controller is not None:
            try:
                controller.stop()
            except Exception as exc:
                print(f"Controller shutdown warning: {exc}")
        estimator.close()
        if not logger.is_empty():
            try:
                output_dir = logger.finalize(ROOT, live_plotter=live_plotter)
                if output_dir is not None:
                    print(f"Saved run artifacts to {output_dir}")
            except Exception as exc:
                print(f"Failed to save run history: {exc}")
        if live_plotter is not None:
            live_plotter.close()


if __name__ == "__main__":
    main()
