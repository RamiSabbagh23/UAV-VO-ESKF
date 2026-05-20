from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import airsim
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionUAV.runtime.automatic_control import AutomaticControlConfig, AutomaticControlRunner, AutomaticControlStep
from fusionUAV.runtime.dl_vo import DLVOPoseEstimator
from fusionUAV.runtime.eskf_runtime import LiveESKFRunner, load_app_config
from fusionUAV.utils.rotations import quat_normalize


@dataclass
class MissionSpec:
    takeoff_target_z_m: float
    takeoff_timeout_s: float
    settle_sec: float
    loop_sleep_sec: float
    gt_resample_dt_sec: float
    gt_match_max_deviation_m: float
    max_attempts_per_mode: int
    steps: list[AutomaticControlStep]

    @property
    def duration_sec(self) -> float:
        return float(sum(float(step.duration) for step in self.steps))


@dataclass
class RunTrace:
    mode_name: str
    attempt: int
    t: np.ndarray
    est_p: np.ndarray
    gt_p: np.ndarray
    final_err_xyz: np.ndarray
    final_err_norm_m: float
    max_err_norm_m: float
    gt_match_max_m: float
    gt_match_rms_m: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark shared 30s command set across VO/ESKF modes.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "eskf_config.yaml",
        help="Base live ESKF config.",
    )
    parser.add_argument(
        "--vo-config",
        type=Path,
        default=ROOT / "configs" / "vo_only_live.yaml",
        help="Base live VO-only config used for the vo_only mode.",
    )
    parser.add_argument(
        "--mission",
        type=Path,
        default=ROOT / "configs" / "benchmark_modes_30s.yaml",
        help="Benchmark mission definition.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults to outputs/mode_benchmarks/<timestamp>.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        help=(
            "Optional subset of modes to run. Choices: vo_only, eskf_gps_no_vo, "
            "eskf_no_gps_no_vo, eskf_no_gps_with_vo."
        ),
    )
    return parser.parse_args()


def _load_mission(path: Path) -> MissionSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mission_raw = dict(raw.get("mission", {}) or {})
    steps = [AutomaticControlStep(**dict(step)) for step in mission_raw.pop("steps", [])]
    return MissionSpec(steps=steps, **mission_raw)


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


def _takeoff_and_move_to_z(
    client: airsim.MultirotorClient,
    vehicle_name: str,
    target_z_m: float,
    timeout_s: float,
) -> None:
    client.enableApiControl(True, vehicle_name=vehicle_name)
    client.armDisarm(True, vehicle_name=vehicle_name)
    client.takeoffAsync(vehicle_name=vehicle_name).join()
    client.moveToZAsync(z=float(target_z_m), velocity=1.0, vehicle_name=vehicle_name).join()

    deadline = time.monotonic() + max(0.1, float(timeout_s))
    while time.monotonic() < deadline:
        p_gt, _ = _ground_truth_pose(client, vehicle_name)
        if float(p_gt[2]) <= float(target_z_m) + 0.15:
            return
        time.sleep(0.05)
    print("Warning: benchmark takeoff did not confirm target altitude.")


def _land_and_release(client: airsim.MultirotorClient, vehicle_name: str) -> None:
    try:
        client.landAsync(vehicle_name=vehicle_name).join()
    except Exception:
        pass
    try:
        client.armDisarm(False, vehicle_name=vehicle_name)
        client.enableApiControl(False, vehicle_name=vehicle_name)
    except Exception:
        pass


def _build_benchmark_control_cfg(base_cfg: AutomaticControlConfig, mission: MissionSpec) -> AutomaticControlConfig:
    return AutomaticControlConfig(
        loop_sleep=float(base_cfg.loop_sleep),
        takeoff_on_start=False,
        takeoff_target_z_m=float(base_cfg.takeoff_target_z_m),
        takeoff_timeout_s=float(base_cfg.takeoff_timeout_s),
        startup_hover_duration=0.0,
        finish_hover_duration=0.0,
        land_on_finish=False,
        use_recorded_commands=False,
        recorded_commands_path=str(base_cfg.recorded_commands_path),
        recorded_max_speed_mps=float(base_cfg.recorded_max_speed_mps),
        recorded_allow_multiple_takeoffs=bool(base_cfg.recorded_allow_multiple_takeoffs),
        recorded_allow_multiple_lands=bool(base_cfg.recorded_allow_multiple_lands),
        steps=[AutomaticControlStep(**asdict(step)) for step in mission.steps],
    )


def _start_controller_thread(controller: AutomaticControlRunner) -> tuple[threading.Event, threading.Thread]:
    stop_event = threading.Event()

    def _loop() -> None:
        sleep_sec = max(0.001, float(controller.cfg.loop_sleep) * 0.5)
        while not stop_event.is_set() and not controller.stop_requested:
            controller.update()
            time.sleep(sleep_sec)

    thread = threading.Thread(target=_loop, name="benchmark_control", daemon=True)
    thread.start()
    return stop_event, thread


def _mode_overrides(mode_name: str) -> dict[str, Any]:
    if mode_name == "vo_only":
        return {}
    if mode_name == "eskf_gps_no_vo":
        return {
            "sensors": {"use_gps": True, "use_baro": True, "use_mag": True, "use_vo": False},
        }
    if mode_name == "eskf_no_gps_no_vo":
        return {
            "sensors": {"use_gps": False, "use_baro": True, "use_mag": True, "use_vo": False},
        }
    if mode_name == "eskf_no_gps_with_vo":
        return {
            "sensors": {"use_gps": False, "use_baro": True, "use_mag": True, "use_vo": True},
        }
    raise ValueError(f"Unsupported mode: {mode_name}")


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_update(dst[key], value)
        else:
            dst[key] = value
    return dst


def _write_mode_config(
    output_dir: Path,
    mode_name: str,
    base_raw_cfg: dict[str, Any],
) -> Path:
    cfg = json.loads(json.dumps(base_raw_cfg))
    _deep_update(cfg, _mode_overrides(mode_name))
    cfg.setdefault("control", {})["mode"] = "off"
    cfg.setdefault("plotting", {})["live_enable"] = False
    cfg.setdefault("plotting", {})["airsim_enable"] = False
    cfg.setdefault("printing", {})["state_period"] = 1000.0
    cfg_path = output_dir / f"{mode_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def _interp_xyz(t_src: np.ndarray, xyz_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    out = np.zeros((t_dst.size, 3), dtype=float)
    for i in range(3):
        out[:, i] = np.interp(t_dst, t_src, xyz_src[:, i])
    return out


def _gt_mismatch(reference: RunTrace, candidate_t: np.ndarray, candidate_gt: np.ndarray) -> tuple[float, float]:
    t_min = max(float(reference.t[0]), float(candidate_t[0]))
    t_max = min(float(reference.t[-1]), float(candidate_t[-1]))
    if t_max <= t_min:
        return float("inf"), float("inf")
    dt = max(1e-3, float(np.median(np.diff(reference.t))) if reference.t.size > 1 else 0.05)
    t_common = np.arange(t_min, t_max + 0.5 * dt, dt, dtype=float)
    gt_ref = _interp_xyz(reference.t, reference.gt_p, t_common)
    gt_cmp = _interp_xyz(candidate_t, candidate_gt, t_common)
    diff = gt_cmp - gt_ref
    norms = np.linalg.norm(diff, axis=1)
    return float(np.max(norms)), float(np.sqrt(np.mean(np.square(norms))))


def _run_eskf_mode(
    mode_name: str,
    cfg_path: Path,
    mission: MissionSpec,
    control_cfg: AutomaticControlConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    app_cfg = load_app_config(cfg_path)
    _reset_airsim(vehicle_name=app_cfg.vehicle.name)

    control_client = airsim.MultirotorClient()
    control_client.confirmConnection()
    _takeoff_and_move_to_z(
        client=control_client,
        vehicle_name=app_cfg.vehicle.name,
        target_z_m=mission.takeoff_target_z_m,
        timeout_s=mission.takeoff_timeout_s,
    )
    time.sleep(mission.settle_sec)

    runner = LiveESKFRunner(cfg_path, create_live_plotter=False)
    controller = AutomaticControlRunner(
        client=control_client,
        vehicle_name=app_cfg.vehicle.name,
        cfg=control_cfg,
    )
    controller.start()
    runner.synchronize_after_external_motion()
    control_stop_event, control_thread = _start_controller_thread(controller)

    t_hist: list[float] = []
    est_hist: list[np.ndarray] = []
    gt_hist: list[np.ndarray] = []

    start_t = time.time()
    x0 = runner.get_estimate()
    p_gt0, _, _ = runner.get_ground_truth_arrays()
    t_hist.append(0.0)
    est_hist.append(np.asarray(x0.p, dtype=float).reshape(3).copy())
    gt_hist.append(np.asarray(p_gt0, dtype=float).reshape(3).copy())
    try:
        while True:
            runner.step()
            t_now = float(time.time() - start_t)
            x = runner.get_estimate()
            p_gt, _, _ = runner.get_ground_truth_arrays()
            t_hist.append(t_now)
            est_hist.append(np.asarray(x.p, dtype=float).reshape(3).copy())
            gt_hist.append(np.asarray(p_gt, dtype=float).reshape(3).copy())
            if controller.stop_requested or t_now >= mission.duration_sec:
                break
            time.sleep(mission.loop_sleep_sec)
    finally:
        control_stop_event.set()
        control_thread.join(timeout=1.0)
        controller.stop()
        runner.close()
        _land_and_release(control_client, app_cfg.vehicle.name)

    return np.asarray(t_hist, dtype=float), np.asarray(est_hist, dtype=float), np.asarray(gt_hist, dtype=float)


def _run_vo_only_mode(
    cfg_path: Path,
    mission: MissionSpec,
    control_cfg: AutomaticControlConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    app_cfg = load_app_config(cfg_path)
    _reset_airsim(vehicle_name=app_cfg.vehicle.name)

    control_client = airsim.MultirotorClient()
    control_client.confirmConnection()
    gt_client = airsim.MultirotorClient()
    gt_client.confirmConnection()
    _takeoff_and_move_to_z(
        client=control_client,
        vehicle_name=app_cfg.vehicle.name,
        target_z_m=mission.takeoff_target_z_m,
        timeout_s=mission.takeoff_timeout_s,
    )
    time.sleep(mission.settle_sec)

    vo_client = airsim.MultirotorClient()
    vo_client.confirmConnection()
    vo_cfg = dict(app_cfg.vo or {})
    vo_cfg["enabled"] = True
    estimator = DLVOPoseEstimator(
        client=vo_client,
        vehicle_name=app_cfg.vehicle.name,
        config=vo_cfg,
    )

    controller = AutomaticControlRunner(
        client=control_client,
        vehicle_name=app_cfg.vehicle.name,
        cfg=control_cfg,
    )
    controller.start()

    gt_p0, gt_q0 = _ground_truth_pose(gt_client, app_cfg.vehicle.name)
    estimator.reset(reference_pos_ned=gt_p0, reference_quat_wxyz=gt_q0, clear_bias=False)
    est_p = gt_p0.copy()
    est_q = gt_q0.copy()

    control_stop_event, control_thread = _start_controller_thread(controller)

    t_hist: list[float] = []
    est_hist: list[np.ndarray] = []
    gt_hist: list[np.ndarray] = []

    start_t = time.time()
    gt_p_start, _ = _ground_truth_pose(gt_client, app_cfg.vehicle.name)
    t_hist.append(0.0)
    est_hist.append(est_p.copy())
    gt_hist.append(gt_p_start.copy())
    try:
        while True:
            meas = estimator.step(reference_pos_ned=est_p, reference_quat_wxyz=est_q)
            if meas is not None:
                est_p = np.asarray(meas.position_ned_m, dtype=float).reshape(3).copy()
                est_q = np.asarray(meas.anchor_quat_wxyz, dtype=float).reshape(4).copy()

            gt_p, _ = _ground_truth_pose(gt_client, app_cfg.vehicle.name)
            t_now = float(time.time() - start_t)
            t_hist.append(t_now)
            est_hist.append(est_p.copy())
            gt_hist.append(gt_p.copy())
            if controller.stop_requested or t_now >= mission.duration_sec:
                break
            time.sleep(mission.loop_sleep_sec)
    finally:
        control_stop_event.set()
        control_thread.join(timeout=1.0)
        controller.stop()
        estimator.close()
        _land_and_release(control_client, app_cfg.vehicle.name)

    return np.asarray(t_hist, dtype=float), np.asarray(est_hist, dtype=float), np.asarray(gt_hist, dtype=float)


def _write_trace_csv(output_dir: Path, trace: RunTrace) -> None:
    csv_path = output_dir / f"{trace.mode_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "t",
                "est_x",
                "est_y",
                "est_z",
                "gt_x",
                "gt_y",
                "gt_z",
            ]
        )
        for idx in range(trace.t.size):
            writer.writerow(
                [
                    float(trace.t[idx]),
                    *trace.est_p[idx].tolist(),
                    *trace.gt_p[idx].tolist(),
                ]
            )


def _save_summary(output_dir: Path, traces: list[RunTrace]) -> None:
    summary = {
        trace.mode_name: {
            "attempt": int(trace.attempt),
            "final_err_xyz": [float(v) for v in trace.final_err_xyz.tolist()],
            "final_err_norm_m": float(trace.final_err_norm_m),
            "max_err_norm_m": float(trace.max_err_norm_m),
            "gt_match_max_m": float(trace.gt_match_max_m),
            "gt_match_rms_m": float(trace.gt_match_rms_m),
        }
        for trace in traces
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _plot_comparison(output_dir: Path, reference: RunTrace, traces: list[RunTrace], mission: MissionSpec) -> None:
    colors = {
        "vo_only": "#d62728",
        "eskf_gps_no_vo": "#1f77b4",
        "eskf_no_gps_no_vo": "#9467bd",
        "eskf_no_gps_with_vo": "#ff7f0e",
    }

    t_common = np.arange(
        max(0.0, float(reference.t[0])),
        float(reference.t[-1]) + 0.5 * mission.gt_resample_dt_sec,
        mission.gt_resample_dt_sec,
        dtype=float,
    )
    gt_ref = _interp_xyz(reference.t, reference.gt_p, t_common)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    ax_xy = axes[0, 0]
    ax_x = axes[0, 1]
    ax_y = axes[1, 0]
    ax_z = axes[1, 1]

    ax_xy.plot(gt_ref[:, 0], gt_ref[:, 1], color="black", linewidth=2.0, label="GT")
    for trace in traces:
        est_interp = _interp_xyz(trace.t, trace.est_p, t_common)
        color = colors.get(trace.mode_name, None)
        label = trace.mode_name.replace("_", " ")
        ax_xy.plot(est_interp[:, 0], est_interp[:, 1], linewidth=1.8, label=label, color=color)
        ax_x.plot(t_common, est_interp[:, 0], linewidth=1.6, label=label, color=color)
        ax_y.plot(t_common, est_interp[:, 1], linewidth=1.6, label=label, color=color)
        ax_z.plot(t_common, est_interp[:, 2], linewidth=1.6, label=label, color=color)

    ax_x.plot(t_common, gt_ref[:, 0], color="black", linewidth=2.0, linestyle="--", label="GT")
    ax_y.plot(t_common, gt_ref[:, 1], color="black", linewidth=2.0, linestyle="--", label="GT")
    ax_z.plot(t_common, gt_ref[:, 2], color="black", linewidth=2.0, linestyle="--", label="GT")

    ax_xy.set_title("XY Trajectory")
    ax_xy.set_xlabel("x [m]")
    ax_xy.set_ylabel("y [m]")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.axis("equal")

    for ax, title, idx in [(ax_x, "x vs time", 0), (ax_y, "y vs time", 1), (ax_z, "z vs time", 2)]:
        ax.set_title(title)
        ax.set_xlabel("time [s]")
        ax.set_ylabel(["x [m]", "y [m]", "z [m]"][idx])
        ax.grid(True, alpha=0.3)

    handles, labels = ax_xy.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("30s Shared Mission: Mode Comparison vs Ground Truth", fontsize=14)
    fig.savefig(output_dir / "comparison_vs_gt.png", dpi=180)
    plt.close(fig)


def _make_trace(
    mode_name: str,
    attempt: int,
    t: np.ndarray,
    est_p: np.ndarray,
    gt_p: np.ndarray,
    reference: RunTrace | None,
) -> RunTrace:
    err = est_p - gt_p
    err_norm = np.linalg.norm(err, axis=1)
    final_err_xyz = err[-1]
    final_err_norm_m = float(err_norm[-1])
    max_err_norm_m = float(np.max(err_norm))
    if reference is None:
        gt_match_max_m = 0.0
        gt_match_rms_m = 0.0
    else:
        gt_match_max_m, gt_match_rms_m = _gt_mismatch(reference, t, gt_p)
    return RunTrace(
        mode_name=mode_name,
        attempt=attempt,
        t=t,
        est_p=est_p,
        gt_p=gt_p,
        final_err_xyz=final_err_xyz,
        final_err_norm_m=final_err_norm_m,
        max_err_norm_m=max_err_norm_m,
        gt_match_max_m=gt_match_max_m,
        gt_match_rms_m=gt_match_rms_m,
    )


def main() -> None:
    args = _parse_args()
    base_cfg_path = args.config.expanduser().resolve()
    vo_cfg_path = args.vo_config.expanduser().resolve()
    mission_path = args.mission.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else ROOT / "outputs" / "mode_benchmarks" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    mission = _load_mission(mission_path)
    base_raw_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8")) or {}
    vo_raw_cfg = yaml.safe_load(vo_cfg_path.read_text(encoding="utf-8")) or {}
    app_cfg = load_app_config(base_cfg_path)
    control_cfg = _build_benchmark_control_cfg(app_cfg.automatic_control, mission)

    all_modes = [
        "eskf_gps_no_vo",
        "vo_only",
        "eskf_no_gps_no_vo",
        "eskf_no_gps_with_vo",
    ]
    if args.modes:
        requested = [str(mode).strip() for mode in args.modes if str(mode).strip()]
        invalid = [mode for mode in requested if mode not in all_modes]
        if invalid:
            raise ValueError(f"Unsupported mode(s): {', '.join(invalid)}")
        mode_order = requested
    else:
        mode_order = list(all_modes)

    traces: list[RunTrace] = []
    reference: RunTrace | None = None

    (output_dir / "mission.yaml").write_text(mission_path.read_text(encoding="utf-8"), encoding="utf-8")
    mode_cfg_paths = {
        mode_name: _write_mode_config(output_dir, mode_name, base_raw_cfg)
        for mode_name in sorted(mode for mode in mode_order if mode != "vo_only")
    }
    if "vo_only" in mode_order:
        mode_cfg_paths["vo_only"] = _write_mode_config(output_dir, "vo_only", vo_raw_cfg)

    for mode_name in mode_order:
        best_trace: RunTrace | None = None
        max_attempts = max(1, int(mission.max_attempts_per_mode))
        for attempt in range(1, max_attempts + 1):
            print(f"[{mode_name}] attempt {attempt}/{max_attempts}")
            if mode_name == "vo_only":
                t, est_p, gt_p = _run_vo_only_mode(
                    cfg_path=mode_cfg_paths["vo_only"],
                    mission=mission,
                    control_cfg=control_cfg,
                )
            else:
                t, est_p, gt_p = _run_eskf_mode(
                    mode_name=mode_name,
                    cfg_path=mode_cfg_paths[mode_name],
                    mission=mission,
                    control_cfg=control_cfg,
                )
            trace = _make_trace(
                mode_name=mode_name,
                attempt=attempt,
                t=t,
                est_p=est_p,
                gt_p=gt_p,
                reference=reference,
            )
            if reference is None:
                best_trace = trace
                break
            if trace.gt_match_max_m <= float(mission.gt_match_max_deviation_m):
                best_trace = trace
                break
            best_trace = trace
            print(
                f"[{mode_name}] GT mismatch {trace.gt_match_max_m:.3f} m exceeds "
                f"{mission.gt_match_max_deviation_m:.3f} m; retrying."
            )

        if best_trace is None:
            raise RuntimeError(f"Failed to produce trace for mode {mode_name}")
        traces.append(best_trace)
        if reference is None:
            reference = best_trace
        _write_trace_csv(output_dir, best_trace)
        print(
            f"[{mode_name}] final_err={best_trace.final_err_norm_m:.3f} m | "
            f"max_err={best_trace.max_err_norm_m:.3f} m | "
            f"gt_match_max={best_trace.gt_match_max_m:.3f} m"
        )

    if reference is None:
        raise RuntimeError("No benchmark traces were generated.")

    _save_summary(output_dir, traces)
    _plot_comparison(output_dir, reference, traces, mission)
    print(f"Saved benchmark outputs to {output_dir}")


if __name__ == "__main__":
    main()
