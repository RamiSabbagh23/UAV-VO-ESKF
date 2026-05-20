from __future__ import annotations

import math
import multiprocessing as mp
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import airsim
import numpy as np
import torch
from PIL import Image

from vonet.models import ModifiedResNet50PoseNet, PWCMatchingNet, TartanVOModel
from vonet.utils.math_utils import compose_pose, normalize_quat


@dataclass
class _AcceptedFrame:
    image_rgb: np.ndarray
    timestamp_sec: float
    gt_pos_xyz: np.ndarray
    gt_quat_wxyz: np.ndarray


@dataclass
class VOMeasurement:
    timestamp_sec: float
    anchor_timestamp_sec: float
    position_ned_m: np.ndarray
    anchor_quat_wxyz: np.ndarray
    rel_t_xyz: np.ndarray
    rel_r_xyz: np.ndarray
    dt_sec: float
    model_dt_sec: float
    scale_factor: float
    rel_t_norm_m: float
    rel_rot_deg: float
    anchor_gt_pos_xyz: np.ndarray
    anchor_gt_quat_wxyz: np.ndarray
    end_gt_pos_xyz: np.ndarray
    end_gt_quat_wxyz: np.ndarray


def _resolve_device(device_cfg: str) -> torch.device:
    mode = str(device_cfg).strip().lower()
    if mode in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device but CUDA is not available")
        return torch.device("cuda")
    if mode == "cpu":
        return torch.device("cpu")
    return torch.device(mode)


def _load_model_checkpoint(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> dict[str, float]:
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        meta = {
            "flow_norm": float(ckpt.get("flow_norm", 20.0)),
        }
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
        meta = {"flow_norm": 20.0}
    elif isinstance(ckpt, dict):
        state = ckpt
        meta = {"flow_norm": 20.0}
    else:
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        stripped = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(stripped, strict=True)
    return meta


def _build_runtime_model(cfg: dict[str, Any], device: torch.device) -> tuple[TartanVOModel, float]:
    checkpoint_raw = str(cfg.get("checkpoint", "")).strip()
    if not checkpoint_raw:
        raise ValueError("VO fusion is enabled but no checkpoint path was provided.")
    checkpoint_path = Path(checkpoint_raw).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"VO checkpoint not found: {checkpoint_path}")

    flow_norm = float(cfg.get("flow_norm", 20.0))
    pwc = PWCMatchingNet(
        max_displacement=int(cfg.get("max_displacement", 4)),
        flow_norm=flow_norm,
    )
    pose_net = ModifiedResNet50PoseNet(input_channels=4)
    model = TartanVOModel(matching_net=pwc, pose_net=pose_net).to(device)
    ckpt_meta = _load_model_checkpoint(model, checkpoint_path=checkpoint_path, device=device)
    flow_norm = float(ckpt_meta.get("flow_norm", flow_norm))
    model.eval()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    return model, flow_norm


def _vo_inference_worker_main(
    cfg: dict[str, Any],
    intrinsics_np: np.ndarray,
    job_queue: Any,
    result_queue: Any,
) -> None:
    try:
        cpu_threads = int(cfg.get("cpu_threads", 0) or 0)
        if cpu_threads > 0:
            torch.set_num_threads(cpu_threads)
        interop_threads = int(cfg.get("cpu_interop_threads", 1) or 1)
        if interop_threads > 0:
            try:
                torch.set_num_interop_threads(interop_threads)
            except RuntimeError:
                pass

        device = _resolve_device(str(cfg.get("device", "auto")))
        model, flow_norm = _build_runtime_model(cfg=cfg, device=device)
        image_h = int(cfg.get("image_height", 144))
        image_w = int(cfg.get("image_width", 256))
        intrinsics_t = torch.from_numpy(np.asarray(intrinsics_np, dtype=np.float32)).unsqueeze(0).to(
            device=device,
            non_blocking=True,
        )
        result_queue.put(("ready", flow_norm, 0.0, ""))

        while True:
            item = job_queue.get()
            if item is None:
                break
            job_id, image0_rgb, image1_rgb = item
            infer_t0 = time.perf_counter()
            with torch.inference_mode():
                image0_t = _prepare_image_tensor(
                    np.asarray(image0_rgb, dtype=np.uint8),
                    target_h=image_h,
                    target_w=image_w,
                    device=device,
                )
                image1_t = _prepare_image_tensor(
                    np.asarray(image1_rgb, dtype=np.uint8),
                    target_h=image_h,
                    target_w=image_w,
                    device=device,
                )
                _, rel_pose_pred = model(image0_t, image1_t, intrinsics_t)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            rel_pose = rel_pose_pred[0].detach().cpu().numpy().astype(np.float64)
            infer_wall_sec = float(time.perf_counter() - infer_t0)
            result_queue.put((job_id, rel_pose, infer_wall_sec, ""))
    except Exception as exc:
        result_queue.put(("fatal", None, 0.0, f"{type(exc).__name__}: {exc}"))


def _resize_rgb(image_rgb: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if image_rgb.shape[0] == target_h and image_rgb.shape[1] == target_w:
        return image_rgb
    pil_img = Image.fromarray(image_rgb)
    resized = pil_img.resize((target_w, target_h), resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _prepare_image_tensor(image_rgb: np.ndarray, target_h: int, target_w: int, device: torch.device) -> torch.Tensor:
    resized = _resize_rgb(image_rgb, target_h=target_h, target_w=target_w)
    chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0).to(device=device, non_blocking=True)


def _scale_intrinsics(
    intrinsics_raw: np.ndarray,
    source_w: int,
    source_h: int,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    sx = float(target_w) / float(max(source_w, 1))
    sy = float(target_h) / float(max(source_h, 1))
    fx, fy, ox, oy = [float(v) for v in intrinsics_raw.reshape(4)]
    return np.array([fx * sx, fy * sy, ox * sx, oy * sy], dtype=np.float32)


def _parse_vec3(value: Any, default: tuple[float, float, float]) -> np.ndarray:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return np.array([float(value[0]), float(value[1]), float(value[2])], dtype=np.float64)
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",")]
        if len(parts) == 3:
            try:
                return np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
            except ValueError:
                pass
    return np.array(default, dtype=np.float64)


def _timestamp_ns_to_seconds(raw_timestamp: Any) -> float:
    try:
        ts_ns = int(raw_timestamp)
    except (TypeError, ValueError):
        return float("nan")
    if ts_ns <= 0:
        return float("nan")
    return float(ts_ns) * 1e-9


def _wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    return normalize_quat([q[1], q[2], q[3], q[0]])


def _xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


class DLVOPoseEstimator:
    """
    Lightweight VO frontend for ESKF fusion.

    The estimator reproduces the same translation scaling and bias/deadband logic
    used by the live VO estimator script and returns pairwise relative camera
    motion expressed in the previous accepted camera frame.
    """

    def __init__(self, client: airsim.MultirotorClient, vehicle_name: str, config: dict[str, Any]):
        self.client = client
        self.vehicle_name = str(vehicle_name)
        self.cfg = dict(config or {})
        self.enabled = bool(self.cfg.get("enabled", False))

        self.camera_name = str(self.cfg.get("camera_name", "0"))
        self.image_h = int(self.cfg.get("image_height", 144))
        self.image_w = int(self.cfg.get("image_width", 256))
        self.flow_norm = float(self.cfg.get("flow_norm", 20.0))
        self.translation_scale = float(self.cfg.get("translation_scale", 1.0))
        self.translation_scale_xyz = _parse_vec3(
            self.cfg.get("translation_scale_xyz", [1.0, 1.0, 1.0]),
            default=(1.0, 1.0, 1.0),
        )

        bias_cfg = dict(self.cfg.get("bias_compensation", {}) or {})
        self.bias_enabled = bool(bias_cfg.get("enabled", True))
        self.bias_calibration_pairs = max(1, int(bias_cfg.get("calibration_pairs", 30)))
        self.bias_max_gt_motion_m = max(0.0, float(bias_cfg.get("max_gt_motion_m", 0.15)))

        deadband_cfg = dict(self.cfg.get("deadband", {}) or {})
        self.deadband_t = _parse_vec3(deadband_cfg.get("translation_xyz_m", [0.0, 0.0, 0.0]), (0.0, 0.0, 0.0))
        self.deadband_rot_deg = max(0.0, float(deadband_cfg.get("rotation_deg", 0.0)))
        self.deadband_rot_rad = float(np.deg2rad(self.deadband_rot_deg))

        dt_guard_cfg = dict(self.cfg.get("dt_guard", {}) or {})
        self.dt_guard_enabled = bool(dt_guard_cfg.get("enabled", False))
        self.dt_guard_max_sec = max(0.0, float(dt_guard_cfg.get("max_dt_sec", 0.0)))

        capture_cfg = dict(self.cfg.get("capture", {}) or {})
        self.capture_period_sec = max(0.0, float(capture_cfg.get("period_sec", 0.05)))
        self.pair_dt_target_sec = max(0.0, float(capture_cfg.get("pair_dt_target_sec", 0.15)))
        self.pair_dt_tolerance_sec = max(0.0, float(capture_cfg.get("pair_dt_tolerance_sec", 0.05)))
        self.capture_buffer_size = max(4, int(capture_cfg.get("buffer_size", 32)))

        self.measurement_covariance = self._build_measurement_covariance(self.cfg)
        self.use_inference_process = bool(self.cfg.get("inference_process", False))
        self.cpu_threads = int(self.cfg.get("cpu_threads", 0) or 0)
        self.cpu_interop_threads = int(self.cfg.get("cpu_interop_threads", 1) or 1)

        self.skipped_non_increasing_ts = 0
        self.skipped_large_dt = 0

        self._output_anchor_frame: _AcceptedFrame | None = None
        self._vo_pos_ned: np.ndarray | None = None
        self._vo_quat_xyzw: np.ndarray | None = None
        self._first_timestamp_sec = float("nan")

        self._bias_t_rate = np.zeros(3, dtype=np.float64)
        self._bias_r_rate = np.zeros(3, dtype=np.float64)
        self._bias_sum_t_rate = np.zeros(3, dtype=np.float64)
        self._bias_sum_r_rate = np.zeros(3, dtype=np.float64)
        self._bias_pairs = 0
        self._bias_skipped_motion = 0
        self._bias_ready = not self.bias_enabled

        self._model: TartanVOModel | None = None
        self._device: torch.device | None = None
        self._intrinsics_np: np.ndarray | None = None
        self._intrinsics_t: torch.Tensor | None = None
        self._init_lock = threading.Lock()
        self._runtime_ready = False
        self._frame_lock = threading.Lock()
        self._frame_buffer: deque[_AcceptedFrame] = deque(maxlen=self.capture_buffer_size)
        self._capture_stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._infer_proc: Any = None
        self._infer_job_queue: Any = None
        self._infer_result_queue: Any = None
        self._infer_job_id = 0
        self._last_infer_wall_sec = 0.0

        if self.enabled:
            self._init_intrinsics()
            self._start_capture_thread()

    def _ensure_runtime_ready(self) -> None:
        if self._runtime_ready:
            return
        with self._init_lock:
            if self._runtime_ready:
                return
            if self._intrinsics_np is None:
                self._init_intrinsics()
            if self.use_inference_process:
                self._start_inference_process()
            else:
                self._init_model()
                self._intrinsics_t = torch.from_numpy(self._intrinsics_np).unsqueeze(0).to(
                    device=self._device,
                    non_blocking=True,
                )
            self._runtime_ready = True

    def _build_measurement_covariance(self, cfg: dict[str, Any]) -> np.ndarray:
        sigma_cfg = cfg.get("sigma_pos_xyz_m", None)
        if sigma_cfg is None:
            sigma_scalar = float(cfg.get("sigma_pos_m", 0.30))
            sigma_xyz = np.array([sigma_scalar, sigma_scalar, sigma_scalar], dtype=float)
        else:
            sigma_xyz = _parse_vec3(sigma_cfg, (0.30, 0.30, 0.30)).astype(float)
        sigma_xyz = np.maximum(sigma_xyz, 1e-6)
        return np.diag(np.square(sigma_xyz))

    def _init_model(self) -> None:
        device_cfg = str(self.cfg.get("device", "auto"))
        self._device = _resolve_device(device_cfg)
        if self._device.type == "cpu":
            if self.cpu_threads > 0:
                torch.set_num_threads(self.cpu_threads)
            if self.cpu_interop_threads > 0:
                try:
                    torch.set_num_interop_threads(self.cpu_interop_threads)
                except RuntimeError:
                    pass
        self._model, self.flow_norm = _build_runtime_model(cfg=self.cfg, device=self._device)

    def _start_inference_process(self) -> None:
        if self._intrinsics_np is None:
            raise RuntimeError("VO intrinsics must be initialized before starting inference process.")
        if self._infer_proc is not None:
            return
        ctx = mp.get_context("spawn")
        self._infer_job_queue = ctx.Queue(maxsize=2)
        self._infer_result_queue = ctx.Queue(maxsize=2)
        proc_cfg = dict(self.cfg)
        proc_cfg["cpu_threads"] = self.cpu_threads
        proc_cfg["cpu_interop_threads"] = self.cpu_interop_threads
        self._infer_proc = ctx.Process(
            target=_vo_inference_worker_main,
            args=(proc_cfg, self._intrinsics_np.copy(), self._infer_job_queue, self._infer_result_queue),
            daemon=True,
        )
        self._infer_proc.start()
        ready_tag, flow_norm, _, error_msg = self._infer_result_queue.get(timeout=60.0)
        if ready_tag != "ready":
            raise RuntimeError(error_msg or "VO inference process failed to start.")
        self.flow_norm = float(flow_norm)

    def _init_intrinsics(self) -> None:
        try:
            info = self.client.simGetCameraInfo(self.camera_name, vehicle_name=self.vehicle_name)
            fov_deg = float(info.fov)
        except Exception as e:
            raise RuntimeError(f"Failed to query camera info for '{self.camera_name}': {e}") from e

        responses = self.client.simGetImages(
            [airsim.ImageRequest(self.camera_name, airsim.ImageType.Scene, False, False)],
            vehicle_name=self.vehicle_name,
        )
        if not responses:
            raise RuntimeError("Could not determine camera frame size for VO fusion.")

        source_w = int(responses[0].width)
        source_h = int(responses[0].height)
        fx = (0.5 * source_w) / math.tan(math.radians(fov_deg) / 2.0)
        fy = fx
        ox = (source_w - 1.0) * 0.5
        oy = (source_h - 1.0) * 0.5
        intrinsics_raw = np.array([fx, fy, ox, oy], dtype=np.float32)
        intrinsics_model = _scale_intrinsics(
            intrinsics_raw=intrinsics_raw,
            source_w=source_w,
            source_h=source_h,
            target_w=self.image_w,
            target_h=self.image_h,
        )
        self._intrinsics_np = intrinsics_model

    def _capture_gt_pose(self) -> tuple[np.ndarray, np.ndarray]:
        gt = self.client.simGetGroundTruthKinematics(vehicle_name=self.vehicle_name)
        pos = np.array([gt.position.x_val, gt.position.y_val, gt.position.z_val], dtype=np.float64)
        quat = np.array(
            [gt.orientation.w_val, gt.orientation.x_val, gt.orientation.y_val, gt.orientation.z_val],
            dtype=np.float64,
        )
        return pos, quat

    def _capture_frame(self) -> _AcceptedFrame | None:
        responses = self.client.simGetImages(
            [airsim.ImageRequest(self.camera_name, airsim.ImageType.Scene, False, False)],
            vehicle_name=self.vehicle_name,
        )
        if not responses:
            return None

        resp = responses[0]
        ts_sec = _timestamp_ns_to_seconds(getattr(resp, "time_stamp", 0))
        if not np.isfinite(ts_sec):
            return None

        data = np.frombuffer(resp.image_data_uint8, dtype=np.uint8)
        expected = int(resp.height) * int(resp.width) * 3
        if data.size != expected:
            return None

        img_bgr = data.reshape(resp.height, resp.width, 3)
        image_rgb = img_bgr[:, :, ::-1].copy()
        gt_pos, gt_quat = self._capture_gt_pose()
        return _AcceptedFrame(
            image_rgb=image_rgb,
            timestamp_sec=float(ts_sec),
            gt_pos_xyz=gt_pos,
            gt_quat_wxyz=gt_quat,
        )

    def _start_capture_thread(self) -> None:
        if self._capture_thread is not None:
            return
        self._capture_stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="fusion_vo_capture",
            daemon=True,
        )
        self._capture_thread.start()

    def _capture_loop(self) -> None:
        next_due = time.monotonic()
        while not self._capture_stop_event.is_set():
            period = max(0.0, float(self.capture_period_sec))
            if period > 0.0:
                now = time.monotonic()
                if now < next_due:
                    time.sleep(min(next_due - now, 0.01))
                    continue
                next_due = now + period

            frame = self._capture_frame()
            if frame is None:
                time.sleep(0.005)
                continue

            with self._frame_lock:
                last_ts = (
                    self._frame_buffer[-1].timestamp_sec
                    if len(self._frame_buffer) > 0
                    else float("-inf")
                )
                if frame.timestamp_sec > last_ts:
                    self._frame_buffer.append(frame)
                else:
                    self.skipped_non_increasing_ts += 1

    def _select_model_window(
        self,
        current_frame: _AcceptedFrame,
    ) -> tuple[_AcceptedFrame, float] | None:
        candidates = [
            frame
            for frame in self._frame_buffer
            if np.isfinite(frame.timestamp_sec) and frame.timestamp_sec < current_frame.timestamp_sec
        ]
        if not candidates:
            return None

        if self.pair_dt_target_sec > 0.0:
            target_dt = float(self.pair_dt_target_sec)
            tol_dt = float(self.pair_dt_tolerance_sec)
            preferred = [
                frame
                for frame in candidates
                if abs(float(current_frame.timestamp_sec - frame.timestamp_sec) - target_dt) <= tol_dt
            ]
            if preferred:
                frame0 = min(
                    preferred,
                    key=lambda item: abs(float(current_frame.timestamp_sec - item.timestamp_sec) - target_dt),
                )
            else:
                if float(current_frame.timestamp_sec - candidates[0].timestamp_sec) < max(target_dt - tol_dt, 1e-3):
                    return None
                frame0 = min(
                    candidates,
                    key=lambda item: abs(float(current_frame.timestamp_sec - item.timestamp_sec) - target_dt),
                )
        else:
            frame0 = candidates[-1]

        model_dt_sec = float(current_frame.timestamp_sec - frame0.timestamp_sec)
        if model_dt_sec <= 0.0:
            return None
        return frame0, model_dt_sec

    def _next_frame_pair(self) -> tuple[_AcceptedFrame, _AcceptedFrame, _AcceptedFrame, float, float] | None:
        with self._frame_lock:
            if len(self._frame_buffer) == 0:
                return None

            current_frame = self._frame_buffer[-1]
            if self._output_anchor_frame is None:
                self._output_anchor_frame = current_frame
                self._first_timestamp_sec = current_frame.timestamp_sec
                return None

            if current_frame.timestamp_sec <= self._output_anchor_frame.timestamp_sec:
                return None

            advance_sec = float(current_frame.timestamp_sec - self._output_anchor_frame.timestamp_sec)
            model_window = self._select_model_window(current_frame)
            if model_window is None:
                return None
            model_frame0, model_dt_sec = model_window

            min_keep_ts = current_frame.timestamp_sec - max(
                2.0 * float(self.pair_dt_target_sec + self.pair_dt_tolerance_sec),
                1.0,
            )
            while len(self._frame_buffer) > 0 and self._frame_buffer[0].timestamp_sec < min_keep_ts:
                self._frame_buffer.popleft()

            return self._output_anchor_frame, model_frame0, current_frame, advance_sec, model_dt_sec

    def _seed_pose_if_needed(self, reference_pos_ned: np.ndarray, reference_quat_wxyz: np.ndarray) -> None:
        if self._vo_pos_ned is not None and self._vo_quat_xyzw is not None:
            return
        self._vo_pos_ned = np.asarray(reference_pos_ned, dtype=np.float64).reshape(3).copy()
        self._vo_quat_xyzw = _wxyz_to_xyzw(np.asarray(reference_quat_wxyz, dtype=np.float64).reshape(4))

    def reset(
        self,
        reference_pos_ned: np.ndarray,
        reference_quat_wxyz: np.ndarray,
        clear_bias: bool = False,
    ) -> None:
        self._vo_pos_ned = np.asarray(reference_pos_ned, dtype=np.float64).reshape(3).copy()
        self._vo_quat_xyzw = _wxyz_to_xyzw(np.asarray(reference_quat_wxyz, dtype=np.float64).reshape(4))
        self._output_anchor_frame = None
        self._first_timestamp_sec = float("nan")
        with self._frame_lock:
            self._frame_buffer.clear()
        if clear_bias:
            self._bias_t_rate.fill(0.0)
            self._bias_r_rate.fill(0.0)
            self._bias_sum_t_rate.fill(0.0)
            self._bias_sum_r_rate.fill(0.0)
            self._bias_pairs = 0
            self._bias_skipped_motion = 0
            self._bias_ready = not self.bias_enabled

    def get_pose(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        pos = None if self._vo_pos_ned is None else self._vo_pos_ned.copy()
        quat = None if self._vo_quat_xyzw is None else _xyzw_to_wxyz(self._vo_quat_xyzw)
        return pos, quat

    def _run_model_inference(self, image0_rgb: np.ndarray, image1_rgb: np.ndarray) -> np.ndarray:
        if self.use_inference_process:
            if self._infer_proc is None or self._infer_job_queue is None or self._infer_result_queue is None:
                raise RuntimeError("VO inference process is not running.")
            self._infer_job_id += 1
            job_id = self._infer_job_id
            self._infer_job_queue.put((job_id, image0_rgb, image1_rgb))
            result_job_id, rel_pose, infer_wall_sec, error_msg = self._infer_result_queue.get(timeout=30.0)
            if result_job_id == "fatal":
                raise RuntimeError(error_msg or "VO inference process failed.")
            if result_job_id != job_id:
                raise RuntimeError("VO inference process returned an unexpected job id.")
            self._last_infer_wall_sec = float(infer_wall_sec)
            return np.asarray(rel_pose, dtype=np.float64).reshape(6)

        if self._model is None or self._device is None or self._intrinsics_t is None:
            raise RuntimeError("VO runtime is not initialized.")
        infer_t0 = time.perf_counter()
        with torch.inference_mode():
            image0_t = _prepare_image_tensor(
                image0_rgb,
                target_h=self.image_h,
                target_w=self.image_w,
                device=self._device,
            )
            image1_t = _prepare_image_tensor(
                image1_rgb,
                target_h=self.image_h,
                target_w=self.image_w,
                device=self._device,
            )
            _, rel_pose_pred = self._model(image0_t, image1_t, self._intrinsics_t)
        self._last_infer_wall_sec = float(time.perf_counter() - infer_t0)
        return rel_pose_pred[0].detach().cpu().numpy().astype(np.float64)

    def step(self, reference_pos_ned: np.ndarray, reference_quat_wxyz: np.ndarray) -> VOMeasurement | None:
        if not self.enabled:
            return None
        self._ensure_runtime_ready()
        if not self.use_inference_process and (
            self._model is None or self._device is None or self._intrinsics_t is None
        ):
            return None

        self._seed_pose_if_needed(reference_pos_ned=reference_pos_ned, reference_quat_wxyz=reference_quat_wxyz)
        pair = self._next_frame_pair()
        if pair is None:
            return None
        anchor_frame, model_frame0, frame, dt_sec, model_dt_sec = pair

        if self.dt_guard_enabled and self.dt_guard_max_sec > 0.0 and dt_sec > self.dt_guard_max_sec:
            self.skipped_large_dt += 1
            self._output_anchor_frame = frame
            return None

        rel_pose = self._run_model_inference(model_frame0.image_rgb, frame.image_rgb)
        scale_factor = float(dt_sec / max(model_dt_sec, 1e-6))
        rel_t_window = (rel_pose[:3] * self.translation_scale) * self.translation_scale_xyz
        rel_r_window = rel_pose[3:]
        rel_t_rate = rel_t_window / max(model_dt_sec, 1e-6)
        rel_r_rate = rel_r_window / max(model_dt_sec, 1e-6)

        if self.bias_enabled and not self._bias_ready:
            gt_step_m = float(np.linalg.norm(frame.gt_pos_xyz - anchor_frame.gt_pos_xyz))
            if gt_step_m <= self.bias_max_gt_motion_m:
                self._bias_sum_t_rate += rel_t_rate
                self._bias_sum_r_rate += rel_r_rate
                self._bias_pairs += 1
                if self._bias_pairs >= self.bias_calibration_pairs:
                    self._bias_t_rate = self._bias_sum_t_rate / float(max(1, self._bias_pairs))
                    self._bias_r_rate = self._bias_sum_r_rate / float(max(1, self._bias_pairs))
                    self._bias_ready = True
            else:
                self._bias_skipped_motion += 1
            self._output_anchor_frame = frame
            return None

        rel_t = (rel_t_rate - self._bias_t_rate) * dt_sec
        rel_r = (rel_r_rate - self._bias_r_rate) * dt_sec
        rel_t[np.abs(rel_t) < self.deadband_t] = 0.0
        if np.linalg.norm(rel_r) < self.deadband_rot_rad:
            rel_r = np.zeros(3, dtype=np.float64)

        anchor_quat_wxyz = _xyzw_to_wxyz(self._vo_quat_xyzw)
        self._vo_pos_ned, self._vo_quat_xyzw = compose_pose(
            self._vo_pos_ned,
            self._vo_quat_xyzw,
            rel_t,
            rel_r,
        )
        self._output_anchor_frame = frame

        return VOMeasurement(
            timestamp_sec=float(frame.timestamp_sec),
            anchor_timestamp_sec=float(anchor_frame.timestamp_sec),
            position_ned_m=self._vo_pos_ned.copy(),
            anchor_quat_wxyz=anchor_quat_wxyz,
            rel_t_xyz=rel_t.copy(),
            rel_r_xyz=rel_r.copy(),
            dt_sec=dt_sec,
            model_dt_sec=model_dt_sec,
            scale_factor=scale_factor,
            rel_t_norm_m=float(np.linalg.norm(rel_t)),
            rel_rot_deg=float(np.degrees(np.linalg.norm(rel_r))),
            anchor_gt_pos_xyz=anchor_frame.gt_pos_xyz.copy(),
            anchor_gt_quat_wxyz=anchor_frame.gt_quat_wxyz.copy(),
            end_gt_pos_xyz=frame.gt_pos_xyz.copy(),
            end_gt_quat_wxyz=frame.gt_quat_wxyz.copy(),
        )

    def close(self) -> None:
        self._capture_stop_event.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=1.0)
            self._capture_thread = None
        if self._infer_job_queue is not None:
            try:
                self._infer_job_queue.put_nowait(None)
            except Exception:
                pass
        if self._infer_proc is not None:
            self._infer_proc.join(timeout=2.0)
            if self._infer_proc.is_alive():
                self._infer_proc.terminate()
                self._infer_proc.join(timeout=1.0)
            self._infer_proc = None
        self._infer_job_queue = None
        self._infer_result_queue = None
