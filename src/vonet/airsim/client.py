"""AirSim client wrapper."""

from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import numpy as np

try:
    import airsim
except ImportError:
    airsim = None


class AirSimClientError(Exception):
    """AirSim client error."""


class AirSimClient:
    """Wrapper for AirSim client with error handling."""

    def __init__(self, ip: str = "127.0.0.1", port: int = 41451, timeout: float = 15.0):
        if airsim is None:
            raise AirSimClientError("AirSim not installed. pip install airsim")

        self.ip = ip
        self.port = port
        self.timeout = float(timeout)

        try:
            self.client = airsim.MultirotorClient(ip=ip, port=port)
            self.client.confirmConnection()
        except Exception as e:
            raise AirSimClientError(f"Failed to connect to AirSim at {ip}:{port}: {e}") from e

    def reset(self) -> None:
        self.client.reset()

    def enable_api_control(self, vehicle_name: str = "") -> None:
        self.client.enableApiControl(True, vehicle_name)

    def disable_api_control(self, vehicle_name: str = "") -> None:
        self.client.enableApiControl(False, vehicle_name)

    def arm(self, vehicle_name: str = "") -> None:
        self.client.armDisarm(True, vehicle_name)

    def disarm(self, vehicle_name: str = "") -> None:
        self.client.armDisarm(False, vehicle_name)

    def takeoff(self, vehicle_name: str = "") -> None:
        self.client.takeoffAsync(vehicle_name=vehicle_name).join()

    def land(self, vehicle_name: str = "") -> None:
        self.client.landAsync(vehicle_name=vehicle_name).join()

    def hover(self, vehicle_name: str = "") -> None:
        self.client.hoverAsync(vehicle_name=vehicle_name).join()

    def move_by_velocity(
        self,
        vx: float,
        vy: float,
        vz: float,
        duration: float,
        vehicle_name: str = "",
        yaw_rate_deg: float = 0.0,
    ):
        return self.client.moveByVelocityAsync(
            vx,
            vy,
            vz,
            duration,
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            airsim.YawMode(True, yaw_rate_deg),
            vehicle_name=vehicle_name,
        )

    def move_by_velocity_body(
        self,
        vx: float,
        vy: float,
        vz: float,
        duration: float,
        vehicle_name: str = "",
        yaw_rate_deg: float = 0.0,
    ):
        return self.client.moveByVelocityBodyFrameAsync(
            vx,
            vy,
            vz,
            duration,
            yaw_mode=airsim.YawMode(True, yaw_rate_deg),
            vehicle_name=vehicle_name,
        )

    def move_by_velocity_z(
        self,
        vx: float,
        vy: float,
        z: float,
        duration: float,
        vehicle_name: str = "",
        yaw_rate_deg: float = 0.0,
    ):
        return self.client.moveByVelocityZAsync(
            vx,
            vy,
            z,
            duration,
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            airsim.YawMode(True, yaw_rate_deg),
            vehicle_name=vehicle_name,
        )

    def move_by_velocity_z_body(
        self,
        vx: float,
        vy: float,
        z: float,
        duration: float,
        vehicle_name: str = "",
        yaw_rate_deg: float = 0.0,
    ):
        return self.client.moveByVelocityZBodyFrameAsync(
            vx,
            vy,
            z,
            duration,
            yaw_mode=airsim.YawMode(True, yaw_rate_deg),
            vehicle_name=vehicle_name,
        )

    def move_to_z(self, z: float, velocity: float = 1.0, vehicle_name: str = "") -> None:
        self.client.moveToZAsync(z, velocity, vehicle_name=vehicle_name).join()

    def move_by_roll_pitch_yawrate_z(
        self,
        roll_deg: float,
        pitch_deg: float,
        yaw_rate_deg: float,
        z: float,
        duration: float,
        vehicle_name: str = "",
    ):
        # AirSim attitude APIs use radians for roll/pitch/yaw_rate.
        return self.client.moveByRollPitchYawrateZAsync(
            math.radians(float(roll_deg)),
            math.radians(float(pitch_deg)),
            math.radians(float(yaw_rate_deg)),
            float(z),
            float(duration),
            vehicle_name=vehicle_name,
        )

    def get_position(self, vehicle_name: str = "") -> np.ndarray:
        state = self.client.getMultirotorState(vehicle_name=vehicle_name)
        pos = state.kinematics_estimated.position
        return np.array([pos.x_val, pos.y_val, pos.z_val], dtype=np.float64)

    def get_velocity(self, vehicle_name: str = "") -> np.ndarray:
        state = self.client.getMultirotorState(vehicle_name=vehicle_name)
        vel = state.kinematics_estimated.linear_velocity
        return np.array([vel.x_val, vel.y_val, vel.z_val], dtype=np.float64)

    def get_orientation_quat(self, vehicle_name: str = "") -> np.ndarray:
        state = self.client.getMultirotorState(vehicle_name=vehicle_name)
        ori = state.kinematics_estimated.orientation
        return np.array([ori.x_val, ori.y_val, ori.z_val, ori.w_val], dtype=np.float64)

    @staticmethod
    def _timestamp_ns_to_seconds(raw_timestamp) -> float:
        """Convert AirSim nanosecond timestamps to seconds."""
        try:
            ts_ns = int(raw_timestamp)
        except (TypeError, ValueError):
            return float("nan")
        if ts_ns <= 0:
            return float("nan")
        return float(ts_ns) * 1e-9

    @classmethod
    def _response_timestamp_seconds(cls, responses) -> float:
        """Extract the first valid AirSim timestamp from a response list.

        Returns NaN when AirSim does not provide a valid camera timestamp.
        Callers that require strictly simulation-time sequencing should reject NaN.
        """
        for response in responses:
            ts_sec = cls._timestamp_ns_to_seconds(getattr(response, "time_stamp", 0))
            if np.isfinite(ts_sec):
                return float(ts_sec)
        return float("nan")

    def get_kinematics_with_timestamp(
        self,
        vehicle_name: str = "",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Fetch position, velocity, orientation, and AirSim state timestamp."""
        state = self.client.getMultirotorState(vehicle_name=vehicle_name)
        pos = state.kinematics_estimated.position
        vel = state.kinematics_estimated.linear_velocity
        ori = state.kinematics_estimated.orientation
        ts_sec = self._timestamp_ns_to_seconds(getattr(state, "timestamp", 0))
        if not np.isfinite(ts_sec):
            ts_sec = float(time.time())
        return (
            np.array([pos.x_val, pos.y_val, pos.z_val], dtype=np.float64),
            np.array([vel.x_val, vel.y_val, vel.z_val], dtype=np.float64),
            np.array([ori.x_val, ori.y_val, ori.z_val, ori.w_val], dtype=np.float64),
            float(ts_sec),
        )

    @staticmethod
    def _decode_rgb_response(response) -> np.ndarray:
        data = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        if data.size != int(response.height) * int(response.width) * 3:
            raise AirSimClientError(
                f"Unexpected RGB payload size {data.size} for {response.width}x{response.height}"
            )
        img_bgr = data.reshape(response.height, response.width, 3)
        return img_bgr[:, :, ::-1].copy()

    @staticmethod
    def _decode_optical_flow_response(response) -> np.ndarray:
        flow_data = np.asarray(response.image_data_float, dtype=np.float32)
        h = int(response.height)
        w = int(response.width)
        expected = h * w * 2
        if flow_data.size == expected:
            return flow_data.reshape(h, w, 2).copy()

        raise AirSimClientError(
            f"Unexpected optical-flow payload size {flow_data.size} for {w}x{h} frame; "
            "expected 2-channel optical flow (H*W*2 floats)."
        )

    @staticmethod
    def _decode_depth_response(response) -> np.ndarray:
        depth_data = np.asarray(response.image_data_float, dtype=np.float32)
        h = int(response.height)
        w = int(response.width)
        expected = h * w
        if depth_data.size != expected:
            raise AirSimClientError(
                f"Unexpected depth payload size {depth_data.size} for {w}x{h} frame; "
                "expected single-channel depth (H*W floats)."
            )
        return depth_data.reshape(h, w).copy()

    def get_rgb_and_flow(
        self,
        vehicle_name: str = "",
        camera_name: str = "0",
        return_timing: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, float] | Tuple[np.ndarray, np.ndarray, float, Dict[str, float]]:
        """Fetch synchronized RGB + optical flow from a camera."""
        requests = [
            airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, False),
            airsim.ImageRequest(camera_name, airsim.ImageType.OpticalFlow, True, False),
        ]
        t_fetch_start = time.perf_counter()
        responses = self.client.simGetImages(requests, vehicle_name=vehicle_name)
        t_fetch_done = time.perf_counter()
        if len(responses) < 2:
            raise AirSimClientError("Failed to fetch synchronized RGB + optical flow images")

        t_decode_start = time.perf_counter()
        rgb = self._decode_rgb_response(responses[0])
        flow = self._decode_optical_flow_response(responses[1])
        t_decode_done = time.perf_counter()
        timestamp = self._response_timestamp_seconds(responses)

        if not return_timing:
            return rgb, flow, timestamp

        timings = {
            "airsim_fetch_ms": (t_fetch_done - t_fetch_start) * 1000.0,
            "decode_ms": (t_decode_done - t_decode_start) * 1000.0,
            "total_ms": (t_decode_done - t_fetch_start) * 1000.0,
        }
        return rgb, flow, timestamp, timings

    def get_rgb_and_depth(
        self,
        vehicle_name: str = "",
        camera_name: str = "0",
        return_timing: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, float] | Tuple[np.ndarray, np.ndarray, float, Dict[str, float]]:
        """Fetch synchronized RGB + depth from a camera."""
        requests = [
            airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, False),
            airsim.ImageRequest(camera_name, airsim.ImageType.DepthPerspective, True, False),
        ]
        t_fetch_start = time.perf_counter()
        responses = self.client.simGetImages(requests, vehicle_name=vehicle_name)
        t_fetch_done = time.perf_counter()
        if len(responses) < 2:
            raise AirSimClientError("Failed to fetch synchronized RGB + depth images")

        t_decode_start = time.perf_counter()
        rgb = self._decode_rgb_response(responses[0])
        depth = self._decode_depth_response(responses[1])
        t_decode_done = time.perf_counter()
        timestamp = self._response_timestamp_seconds(responses)

        if not return_timing:
            return rgb, depth, timestamp

        timings = {
            "airsim_fetch_ms": (t_fetch_done - t_fetch_start) * 1000.0,
            "decode_ms": (t_decode_done - t_decode_start) * 1000.0,
            "total_ms": (t_decode_done - t_fetch_start) * 1000.0,
        }
        return rgb, depth, timestamp, timings

    def get_image(
        self,
        image_type: str = "rgb",
        vehicle_name: str = "",
        camera_name: str = "0",
        return_timing: bool = False,
    ) -> Tuple[np.ndarray, float] | Tuple[np.ndarray, float, Dict[str, float]]:
        """Fetch a single image modality."""
        if image_type == "rgb":
            request = airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, False)
            decoder = self._decode_rgb_response
        elif image_type == "flow":
            request = airsim.ImageRequest(camera_name, airsim.ImageType.OpticalFlow, True, False)
            decoder = self._decode_optical_flow_response
        elif image_type == "depth":
            request = airsim.ImageRequest(camera_name, airsim.ImageType.DepthPerspective, True, False)
            decoder = self._decode_depth_response
        else:
            raise ValueError(f"Unknown image type: {image_type}")

        t_fetch_start = time.perf_counter()
        responses = self.client.simGetImages([request], vehicle_name=vehicle_name)
        t_fetch_done = time.perf_counter()
        if not responses:
            raise AirSimClientError("No image received")

        t_decode_start = time.perf_counter()
        image = decoder(responses[0])
        t_decode_done = time.perf_counter()
        timestamp = self._response_timestamp_seconds(responses)

        if not return_timing:
            return image, timestamp

        timings = {
            "airsim_fetch_ms": (t_fetch_done - t_fetch_start) * 1000.0,
            "decode_ms": (t_decode_done - t_decode_start) * 1000.0,
            "total_ms": (t_decode_done - t_fetch_start) * 1000.0,
        }
        return image, timestamp, timings

    def get_camera_intrinsics(self, vehicle_name: str = "", camera_name: str = "0") -> dict[str, float]:
        """Fetch camera intrinsics and frame size."""
        try:
            info = self.client.simGetCameraInfo(camera_name, vehicle_name=vehicle_name)
            fov_deg = float(info.fov)
        except Exception as e:
            raise AirSimClientError(f"Failed to query AirSim camera info: {e}") from e

        # Use an RGB request to get current frame size.
        responses = self.client.simGetImages(
            [airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, False)],
            vehicle_name=vehicle_name,
        )
        if not responses:
            raise AirSimClientError("Could not determine camera frame size")
        width = int(responses[0].width)
        height = int(responses[0].height)

        fx = (0.5 * width) / math.tan(math.radians(fov_deg) / 2.0)
        fy = fx
        ox = (width - 1.0) * 0.5
        oy = (height - 1.0) * 0.5
        return {
            "width": float(width),
            "height": float(height),
            "fov_deg": float(fov_deg),
            "fx": float(fx),
            "fy": float(fy),
            "ox": float(ox),
            "oy": float(oy),
        }

    def get_camera_pose(self, vehicle_name: str = "", camera_name: str = "0") -> tuple[np.ndarray, np.ndarray]:
        """
        Fetch camera center pose in world coordinates.

        Returns:
            (position_xyz, quaternion_xyzw)
        """
        try:
            info = self.client.simGetCameraInfo(camera_name, vehicle_name=vehicle_name)
            pose = info.pose
        except Exception as e:
            raise AirSimClientError(f"Failed to query camera pose: {e}") from e

        pos = pose.position
        ori = pose.orientation
        position = np.array([pos.x_val, pos.y_val, pos.z_val], dtype=np.float64)
        quat_xyzw = np.array([ori.x_val, ori.y_val, ori.z_val, ori.w_val], dtype=np.float64)
        return position, quat_xyzw

    def get_collision_info(self, vehicle_name: str = "") -> bool:
        collision = self.client.simGetCollisionInfo(vehicle_name=vehicle_name)
        return bool(collision.has_collided)
