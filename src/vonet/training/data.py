"""Dataset and preprocessing utilities for pair-based VO training."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


def _load_rgb(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _resize_rgb(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if image.shape[0] == target_h and image.shape[1] == target_w:
        return image
    pil_img = Image.fromarray(image)
    resized = pil_img.resize((target_w, target_h), resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _resize_flow(flow_hw2: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = flow_hw2.shape[:2]
    if h == target_h and w == target_w:
        return flow_hw2.astype(np.float32)
    sx = float(target_w) / float(max(w, 1))
    sy = float(target_h) / float(max(h, 1))
    out = cv2.resize(flow_hw2, (target_w, target_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    out[:, :, 0] *= sx
    out[:, :, 1] *= sy
    return out


def _random_crop_resize(
    image0: np.ndarray,
    image1: np.ndarray,
    flow: np.ndarray,
    intrinsics: np.ndarray,
    max_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if max_scale <= 1.0:
        return image0, image1, flow, intrinsics

    h, w = image0.shape[:2]
    scale = random.uniform(1.0, float(max_scale))
    crop_w = max(8, int(round(w / scale)))
    crop_h = max(8, int(round(h / scale)))
    crop_w = min(crop_w, w)
    crop_h = min(crop_h, h)

    x0 = random.randint(0, max(w - crop_w, 0))
    y0 = random.randint(0, max(h - crop_h, 0))

    img0_crop = image0[y0 : y0 + crop_h, x0 : x0 + crop_w]
    img1_crop = image1[y0 : y0 + crop_h, x0 : x0 + crop_w]
    flow_crop = flow[y0 : y0 + crop_h, x0 : x0 + crop_w]

    img0_out = _resize_rgb(img0_crop, h, w)
    img1_out = _resize_rgb(img1_crop, h, w)
    flow_out = _resize_flow(flow_crop, h, w)

    fx, fy, ox, oy = [float(x) for x in intrinsics.reshape(4)]
    ox = ox - float(x0)
    oy = oy - float(y0)
    sx = float(w) / float(max(crop_w, 1))
    sy = float(h) / float(max(crop_h, 1))
    intr_out = np.array([fx * sx, fy * sy, ox * sx, oy * sy], dtype=np.float32)
    return img0_out, img1_out, flow_out, intr_out


def _flow_to_hw2(flow_arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(flow_arr, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Flow array must be 3D, got shape {arr.shape}")
    if arr.shape[2] == 2:
        return arr
    if arr.shape[0] == 2:
        return np.transpose(arr, (1, 2, 0))
    raise ValueError(f"Unexpected flow shape {arr.shape}; expected HxWx2 or 2xHxW")


@dataclass
class PairRecord:
    sample_id: int
    episode: str
    frame0: int
    frame1: int
    image0: str
    image1: str
    flow_gt: str
    fx: float
    fy: float
    ox: float
    oy: float
    tx: float
    ty: float
    tz: float
    rx: float
    ry: float
    rz: float


class VOPairDataset(Dataset):
    """Pair dataset with RGB, flow, intrinsics, and relative pose labels."""

    def __init__(
        self,
        manifest_csv: str | Path,
        image_height: int,
        image_width: int,
        apply_rcr_augmentation: bool = False,
        rcr_max_scale: float = 2.5,
    ):
        self.manifest_csv = Path(manifest_csv)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.apply_rcr_augmentation = bool(apply_rcr_augmentation)
        self.rcr_max_scale = float(rcr_max_scale)

        if not self.manifest_csv.exists():
            raise FileNotFoundError(f"Pair manifest not found: {self.manifest_csv}")

        df = pd.read_csv(self.manifest_csv)
        if "sample_id" in df.columns:
            df = df.sort_values("sample_id").reset_index(drop=True)
        required_cols = [
            "image0",
            "image1",
            "flow_gt",
            "fx",
            "fy",
            "ox",
            "oy",
            "tx",
            "ty",
            "tz",
            "rx",
            "ry",
            "rz",
        ]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Manifest missing required columns: {missing}")

        keep_cols = [c for c in ("sample_id", "episode", "frame0", "frame1") if c in df.columns]
        keep_cols.extend(required_cols)
        # Keep only columns used by training/inference tensors (drop unused metadata such as dt_sec).
        self.records = df.loc[:, keep_cols].copy()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        row = self.records.iloc[idx]

        image0 = _load_rgb(str(row["image0"]))
        image1 = _load_rgb(str(row["image1"]))

        flow_path = str(row["flow_gt"]).strip()
        if not flow_path:
            raise ValueError(f"Missing flow_gt in manifest row {idx}")
        flow = _flow_to_hw2(np.load(flow_path))

        intrinsics = np.array(
            [float(row["fx"]), float(row["fy"]), float(row["ox"]), float(row["oy"])],
            dtype=np.float32,
        )

        if self.apply_rcr_augmentation:
            image0, image1, flow, intrinsics = _random_crop_resize(
                image0=image0,
                image1=image1,
                flow=flow,
                intrinsics=intrinsics,
                max_scale=self.rcr_max_scale,
            )

        src_h, src_w = image0.shape[0], image0.shape[1]
        image0 = _resize_rgb(image0, self.image_height, self.image_width)
        image1 = _resize_rgb(image1, self.image_height, self.image_width)
        flow = _resize_flow(flow, self.image_height, self.image_width)

        if src_h != self.image_height or src_w != self.image_width:
            sx = float(self.image_width) / float(max(src_w, 1))
            sy = float(self.image_height) / float(max(src_h, 1))
            intrinsics = np.array(
                [
                    float(intrinsics[0] * sx),
                    float(intrinsics[1] * sy),
                    float(intrinsics[2] * sx),
                    float(intrinsics[3] * sy),
                ],
                dtype=np.float32,
            )

        pose = np.array(
            [
                float(row["tx"]),
                float(row["ty"]),
                float(row["tz"]),
                float(row["rx"]),
                float(row["ry"]),
                float(row["rz"]),
            ],
            dtype=np.float32,
        )

        image0_t = torch.from_numpy(np.transpose(image0.astype(np.float32) / 255.0, (2, 0, 1))).contiguous()
        image1_t = torch.from_numpy(np.transpose(image1.astype(np.float32) / 255.0, (2, 0, 1))).contiguous()
        flow_t = torch.from_numpy(np.transpose(flow.astype(np.float32), (2, 0, 1))).contiguous()
        intr_t = torch.from_numpy(intrinsics).contiguous()
        pose_t = torch.from_numpy(pose).contiguous()

        return {
            "sample_id": int(row["sample_id"]) if "sample_id" in row else int(idx),
            "episode": str(row["episode"]) if "episode" in row else "",
            "frame0": int(row["frame0"]) if "frame0" in row else 0,
            "frame1": int(row["frame1"]) if "frame1" in row else 0,
            "image0": image0_t,
            "image1": image1_t,
            "flow_gt": flow_t,
            "intrinsics": intr_t,
            "rel_pose": pose_t,
        }
