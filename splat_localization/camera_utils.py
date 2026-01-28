"""Camera utilities for splat localization.

Provides camera intrinsics handling and look-at matrix construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def to_matrix(self) -> torch.Tensor:
        """Convert to 3x3 intrinsic matrix."""
        return torch.tensor(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )

    def to_numpy_matrix(self) -> np.ndarray:
        """Convert to 3x3 intrinsic matrix as numpy array."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

    @classmethod
    def from_fov(
        cls, fov_deg: float, width: int, height: int
    ) -> "CameraIntrinsics":
        """Create intrinsics from field of view angle.

        Args:
            fov_deg: Horizontal field of view in degrees
            width: Image width in pixels
            height: Image height in pixels

        Returns:
            CameraIntrinsics with computed focal lengths
        """
        fov_rad = np.radians(fov_deg)
        fx = width / (2.0 * np.tan(fov_rad / 2.0))
        fy = fx  # Assume square pixels
        cx = width / 2.0
        cy = height / 2.0
        return cls(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)

    @classmethod
    def from_transforms_json(cls, data: dict) -> "CameraIntrinsics":
        """Create intrinsics from transforms.json data.

        Args:
            data: Dictionary with 'w', 'h', 'fl_x', 'fl_y', 'cx', 'cy' keys

        Returns:
            CameraIntrinsics instance
        """
        return cls(
            fx=data["fl_x"],
            fy=data["fl_y"],
            cx=data["cx"],
            cy=data["cy"],
            width=data["w"],
            height=data["h"],
        )


def look_at_matrix(
    camera_pos: np.ndarray, target: np.ndarray, up: np.ndarray = None
) -> np.ndarray:
    """Create world-to-camera transformation matrix.

    Uses convention where camera looks along +Z axis, with -Y as up in camera space.

    Args:
        camera_pos: (3,) Camera position in world coordinates
        target: (3,) Target point to look at in world coordinates
        up: (3,) Up vector in world coordinates (default: [0, 0, 1])

    Returns:
        (4, 4) world-to-camera transformation matrix
    """
    if up is None:
        up = np.array([0.0, 0.0, 1.0])

    # Forward direction (camera looks along +Z)
    forward = target - camera_pos
    forward = forward / (np.linalg.norm(forward) + 1e-8)

    # Right direction
    right = np.cross(forward, up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-6:
        # Forward is parallel to up, use different up vector
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        right_norm = np.linalg.norm(right)
    right = right / (right_norm + 1e-8)

    # Recompute up to ensure orthogonality
    up_new = np.cross(right, forward)

    # Build camera-to-world matrix
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = -up_new  # Flip to match OpenGL convention
    c2w[:3, 2] = forward
    c2w[:3, 3] = camera_pos

    # Invert to get world-to-camera
    w2c = np.linalg.inv(c2w).astype(np.float32)
    return w2c


def c2w_to_w2c(c2w: np.ndarray) -> np.ndarray:
    """Convert camera-to-world matrix to world-to-camera matrix.

    Args:
        c2w: (4, 4) camera-to-world transformation matrix

    Returns:
        (4, 4) world-to-camera transformation matrix
    """
    return np.linalg.inv(c2w).astype(np.float32)


# OpenGL to OpenCV conversion matrix (flip Y and Z)
OPENGL_TO_OPENCV = np.array([
    [1,  0,  0],
    [0, -1,  0],
    [0,  0, -1]
], dtype=np.float32)


def nerfstudio_c2w_to_gsplat_w2c(c2w_3x4: np.ndarray) -> np.ndarray:
    """Convert nerfstudio camera-to-world pose to gsplat world-to-camera.

    Nerfstudio uses OpenGL convention (Y up, -Z forward).
    gsplat expects OpenCV convention (Y down, Z forward).

    Args:
        c2w_3x4: (3, 4) camera-to-world matrix from nerfstudio

    Returns:
        (4, 4) world-to-camera matrix for gsplat rendering
    """
    # Convert 3x4 to 4x4
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :] = c2w_3x4

    # Apply OpenGL->OpenCV conversion to the rotation part
    R = c2w[:3, :3]
    R_opencv = R @ OPENGL_TO_OPENCV
    c2w[:3, :3] = R_opencv

    # Invert to get world-to-camera
    w2c = np.linalg.inv(c2w).astype(np.float32)
    return w2c


def w2c_to_c2w(w2c: np.ndarray) -> np.ndarray:
    """Convert world-to-camera matrix to camera-to-world matrix.

    Args:
        w2c: (4, 4) world-to-camera transformation matrix

    Returns:
        (4, 4) camera-to-world transformation matrix
    """
    return np.linalg.inv(w2c).astype(np.float32)


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle representation to rotation matrix.

    Args:
        axis_angle: (3,) axis-angle vector where direction is rotation axis
                   and magnitude is rotation angle in radians

    Returns:
        (3, 3) rotation matrix
    """
    theta = torch.norm(axis_angle)
    if theta < 1e-8:
        return torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype)

    axis = axis_angle / theta
    K = torch.tensor(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        device=axis_angle.device,
        dtype=axis_angle.dtype,
    )

    # Rodrigues formula: R = I + sin(theta)*K + (1-cos(theta))*K^2
    R = (
        torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype)
        + torch.sin(theta) * K
        + (1 - torch.cos(theta)) * (K @ K)
    )
    return R


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix to axis-angle representation.

    Args:
        R: (3, 3) rotation matrix

    Returns:
        (3,) axis-angle vector
    """
    theta = torch.acos(torch.clamp((torch.trace(R) - 1) / 2, -1.0, 1.0))

    if theta < 1e-8:
        return torch.zeros(3, device=R.device, dtype=R.dtype)

    axis = (
        torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        / (2 * torch.sin(theta))
    )
    return axis * theta


def pose_to_params(pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert 4x4 pose matrix to optimizable parameters.

    Args:
        pose: (4, 4) transformation matrix

    Returns:
        Tuple of:
            - axis_angle: (3,) rotation as axis-angle
            - translation: (3,) translation vector
    """
    R = pose[:3, :3]
    t = pose[:3, 3]
    axis_angle = matrix_to_axis_angle(R)
    return axis_angle, t


def params_to_pose(
    axis_angle: torch.Tensor, translation: torch.Tensor
) -> torch.Tensor:
    """Convert optimizable parameters to 4x4 pose matrix.

    Args:
        axis_angle: (3,) rotation as axis-angle
        translation: (3,) translation vector

    Returns:
        (4, 4) transformation matrix
    """
    R = axis_angle_to_matrix(axis_angle)
    pose = torch.eye(4, device=axis_angle.device, dtype=axis_angle.dtype)
    pose[:3, :3] = R
    pose[:3, 3] = translation
    return pose
