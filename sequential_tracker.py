#!/usr/bin/env python3
"""Sequential pose tracking on Gaussian Splat.

Tracks camera pose across a sequence of frames using differentiable rendering.
Uses previous pose as initialization for each new frame (no IMU).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from splat_localization.camera_utils import (
    CameraIntrinsics,
    pose_to_params,
    params_to_pose,
    axis_angle_to_matrix,
)
from splat_localization.database import ViewDatabase
from splat_localization.localizer import SplatLocalizer
from splat_localization.renderer import SplatRenderer


def compute_ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
) -> torch.Tensor:
    """Compute SSIM between two images.

    Args:
        img1, img2: (H, W, 3) tensors in [0, 1]
        window_size: Size of gaussian window

    Returns:
        Scalar SSIM value (higher = more similar)
    """
    # Convert to (B, C, H, W)
    img1 = img1.permute(2, 0, 1).unsqueeze(0)
    img2 = img2.permute(2, 0, 1).unsqueeze(0)

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    # Create gaussian window
    sigma = 1.5
    coords = torch.arange(window_size, dtype=img1.dtype, device=img1.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g.unsqueeze(0) * g.unsqueeze(1)
    window = window.unsqueeze(0).unsqueeze(0)
    window = window.expand(3, 1, window_size, window_size)

    # Compute means
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=3)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=3)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    # Compute variances
    sigma1_sq = F.conv2d(img1 ** 2, window, padding=window_size//2, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 ** 2, window, padding=window_size//2, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=3) - mu1_mu2

    # SSIM formula
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean()


def compute_tracking_loss(
    rendered: torch.Tensor,
    query: torch.Tensor,
    rgb_weight: float = 0.5,
    ssim_weight: float = 0.5,
) -> Tuple[torch.Tensor, dict]:
    """Compute combined RGB + SSIM loss for tracking.

    Args:
        rendered: (H, W, 3) rendered image
        query: (H, W, 3) query image
        rgb_weight: Weight for L1 RGB loss
        ssim_weight: Weight for SSIM loss

    Returns:
        Tuple of (total_loss, loss_dict with components)
    """
    # L1 RGB loss
    rgb_loss = F.l1_loss(rendered, query)

    # SSIM loss (1 - SSIM, since SSIM=1 means identical)
    ssim_val = compute_ssim(rendered, query)
    ssim_loss = 1.0 - ssim_val

    # Combined loss
    total_loss = rgb_weight * rgb_loss + ssim_weight * ssim_loss

    return total_loss, {
        'rgb': rgb_loss.item(),
        'ssim': ssim_val.item(),
        'total': total_loss.item(),
    }


@dataclass
class TrackingResult:
    """Result from tracking a single frame."""
    frame_idx: int
    pose: torch.Tensor  # (4, 4) estimated pose
    loss: float  # Final optimization loss (combined)
    rgb_loss: float = 0.0  # RGB L1 component
    ssim: float = 0.0  # SSIM value (1.0 = perfect match)
    iterations: int = 0  # Number of iterations used
    used_coarse: bool = False  # Whether coarse localization was used
    used_keyframe: bool = False  # Whether keyframe was used for recovery
    optimization_history: List[float] = field(default_factory=list)


@dataclass
class TrajectoryResult:
    """Result from tracking a full sequence."""
    poses: List[torch.Tensor]  # List of (4, 4) poses
    frame_results: List[TrackingResult]
    total_frames: int
    coarse_count: int  # How many times coarse was used
    avg_loss: float


@dataclass
class Keyframe:
    """A keyframe for relocalization."""
    frame_idx: int
    pose: torch.Tensor
    features: torch.Tensor  # DINO or RGB features for matching
    frame: torch.Tensor  # Original frame


class SequentialTracker:
    """Track camera pose across a sequence of frames."""

    def __init__(
        self,
        renderer: SplatRenderer,
        localizer: SplatLocalizer,
        device: str = "cuda",
    ):
        self.renderer = renderer
        self.localizer = localizer
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Tracking parameters
        self.fine_iterations = 150  # More iterations per frame for tracking
        self.init_iterations = 300  # More iterations for first frame / recovery
        self.fine_lr = 0.005  # Higher LR for faster convergence
        self.coarse_threshold = 0.25  # Higher threshold - trust optimization more
        self.use_motion_model = True  # Use velocity prediction

        # Loss weights (RGB + SSIM)
        self.rgb_weight = 0.5
        self.ssim_weight = 0.5

        # Keyframe parameters
        self.keyframe_interval = 10  # Add keyframe every N frames
        self.keyframe_loss_threshold = 0.04  # Add keyframe if loss below this
        self.max_keyframes = 50  # Maximum keyframes to keep

        # State
        self.current_pose: Optional[torch.Tensor] = None
        self.prev_pose: Optional[torch.Tensor] = None
        self.velocity: Optional[torch.Tensor] = None  # For motion model
        self.keyframes: List[Keyframe] = []
        self.frame_count: int = 0

    def reset(self):
        """Reset tracker state."""
        self.current_pose = None
        self.prev_pose = None
        self.velocity = None
        self.keyframes = []
        self.frame_count = 0

    def _add_keyframe(self, frame: torch.Tensor, pose: torch.Tensor, frame_idx: int):
        """Add a new keyframe."""
        # Extract simple features (downsampled frame)
        with torch.no_grad():
            # Simple feature: downsampled RGB
            features = F.interpolate(
                frame.permute(2, 0, 1).unsqueeze(0),
                size=(64, 64),
                mode='bilinear',
                align_corners=False
            ).squeeze(0).flatten()

        keyframe = Keyframe(
            frame_idx=frame_idx,
            pose=pose.clone(),
            features=features,
            frame=frame.clone(),
        )
        self.keyframes.append(keyframe)

        # Limit number of keyframes
        if len(self.keyframes) > self.max_keyframes:
            # Remove oldest keyframe (keep first one always)
            self.keyframes.pop(1)

    def _find_nearest_keyframe(self, frame: torch.Tensor) -> Optional[Keyframe]:
        """Find the nearest keyframe by feature similarity."""
        if not self.keyframes:
            return None

        # Extract features from current frame
        with torch.no_grad():
            features = F.interpolate(
                frame.permute(2, 0, 1).unsqueeze(0),
                size=(64, 64),
                mode='bilinear',
                align_corners=False
            ).squeeze(0).flatten()

        # Find most similar keyframe
        best_keyframe = None
        best_similarity = -1

        for kf in self.keyframes:
            similarity = F.cosine_similarity(
                features.unsqueeze(0),
                kf.features.unsqueeze(0)
            ).item()
            if similarity > best_similarity:
                best_similarity = similarity
                best_keyframe = kf

        return best_keyframe

    def _should_add_keyframe(self, frame_idx: int, loss: float) -> bool:
        """Decide whether to add a keyframe."""
        # Add on interval
        if frame_idx % self.keyframe_interval == 0:
            return True
        # Add if tracking is very good
        if loss < self.keyframe_loss_threshold:
            # Check distance from last keyframe
            if self.keyframes:
                last_kf_idx = self.keyframes[-1].frame_idx
                if frame_idx - last_kf_idx >= 5:  # At least 5 frames apart
                    return True
        return False

    def _predict_pose(self) -> torch.Tensor:
        """Predict next pose using motion model (constant velocity)."""
        if self.velocity is None or not self.use_motion_model:
            return self.current_pose.clone()

        # Apply velocity: P_predicted = P_current * velocity
        predicted = self.current_pose.clone()
        predicted[:3, 3] = self.current_pose[:3, 3] + self.velocity[:3]

        # For rotation, we could also extrapolate but keep it simple for now
        return predicted

    def _update_velocity(self, new_pose: torch.Tensor):
        """Update velocity estimate from pose change."""
        if self.current_pose is not None:
            # Simple velocity = change in translation
            self.velocity = torch.zeros(4, device=self.device)
            self.velocity[:3] = new_pose[:3, 3] - self.current_pose[:3, 3]

    def _optimize_pose(
        self,
        query_tensor: torch.Tensor,
        init_pose: torch.Tensor,
        intrinsics: CameraIntrinsics,
        iterations: int,
        verbose: bool = False,
    ) -> Tuple[torch.Tensor, List[float], dict]:
        """Run pose optimization from initial pose using RGB + SSIM loss.

        Returns:
            Tuple of (final_pose, loss_history, final_loss_dict)
        """
        axis_angle, translation = pose_to_params(init_pose)
        axis_angle = axis_angle.clone().requires_grad_(True)
        translation = translation.clone().requires_grad_(True)

        optimizer = torch.optim.Adam([axis_angle, translation], lr=self.fine_lr)

        history = []
        final_loss_dict = {}

        for i in range(iterations):
            optimizer.zero_grad()
            pose = params_to_pose(axis_angle, translation)
            render_output = self.localizer._render_differentiable(pose, intrinsics)

            # Combined RGB + SSIM loss
            loss, loss_dict = compute_tracking_loss(
                render_output.rgb, query_tensor,
                rgb_weight=self.rgb_weight,
                ssim_weight=self.ssim_weight,
            )

            loss.backward()
            optimizer.step()
            history.append(loss_dict['total'])
            final_loss_dict = loss_dict

            if verbose and (i + 1) % 50 == 0:
                print(f"    Iter {i+1}: loss={loss_dict['total']:.4f} "
                      f"(rgb={loss_dict['rgb']:.4f}, ssim={loss_dict['ssim']:.3f})")

        with torch.no_grad():
            final_pose = params_to_pose(axis_angle, translation)

        return final_pose, history, final_loss_dict

    def track_frame(
        self,
        frame: torch.Tensor,
        intrinsics: CameraIntrinsics,
        force_coarse: bool = False,
        use_keyframe: bool = False,
    ) -> TrackingResult:
        """Track a single frame.

        Args:
            frame: (H, W, 3) RGB tensor in [0, 1]
            intrinsics: Camera intrinsics
            force_coarse: Force coarse localization from database
            use_keyframe: Try to use nearest keyframe for initialization

        Returns:
            TrackingResult with estimated pose
        """
        self.frame_count += 1
        frame_idx = self.frame_count - 1

        # First frame or forced: use coarse + fine
        if self.current_pose is None or force_coarse:
            # Try keyframe first if available and requested
            if use_keyframe and self.keyframes:
                nearest_kf = self._find_nearest_keyframe(frame)
                if nearest_kf is not None:
                    init_pose = nearest_kf.pose.clone()
                    used_coarse = False  # Using keyframe, not database coarse
                    iterations = self.fine_iterations
                else:
                    force_coarse = True

            if self.current_pose is None or force_coarse:
                # Convert to numpy for coarse
                frame_np = (frame.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

                # Coarse localization from database - get top k candidates
                coarse_results = self.localizer.coarse_localize(frame_np, k=5)

                if coarse_results:
                    # Multi-start: try all candidates and pick best
                    best_pose = None
                    best_loss = float('inf')
                    best_history = []
                    best_loss_dict = {}

                    for candidate in coarse_results[:3]:  # Try top 3
                        cand_pose = torch.tensor(
                            candidate.viewmat,
                            dtype=torch.float32,
                            device=self.device
                        )
                        cand_final, cand_history, cand_loss_dict = self._optimize_pose(
                            frame, cand_pose, intrinsics, self.init_iterations
                        )
                        if cand_history[-1] < best_loss:
                            best_loss = cand_history[-1]
                            best_pose = cand_final
                            best_history = cand_history
                            best_loss_dict = cand_loss_dict

                    init_pose = best_pose
                    # Store for later use
                    self._init_history = best_history
                    self._init_loss_dict = best_loss_dict
                else:
                    # Fallback: use center view and run optimization
                    center = self.renderer.get_center()
                    distance = self.renderer.get_extent() * 2.5
                    from splat_localization.camera_utils import look_at_matrix
                    fallback_pose = torch.tensor(
                        look_at_matrix(center + np.array([0, -distance, distance * 0.3]), center),
                        dtype=torch.float32,
                        device=self.device
                    )
                    # Run optimization on fallback pose
                    init_pose, best_history, best_loss_dict = self._optimize_pose(
                        frame, fallback_pose, intrinsics, self.init_iterations
                    )
                    self._init_history = best_history
                    self._init_loss_dict = best_loss_dict

                used_coarse = True
                iterations = 0  # Already optimized in multi-start
                # Set final results from multi-start
                final_pose = init_pose
                history = self._init_history if self._init_history else []
                loss_dict = self._init_loss_dict if self._init_loss_dict else {}
        else:
            # Use motion model prediction with multi-start
            predicted_pose = self._predict_pose()
            used_coarse = False

            # Try multiple initializations: predicted + small perturbations
            best_pose = None
            best_loss = float('inf')
            best_history = []
            best_loss_dict = {}

            # Generate candidate poses
            candidates = [predicted_pose]
            for _ in range(2):  # Add 2 perturbed versions
                perturb_trans = torch.randn(3, device=self.device) * 0.01
                perturb_rot = torch.randn(3, device=self.device) * 0.02
                R_perturb = axis_angle_to_matrix(perturb_rot)

                R = predicted_pose[:3, :3]
                t = predicted_pose[:3, 3]
                cam_pos = -R.T @ t

                new_R = R_perturb @ R
                new_cam_pos = cam_pos + perturb_trans
                new_t = -new_R @ new_cam_pos

                perturbed = torch.eye(4, device=self.device, dtype=predicted_pose.dtype)
                perturbed[:3, :3] = new_R
                perturbed[:3, 3] = new_t
                candidates.append(perturbed)

            for cand_pose in candidates:
                cand_final, cand_history, cand_loss_dict = self._optimize_pose(
                    frame, cand_pose, intrinsics, self.fine_iterations
                )
                if cand_history[-1] < best_loss:
                    best_loss = cand_history[-1]
                    best_pose = cand_final
                    best_history = cand_history
                    best_loss_dict = cand_loss_dict

            final_pose = best_pose
            history = best_history
            loss_dict = best_loss_dict
            iterations = self.fine_iterations

        final_loss = history[-1] if history else 0.0

        # Check if we need to fall back to coarse or keyframe
        if not used_coarse and final_loss > self.coarse_threshold:
            if self.keyframes:
                # Try nearest keyframe first
                nearest_kf = self._find_nearest_keyframe(frame)
                if nearest_kf is not None:
                    kf_pose, kf_history, kf_loss_dict = self._optimize_pose(
                        frame, nearest_kf.pose, intrinsics, iterations
                    )
                    if kf_history[-1] < final_loss:
                        # Keyframe gave better result
                        final_pose = kf_pose
                        history = kf_history
                        final_loss = kf_history[-1]
                        loss_dict = kf_loss_dict

            # If still bad, fall back to database coarse
            if final_loss > self.coarse_threshold:
                self.frame_count -= 1  # Compensate for recursive call
                return self.track_frame(frame, intrinsics, force_coarse=True)

        # Update state
        self._update_velocity(final_pose)
        self.prev_pose = self.current_pose
        self.current_pose = final_pose

        # Add keyframe if appropriate
        if self._should_add_keyframe(frame_idx, final_loss):
            self._add_keyframe(frame, final_pose, frame_idx)

        return TrackingResult(
            frame_idx=frame_idx,
            pose=final_pose,
            loss=final_loss,
            rgb_loss=loss_dict.get('rgb', 0.0),
            ssim=loss_dict.get('ssim', 0.0),
            iterations=iterations,
            used_coarse=used_coarse,
            used_keyframe=False,  # Will be set if keyframe recovery was used
            optimization_history=history,
        )

    def track_sequence(
        self,
        frames: List[torch.Tensor],
        intrinsics: CameraIntrinsics,
        verbose: bool = True,
    ) -> TrajectoryResult:
        """Track a sequence of frames.

        Args:
            frames: List of (H, W, 3) RGB tensors in [0, 1]
            intrinsics: Camera intrinsics
            verbose: Print progress

        Returns:
            TrajectoryResult with all poses
        """
        self.reset()

        poses = []
        results = []
        coarse_count = 0
        total_loss = 0.0

        for i, frame in enumerate(frames):
            if verbose:
                print(f"Frame {i+1}/{len(frames)}", end=" ")

            result = self.track_frame(frame, intrinsics)

            poses.append(result.pose)
            results.append(result)

            if result.used_coarse:
                coarse_count += 1

            total_loss += result.loss

            if verbose:
                status = "COARSE" if result.used_coarse else "TRACK"
                kf_info = f" [KF:{len(self.keyframes)}]" if self._should_add_keyframe(result.frame_idx, result.loss) else ""
                print(f"[{status}] loss={result.loss:.4f} (rgb={result.rgb_loss:.3f}, ssim={result.ssim:.3f}){kf_info}")

        avg_loss = total_loss / len(frames) if frames else 0.0

        return TrajectoryResult(
            poses=poses,
            frame_results=results,
            total_frames=len(frames),
            coarse_count=coarse_count,
            avg_loss=avg_loss,
        )


def generate_test_trajectory(
    renderer: SplatRenderer,
    database: ViewDatabase,
    num_frames: int = 20,
    start_view_idx: int = 0,
    motion_type: str = "circle",
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Generate a test trajectory by interpolating/extrapolating from training views.

    Args:
        renderer: SplatRenderer
        database: ViewDatabase with training views
        num_frames: Number of frames to generate
        start_view_idx: Starting view index
        motion_type: "circle", "linear", "random", "forward", "pan_left", "pan_right", "tilt"

    Returns:
        Tuple of (frames, gt_poses) - rendered frames and ground truth poses
    """
    device = renderer.device
    intrinsics = database.intrinsics

    # Get starting pose
    start_pose = torch.tensor(
        database.views[start_view_idx].viewmat,
        dtype=torch.float32,
        device=device
    )

    frames = []
    gt_poses = []

    if motion_type == "circle" or motion_type == "orbit":
        # Gentle sideways motion while keeping orientation similar
        # Like walking sideways while looking at the same scene
        R = start_pose[:3, :3]
        t = start_pose[:3, 3]
        cam_pos = -R.T @ t  # Camera position in world

        # Get camera right direction
        right_dir = R.T @ torch.tensor([1, 0, 0], device=device, dtype=torch.float32)

        # Small arc motion: left to right
        arc_width = 0.12  # Total width of arc
        arc_depth = 0.03  # How much forward/back variation

        for i in range(num_frames):
            # Position along arc (-0.5 to 0.5)
            t_param = (i / (num_frames - 1)) - 0.5

            # Offset: sideways + slight forward arc
            sideways = t_param * arc_width
            forward_offset = -arc_depth * (1 - 4 * t_param * t_param)  # Parabolic

            forward_dir = R.T @ torch.tensor([0, 0, 1], device=device, dtype=torch.float32)
            offset = right_dir * sideways + forward_dir * forward_offset

            new_cam_pos = cam_pos + offset
            new_t = -R @ new_cam_pos

            pose = torch.eye(4, device=device, dtype=torch.float32)
            pose[:3, :3] = R  # Keep same orientation
            pose[:3, 3] = new_t

            gt_poses.append(pose)
            render_out = renderer.render(pose, intrinsics, render_semantic=False)
            frames.append(render_out.rgb.clone())

    elif motion_type == "linear":
        # Linear motion between two views
        end_idx = min(start_view_idx + 10, len(database.views) - 1)
        end_pose = torch.tensor(
            database.views[end_idx].viewmat,
            dtype=torch.float32,
            device=device
        )

        for i in range(num_frames):
            t = i / (num_frames - 1)
            # Linear interpolation (simple, not proper SE3 interp)
            pose = (1 - t) * start_pose + t * end_pose
            gt_poses.append(pose)

            render_out = renderer.render(pose, intrinsics, render_semantic=False)
            frames.append(render_out.rgb.clone())

    elif motion_type == "random":
        # Random small perturbations from start
        pose = start_pose.clone()
        for i in range(num_frames):
            # Small random motion
            if i > 0:
                trans_delta = torch.randn(3, device=device) * 0.02
                rot_delta = torch.randn(3, device=device) * 0.01
                R_delta = axis_angle_to_matrix(rot_delta)

                R = pose[:3, :3]
                t = pose[:3, 3]
                cam_pos = -R.T @ t

                new_R = R_delta @ R
                new_cam_pos = cam_pos + trans_delta
                new_t = -new_R @ new_cam_pos

                pose = torch.eye(4, device=device, dtype=torch.float32)
                pose[:3, :3] = new_R
                pose[:3, 3] = new_t

            gt_poses.append(pose.clone())
            render_out = renderer.render(pose, intrinsics, render_semantic=False)
            frames.append(render_out.rgb.clone())

    elif motion_type == "forward":
        # Move camera forward (dolly in)
        R = start_pose[:3, :3]
        t = start_pose[:3, 3]
        cam_pos = -R.T @ t
        forward = R.T @ torch.tensor([0, 0, 1], device=device, dtype=torch.float32)

        total_distance = 0.15
        for i in range(num_frames):
            dist = total_distance * i / (num_frames - 1)
            new_cam_pos = cam_pos + forward * dist
            new_t = -R @ new_cam_pos

            pose = torch.eye(4, device=device, dtype=torch.float32)
            pose[:3, :3] = R
            pose[:3, 3] = new_t

            gt_poses.append(pose)
            render_out = renderer.render(pose, intrinsics, render_semantic=False)
            frames.append(render_out.rgb.clone())

    elif motion_type == "pan_left" or motion_type == "pan_right":
        # Pan camera left or right (rotate around Y axis)
        R = start_pose[:3, :3]
        t = start_pose[:3, 3]
        cam_pos = -R.T @ t

        total_angle = np.radians(15 if motion_type == "pan_left" else -15)
        for i in range(num_frames):
            angle = total_angle * i / (num_frames - 1)
            axis = torch.tensor([0, 1, 0], device=device, dtype=torch.float32) * angle
            R_delta = axis_angle_to_matrix(axis)
            new_R = R_delta @ R
            new_t = -new_R @ cam_pos

            pose = torch.eye(4, device=device, dtype=torch.float32)
            pose[:3, :3] = new_R
            pose[:3, 3] = new_t

            gt_poses.append(pose)
            render_out = renderer.render(pose, intrinsics, render_semantic=False)
            frames.append(render_out.rgb.clone())

    elif motion_type == "tilt":
        # Tilt camera up then down (rotate around X axis)
        R = start_pose[:3, :3]
        t = start_pose[:3, 3]
        cam_pos = -R.T @ t

        max_angle = np.radians(10)
        for i in range(num_frames):
            # Sinusoidal tilt: up, back to center, down, back to center
            angle = max_angle * np.sin(2 * np.pi * i / num_frames)
            axis = torch.tensor([1, 0, 0], device=device, dtype=torch.float32) * angle
            R_delta = axis_angle_to_matrix(axis)
            new_R = R @ R_delta  # Apply in camera frame
            new_t = -new_R @ cam_pos

            pose = torch.eye(4, device=device, dtype=torch.float32)
            pose[:3, :3] = new_R
            pose[:3, 3] = new_t

            gt_poses.append(pose)
            render_out = renderer.render(pose, intrinsics, render_semantic=False)
            frames.append(render_out.rgb.clone())

    elif motion_type == "rotate360" or motion_type == "spin":
        # Rotate 360 degrees in place (around world up axis)
        R = start_pose[:3, :3]
        t = start_pose[:3, 3]
        cam_pos = -R.T @ t

        # Full rotation
        total_angle = np.radians(360)
        for i in range(num_frames):
            angle = total_angle * i / num_frames  # Don't include endpoint to avoid duplicate
            # Rotate around world Z axis (up)
            axis = torch.tensor([0, 0, 1], device=device, dtype=torch.float32) * angle
            R_delta = axis_angle_to_matrix(axis)
            new_R = R_delta @ R  # Rotate in world frame
            new_t = -new_R @ cam_pos  # Same position, new orientation

            pose = torch.eye(4, device=device, dtype=torch.float32)
            pose[:3, :3] = new_R
            pose[:3, 3] = new_t

            gt_poses.append(pose)
            render_out = renderer.render(pose, intrinsics, render_semantic=False)
            frames.append(render_out.rgb.clone())

    return frames, gt_poses


def compute_trajectory_error(
    estimated_poses: List[torch.Tensor],
    gt_poses: List[torch.Tensor],
) -> Tuple[List[float], List[float]]:
    """Compute per-frame translation and rotation errors."""
    trans_errors = []
    rot_errors = []

    for est, gt in zip(estimated_poses, gt_poses):
        # Translation error
        R_est, t_est = est[:3, :3], est[:3, 3]
        R_gt, t_gt = gt[:3, :3], gt[:3, 3]

        cam_pos_est = -R_est.T @ t_est
        cam_pos_gt = -R_gt.T @ t_gt
        trans_err = torch.norm(cam_pos_est - cam_pos_gt).item()
        trans_errors.append(trans_err)

        # Rotation error
        R_rel = R_est.T @ R_gt
        trace = torch.trace(R_rel)
        cos_angle = (trace - 1) / 2
        cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
        rot_err = torch.rad2deg(torch.acos(cos_angle)).item()
        rot_errors.append(rot_err)

    return trans_errors, rot_errors


def visualize_tracking(
    frames: List[torch.Tensor],
    estimated_poses: List[torch.Tensor],
    gt_poses: List[torch.Tensor],
    results: List[TrackingResult],
    output_path: Optional[Path] = None,
):
    """Visualize tracking results."""
    trans_errors, rot_errors = compute_trajectory_error(estimated_poses, gt_poses)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Sample frames
    sample_indices = [0, len(frames)//2, len(frames)-1]
    for i, idx in enumerate(sample_indices):
        frame = frames[idx].cpu().numpy()
        axes[0, i].imshow(frame)
        axes[0, i].set_title(f"Frame {idx}\nloss={results[idx].loss:.4f}")
        axes[0, i].axis("off")

    # Translation error over time
    axes[1, 0].plot(trans_errors, 'b-', linewidth=2)
    axes[1, 0].set_xlabel("Frame")
    axes[1, 0].set_ylabel("Translation Error")
    axes[1, 0].set_title(f"Translation Error\nmean={np.mean(trans_errors):.4f}")
    axes[1, 0].grid(True, alpha=0.3)

    # Rotation error over time
    axes[1, 1].plot(rot_errors, 'r-', linewidth=2)
    axes[1, 1].set_xlabel("Frame")
    axes[1, 1].set_ylabel("Rotation Error (deg)")
    axes[1, 1].set_title(f"Rotation Error\nmean={np.mean(rot_errors):.2f}°")
    axes[1, 1].grid(True, alpha=0.3)

    # Loss over time
    losses = [r.loss for r in results]
    colors = ['red' if r.used_coarse else 'blue' for r in results]
    axes[1, 2].scatter(range(len(losses)), losses, c=colors, s=30)
    axes[1, 2].plot(losses, 'k-', alpha=0.3)
    axes[1, 2].set_xlabel("Frame")
    axes[1, 2].set_ylabel("Optimization Loss")
    axes[1, 2].set_title(f"Loss (red=coarse, blue=track)\nmean={np.mean(losses):.4f}")
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Saved visualization to {output_path}")
    else:
        plt.show()

    plt.close()


def visualize_trajectory_3d(
    frames: List[torch.Tensor],
    estimated_poses: List[torch.Tensor],
    gt_poses: List[torch.Tensor],
    results: List[TrackingResult],
    output_path: Optional[Path] = None,
    num_sample_views: int = 6,
):
    """Visualize 3D trajectory with sample views."""
    from mpl_toolkits.mplot3d import Axes3D

    # Extract camera positions
    est_positions = []
    gt_positions = []
    est_directions = []  # Camera forward directions

    for est, gt in zip(estimated_poses, gt_poses):
        R_est, t_est = est[:3, :3].cpu().numpy(), est[:3, 3].cpu().numpy()
        R_gt, t_gt = gt[:3, :3].cpu().numpy(), gt[:3, 3].cpu().numpy()

        # Camera position = -R^T @ t
        est_pos = -R_est.T @ t_est
        gt_pos = -R_gt.T @ t_gt
        est_positions.append(est_pos)
        gt_positions.append(gt_pos)

        # Camera forward direction (z-axis in camera frame, transformed to world)
        forward = R_est.T @ np.array([0, 0, 1])
        est_directions.append(forward)

    est_positions = np.array(est_positions)
    gt_positions = np.array(gt_positions)
    est_directions = np.array(est_directions)

    # Create figure with 3D plot and sample views
    fig = plt.figure(figsize=(18, 10))

    # 3D trajectory plot
    ax3d = fig.add_subplot(2, 3, (1, 4), projection='3d')

    # Plot trajectories
    ax3d.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
              'g-', linewidth=2, label='Ground Truth', alpha=0.7)
    ax3d.plot(est_positions[:, 0], est_positions[:, 1], est_positions[:, 2],
              'b-', linewidth=2, label='Estimated', alpha=0.7)

    # Plot start and end markers
    ax3d.scatter(*gt_positions[0], c='green', s=100, marker='o', label='Start')
    ax3d.scatter(*gt_positions[-1], c='red', s=100, marker='s', label='End')

    # Plot camera frustums at sample points
    sample_indices = np.linspace(0, len(frames)-1, num_sample_views, dtype=int)
    arrow_scale = 0.02

    for idx in sample_indices:
        pos = est_positions[idx]
        direction = est_directions[idx]
        ax3d.quiver(pos[0], pos[1], pos[2],
                   direction[0]*arrow_scale, direction[1]*arrow_scale, direction[2]*arrow_scale,
                   color='blue', alpha=0.6, arrow_length_ratio=0.3)

    ax3d.set_xlabel('X')
    ax3d.set_ylabel('Y')
    ax3d.set_zlabel('Z')
    ax3d.set_title('3D Camera Trajectory\n(green=GT, blue=estimated)')
    ax3d.legend(loc='upper left')

    # Make axes equal
    max_range = np.array([
        est_positions[:, 0].max() - est_positions[:, 0].min(),
        est_positions[:, 1].max() - est_positions[:, 1].min(),
        est_positions[:, 2].max() - est_positions[:, 2].min()
    ]).max() / 2.0

    mid_x = (est_positions[:, 0].max() + est_positions[:, 0].min()) * 0.5
    mid_y = (est_positions[:, 1].max() + est_positions[:, 1].min()) * 0.5
    mid_z = (est_positions[:, 2].max() + est_positions[:, 2].min()) * 0.5

    ax3d.set_xlim(mid_x - max_range, mid_x + max_range)
    ax3d.set_ylim(mid_y - max_range, mid_y + max_range)
    ax3d.set_zlim(mid_z - max_range, mid_z + max_range)

    # Sample views
    view_positions = [(0, 2), (0, 4), (1, 2), (1, 4)]  # Grid positions for views
    for i, (row, col) in enumerate(view_positions):
        if i >= len(sample_indices):
            break
        idx = sample_indices[i]
        ax = fig.add_subplot(2, 6, col + row * 6)
        frame = frames[idx].cpu().numpy()
        ax.imshow(frame)
        ax.set_title(f'Frame {idx}\nloss={results[idx].loss:.4f}', fontsize=9)
        ax.axis('off')

        # Add colored border based on tracking status
        color = 'red' if results[idx].used_coarse else 'blue'
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3)

    plt.suptitle('Sequential Tracking: 3D Trajectory + Sample Views', fontsize=14)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved 3D visualization to {output_path}")
    else:
        plt.show()

    plt.close()


def visualize_trajectory_with_strip(
    frames: List[torch.Tensor],
    estimated_poses: List[torch.Tensor],
    gt_poses: List[torch.Tensor],
    results: List[TrackingResult],
    output_path: Optional[Path] = None,
):
    """Visualize trajectory with a strip of views showing the sequence."""
    from mpl_toolkits.mplot3d import Axes3D

    # Extract camera positions
    est_positions = []
    gt_positions = []

    for est, gt in zip(estimated_poses, gt_poses):
        R_est, t_est = est[:3, :3].cpu().numpy(), est[:3, 3].cpu().numpy()
        R_gt, t_gt = gt[:3, :3].cpu().numpy(), gt[:3, 3].cpu().numpy()
        est_positions.append(-R_est.T @ t_est)
        gt_positions.append(-R_gt.T @ t_gt)

    est_positions = np.array(est_positions)
    gt_positions = np.array(gt_positions)

    # Compute errors
    trans_errors, rot_errors = compute_trajectory_error(estimated_poses, gt_poses)

    # Create figure
    fig = plt.figure(figsize=(20, 12))

    # Top row: Strip of views
    num_views = min(10, len(frames))
    view_indices = np.linspace(0, len(frames)-1, num_views, dtype=int)

    for i, idx in enumerate(view_indices):
        ax = fig.add_subplot(3, num_views, i + 1)
        frame = frames[idx].cpu().numpy()
        ax.imshow(frame)
        ax.set_title(f'{idx}', fontsize=10)
        ax.axis('off')

        # Color border by error
        err = rot_errors[idx]
        color = plt.cm.RdYlGn(1.0 - min(err / 5.0, 1.0))  # Green=low error, Red=high
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(4)
            spine.set_visible(True)

    # Middle row: 3D trajectory (two views)
    ax3d_1 = fig.add_subplot(3, 2, 3, projection='3d')
    ax3d_2 = fig.add_subplot(3, 2, 4, projection='3d')

    for ax3d, elev, azim, title in [(ax3d_1, 30, 45, 'View 1'), (ax3d_2, 60, 135, 'View 2')]:
        ax3d.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
                  'g-', linewidth=2, label='GT', alpha=0.8)
        ax3d.plot(est_positions[:, 0], est_positions[:, 1], est_positions[:, 2],
                  'b--', linewidth=2, label='Est', alpha=0.8)

        # Color points by frame number
        colors = plt.cm.viridis(np.linspace(0, 1, len(est_positions)))
        ax3d.scatter(est_positions[:, 0], est_positions[:, 1], est_positions[:, 2],
                    c=colors, s=30, alpha=0.6)

        ax3d.scatter(*gt_positions[0], c='green', s=150, marker='^', label='Start')
        ax3d.scatter(*gt_positions[-1], c='red', s=150, marker='v', label='End')

        ax3d.set_xlabel('X')
        ax3d.set_ylabel('Y')
        ax3d.set_zlabel('Z')
        ax3d.set_title(f'3D Trajectory - {title}')
        ax3d.view_init(elev=elev, azim=azim)
        ax3d.legend(fontsize=8)

    # Bottom row: Error plots
    ax_trans = fig.add_subplot(3, 2, 5)
    ax_trans.fill_between(range(len(trans_errors)), trans_errors, alpha=0.3, color='blue')
    ax_trans.plot(trans_errors, 'b-', linewidth=2)
    ax_trans.set_xlabel('Frame')
    ax_trans.set_ylabel('Translation Error')
    ax_trans.set_title(f'Translation Error (mean={np.mean(trans_errors):.4f})')
    ax_trans.grid(True, alpha=0.3)

    ax_rot = fig.add_subplot(3, 2, 6)
    ax_rot.fill_between(range(len(rot_errors)), rot_errors, alpha=0.3, color='red')
    ax_rot.plot(rot_errors, 'r-', linewidth=2)
    ax_rot.set_xlabel('Frame')
    ax_rot.set_ylabel('Rotation Error (deg)')
    ax_rot.set_title(f'Rotation Error (mean={np.mean(rot_errors):.2f}°)')
    ax_rot.grid(True, alpha=0.3)

    plt.suptitle(f'Sequential Tracking Results: {len(frames)} frames', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved trajectory visualization to {output_path}")
    else:
        plt.show()

    plt.close()


def visualize_tracked_vs_gt_renders(
    renderer: "SplatRenderer",
    intrinsics: CameraIntrinsics,
    estimated_poses: List[torch.Tensor],
    gt_poses: List[torch.Tensor],
    output_path: Optional[Path] = None,
    num_samples: int = 8,
):
    """Visualize rendered images at tracked pose vs GT pose.

    Shows side-by-side comparison: left=tracked, right=GT, with difference image.

    Args:
        renderer: SplatRenderer for rendering
        intrinsics: Camera intrinsics
        estimated_poses: List of estimated poses
        gt_poses: List of ground truth poses
        output_path: Where to save visualization
        num_samples: Number of frames to sample for comparison
    """
    n_frames = len(estimated_poses)
    sample_indices = np.linspace(0, n_frames - 1, min(num_samples, n_frames), dtype=int)

    fig, axes = plt.subplots(len(sample_indices), 4, figsize=(16, 3 * len(sample_indices)))

    if len(sample_indices) == 1:
        axes = axes.reshape(1, -1)

    for row, idx in enumerate(sample_indices):
        est_pose = estimated_poses[idx]
        gt_pose = gt_poses[idx]

        # Render at estimated pose
        with torch.no_grad():
            est_render = renderer.render(est_pose, intrinsics, render_semantic=False)
            est_rgb = est_render.rgb.cpu().numpy()

            # Render at GT pose
            gt_render = renderer.render(gt_pose, intrinsics, render_semantic=False)
            gt_rgb = gt_render.rgb.cpu().numpy()

        # Compute difference
        diff = np.abs(est_rgb - gt_rgb)
        diff_enhanced = np.clip(diff * 5, 0, 1)  # Enhance for visibility

        # Compute error metrics
        R_est = est_pose[:3, :3].cpu().numpy()
        R_gt = gt_pose[:3, :3].cpu().numpy()
        R_diff = R_est @ R_gt.T
        trace = np.clip((np.trace(R_diff) - 1) / 2, -1, 1)
        rot_err = np.degrees(np.arccos(trace))

        # Show renders
        axes[row, 0].imshow(est_rgb)
        axes[row, 0].set_title(f'Frame {idx}: Tracked Pose')
        axes[row, 0].axis('off')

        axes[row, 1].imshow(gt_rgb)
        axes[row, 1].set_title(f'Frame {idx}: GT Pose')
        axes[row, 1].axis('off')

        axes[row, 2].imshow(diff_enhanced)
        axes[row, 2].set_title(f'Difference (5x)')
        axes[row, 2].axis('off')

        # Overlay comparison
        overlay = est_rgb.copy()
        overlay[:, :, 0] = est_rgb.mean(axis=2)  # Red channel = tracked
        overlay[:, :, 1] = gt_rgb.mean(axis=2)   # Green channel = GT
        overlay[:, :, 2] = 0
        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title(f'Overlay (R=tracked, G=GT)\nRot err: {rot_err:.2f}°')
        axes[row, 3].axis('off')

    plt.suptitle('Tracked vs Ground Truth Pose Renders', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved tracked vs GT comparison to {output_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Sequential pose tracking test")
    parser.add_argument("--splat-path", type=Path, required=True)
    parser.add_argument("--database-path", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--start-view", type=int, default=30)
    parser.add_argument("--motion", choices=["orbit", "circle", "linear", "random", "forward", "pan_left", "pan_right", "tilt", "rotate360", "spin"], default="orbit")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load components
    print("Loading splat and database...")
    renderer = SplatRenderer(args.splat_path, device=device)
    database = ViewDatabase.load(args.database_path, renderer=renderer)
    localizer = SplatLocalizer(renderer, database, device=device)

    # Create tracker
    tracker = SequentialTracker(renderer, localizer, device=device)

    # Generate test trajectory
    print(f"\nGenerating {args.num_frames} frames with {args.motion} motion...")
    frames, gt_poses = generate_test_trajectory(
        renderer, database,
        num_frames=args.num_frames,
        start_view_idx=args.start_view,
        motion_type=args.motion,
    )

    # Track sequence
    print("\nTracking sequence...")
    print("-" * 50)
    result = tracker.track_sequence(frames, database.intrinsics, verbose=True)
    print("-" * 50)

    # Compute errors
    trans_errors, rot_errors = compute_trajectory_error(result.poses, gt_poses)

    print(f"\nResults:")
    print(f"  Total frames: {result.total_frames}")
    print(f"  Coarse used: {result.coarse_count} times")
    print(f"  Avg loss: {result.avg_loss:.4f}")
    print(f"  Avg translation error: {np.mean(trans_errors):.4f}")
    print(f"  Avg rotation error: {np.mean(rot_errors):.2f}°")

    # Visualize
    output_path = args.output or Path("tracking_result.png")
    visualize_tracking(frames, result.poses, gt_poses, result.frame_results, output_path)

    # 3D trajectory visualization
    output_3d = output_path.with_name(output_path.stem + "_3d.png")
    visualize_trajectory_3d(frames, result.poses, gt_poses, result.frame_results, output_3d)

    # Trajectory with strip
    output_strip = output_path.with_name(output_path.stem + "_strip.png")
    visualize_trajectory_with_strip(frames, result.poses, gt_poses, result.frame_results, output_strip)


if __name__ == "__main__":
    main()
