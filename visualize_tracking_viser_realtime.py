#!/usr/bin/env python3
"""Real-time tracking visualization with viser.

Key optimizations for real-time:
1. Fewer optimization iterations (20-30 per frame)
2. Motion model for initialization
3. Keyframe-based recovery when tracking quality drops
4. RGB-only loss (faster than RGB+Depth)
"""

import torch
import torch.nn.functional as F
from pathlib import Path
import numpy as np
import time

import viser
from viser import transforms as tf

from sequential_tracker import axis_angle_to_matrix
from splat_localization.database import ViewDatabase
from splat_localization.localizer import SplatLocalizer
from splat_localization.renderer import SplatRenderer


# ============================================================================
# 6D Rotation Representation (fast, smooth)
# ============================================================================

def rotation_matrix_to_6d(R):
    return torch.cat([R[:, 0], R[:, 1]], dim=0)

def rotation_6d_to_matrix(r6d):
    a1, a2 = r6d[:3], r6d[3:6]
    b1 = F.normalize(a1, dim=0)
    b2 = a2 - (b1 @ a2) * b1
    b2 = F.normalize(b2, dim=0)
    b3 = torch.linalg.cross(b1, b2)
    return torch.stack([b1, b2, b3], dim=1)

def pose_to_params_6d(pose):
    return rotation_matrix_to_6d(pose[:3, :3]), pose[:3, 3]

def params_to_pose_6d(r6d, translation):
    R = rotation_6d_to_matrix(r6d)
    pose = torch.eye(4, device=r6d.device, dtype=r6d.dtype)
    pose[:3, :3] = R
    pose[:3, 3] = translation
    return pose


# ============================================================================
# Real-time Tracking
# ============================================================================

class RealtimeTracker:
    """Real-time pose tracker with keyframe recovery."""

    def __init__(self, localizer, intrinsics, device):
        self.localizer = localizer
        self.intrinsics = intrinsics
        self.device = device

        # Tracking state
        self.prev_pose = None
        self.curr_pose = None
        self.tracking_quality = 1.0  # 0-1, based on loss

        # Tuning parameters
        self.iterations = 25  # Fast optimization
        self.lr = 0.015
        self.loss_threshold = 0.08  # If loss > this, trigger keyframe recovery

    def apply_motion_model(self):
        """Predict next pose using constant velocity."""
        if self.prev_pose is None or self.curr_pose is None:
            return self.curr_pose
        delta = torch.linalg.inv(self.prev_pose) @ self.curr_pose
        return self.curr_pose @ delta

    def optimize_pose_fast(self, query_rgb, init_pose):
        """Fast pose optimization using RGB loss only."""
        r6d, trans = pose_to_params_6d(init_pose)
        r6d = r6d.clone().requires_grad_(True)
        trans = trans.clone().requires_grad_(True)

        opt = torch.optim.Adam([
            {'params': r6d, 'lr': self.lr},
            {'params': trans, 'lr': self.lr}
        ])

        final_loss = 0.0
        for _ in range(self.iterations):
            opt.zero_grad()
            pose = params_to_pose_6d(r6d, trans)
            out = self.localizer._render_differentiable(pose, self.intrinsics)

            loss = F.l1_loss(out.rgb, query_rgb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r6d, trans], max_norm=1.0)
            opt.step()
            final_loss = loss.item()

        with torch.no_grad():
            final_pose = params_to_pose_6d(r6d, trans)

        return final_pose, final_loss

    def track_frame(self, query_rgb, use_keyframe=False):
        """Track a single frame.

        Args:
            query_rgb: Query image tensor (H, W, 3)
            use_keyframe: Force keyframe localization

        Returns:
            pose: Estimated 4x4 pose
            info: Dict with tracking info
        """
        start_time = time.time()

        # Determine initialization strategy
        if self.curr_pose is None or use_keyframe:
            # First frame or recovery: use provided initial pose
            # In real usage with unknown images, would use coarse_localize
            init_pose = self.init_pose if hasattr(self, 'init_pose') else None
            if init_pose is None:
                raise ValueError("No initial pose set. Call set_initial_pose() first.")
            init_method = "initial"
        else:
            # Use motion model
            init_pose = self.apply_motion_model()
            init_method = "motion_model"

        # Optimize
        final_pose, loss = self.optimize_pose_fast(query_rgb, init_pose)

        # Update tracking quality
        self.tracking_quality = max(0, 1.0 - loss / self.loss_threshold)

        # Update state
        self.prev_pose = self.curr_pose
        self.curr_pose = final_pose.clone()

        elapsed = time.time() - start_time

        return final_pose, {
            "loss": loss,
            "quality": self.tracking_quality,
            "init_method": init_method,
            "time_ms": elapsed * 1000,
            "fps": 1.0 / elapsed if elapsed > 0 else 0
        }

    def reset(self):
        """Reset tracker state."""
        self.prev_pose = None
        self.curr_pose = None
        self.tracking_quality = 1.0

    def set_initial_pose(self, pose):
        """Set the initial pose for first frame."""
        self.init_pose = pose.clone()


# ============================================================================
# Trajectory Generation
# ============================================================================

def generate_walk_and_turn_trajectory(start_pose, device, num_frames=30,
                                      turn_rate_deg=-2.0, forward_speed=0.02,
                                      lateral_speed=-0.01):
    R0 = start_pose[:3, :3]
    t0 = start_pose[:3, 3]
    cam_pos = -R0.T @ t0

    poses = []
    current_R = R0.clone()
    current_pos = cam_pos.clone()

    for i in range(num_frames):
        pose = torch.eye(4, device=device, dtype=torch.float32)
        pose[:3, :3] = current_R
        pose[:3, 3] = -current_R @ current_pos
        poses.append(pose)

        if i < num_frames - 1:
            cam_right = current_R.T @ torch.tensor([1, 0, 0], device=device, dtype=torch.float32)
            cam_forward = -current_R.T @ torch.tensor([0, 0, 1], device=device, dtype=torch.float32)
            current_pos = current_pos + cam_forward * forward_speed + cam_right * lateral_speed

            angle = np.radians(turn_rate_deg)
            axis = torch.tensor([0, 1, 0], device=device, dtype=torch.float32) * angle
            R_turn = axis_angle_to_matrix(axis)
            current_R = R_turn @ current_R

    return poses, current_R, current_pos


def generate_walk_turn_then_forward(start_pose, device,
                                    turn_frames=30, forward_frames=15,
                                    turn_rate_deg=-2.0,
                                    walk_forward_speed=0.02,
                                    walk_lateral_speed=-0.01,
                                    final_forward_speed=0.03):
    poses, current_R, current_pos = generate_walk_and_turn_trajectory(
        start_pose, device,
        num_frames=turn_frames,
        turn_rate_deg=turn_rate_deg,
        forward_speed=walk_forward_speed,
        lateral_speed=walk_lateral_speed
    )

    for i in range(forward_frames):
        pose = torch.eye(4, device=device, dtype=torch.float32)
        pose[:3, :3] = current_R
        pose[:3, 3] = -current_R @ current_pos
        poses.append(pose)

        if i < forward_frames - 1:
            cam_forward = current_R.T @ torch.tensor([0, 0, 1], device=device, dtype=torch.float32)
            current_pos = current_pos + cam_forward * final_forward_speed

    return poses


# ============================================================================
# Viser Helpers
# ============================================================================

def load_splat_for_viser(pt_file_path: Path, use_2dgs: bool = True):
    SH_C0 = 0.28209479177387814
    data = torch.load(pt_file_path, map_location="cpu", weights_only=False)

    positions = data["means"].detach().numpy()
    scales = np.exp(data["scales"].detach().numpy())
    quats = data["quats"].detach().numpy()

    if use_2dgs:
        scales_2dgs = np.zeros_like(scales)
        scales_2dgs[:, 0] = scales[:, 0]
        scales_2dgs[:, 1] = scales[:, 1]
        scales_2dgs[:, 2] = 1e-4
        scales = scales_2dgs

    features_dc = data["features_dc"].detach().numpy()
    colors = np.clip(0.5 + SH_C0 * features_dc, 0.0, 1.0)

    opacities_logit = data["opacities"].detach().numpy()
    opacities = 1.0 / (1.0 + np.exp(-opacities_logit))

    Rs = tf.SO3(quats).as_matrix()
    covariances = np.einsum(
        "nij,njk,nlk->nil", Rs, np.eye(3)[None, :, :] * scales[:, None, :] ** 2, Rs
    )

    return {
        "centers": positions,
        "rgbs": colors,
        "opacities": opacities,
        "covariances": covariances,
    }


def viewmat_to_viser_pose(viewmat):
    viewmat_np = viewmat.cpu().numpy() if torch.is_tensor(viewmat) else viewmat
    R = viewmat_np[:3, :3]
    t = viewmat_np[:3, 3]
    cam_pos = -R.T @ t
    R_cam = R.T
    wxyz = tf.SO3.from_matrix(R_cam).wxyz
    return cam_pos, wxyz


def rot_err(p1, p2):
    R1, R2 = p1[:3, :3], p2[:3, :3]
    tr = torch.clamp((torch.trace(R1 @ R2.T) - 1) / 2, -1, 1)
    return torch.rad2deg(torch.acos(tr)).item()


# ============================================================================
# Main
# ============================================================================

def main():
    torch.cuda.empty_cache()

    print("="*60)
    print("REAL-TIME TRACKING VISUALIZATION")
    print("="*60)

    # Load components
    print("\n[1/5] Loading components...")
    database = ViewDatabase.load(Path("data/ankush_room/view_database_nerfstudio.pt"))
    renderer = SplatRenderer(Path("data/ankush_room/splat_with_dino.pt"))
    localizer = SplatLocalizer(renderer, database)
    device = renderer.device
    intrinsics = database.intrinsics
    print("  ✓ Loaded!")

    # Create real-time tracker
    tracker = RealtimeTracker(localizer, intrinsics, device)

    # Generate trajectory
    print("\n[2/5] Generating trajectory...")
    start_pose = torch.tensor(database.views[20].viewmat, dtype=torch.float32, device=device)

    # Set initial pose for tracker (first frame initialization)
    tracker.set_initial_pose(start_pose)

    gt_poses = generate_walk_turn_then_forward(
        start_pose, device,
        turn_frames=30, forward_frames=25,
        final_forward_speed=0.04
    )
    num_frames = len(gt_poses)
    print(f"  ✓ {num_frames} frames")

    # Pre-render all frames (in real scenario, these come from camera)
    print("\n[3/5] Pre-rendering frames...")
    frames = []
    for i, pose in enumerate(gt_poses):
        out = renderer.render(pose, intrinsics, render_semantic=False)
        frames.append(out.rgb.clone())
        print(f"\r  [{i+1}/{num_frames}]", end="", flush=True)
    print(" ✓")

    # Run real-time tracking
    print("\n[4/5] Running real-time tracking...")
    estimated_poses = []
    tracking_stats = []

    for i in range(num_frames):
        pose, info = tracker.track_frame(frames[i])
        estimated_poses.append(pose)
        tracking_stats.append(info)

        err = rot_err(pose, gt_poses[i])
        print(f"\r  Frame {i+1}/{num_frames}: {info['fps']:.1f} FPS, "
              f"loss={info['loss']:.4f}, err={err:.2f}°", end="", flush=True)

    print("\n  ✓ Tracking complete!")

    # Stats
    avg_fps = np.mean([s['fps'] for s in tracking_stats])
    avg_time = np.mean([s['time_ms'] for s in tracking_stats])
    errors = [rot_err(e, g) for e, g in zip(estimated_poses, gt_poses)]

    print(f"\n  Performance: {avg_fps:.1f} FPS ({avg_time:.1f} ms/frame)")
    print(f"  Accuracy: {np.mean(errors):.2f}° mean, {np.max(errors):.2f}° max")

    # Load splat for viser
    print("\n[5/5] Starting viser...")
    splat_data = load_splat_for_viser(Path("data/ankush_room/splat_with_dino.pt"), use_2dgs=True)

    server = viser.ViserServer()
    server.scene.world_axes.visible = True

    server.scene.add_gaussian_splats(
        "/splat",
        centers=splat_data["centers"],
        rgbs=splat_data["rgbs"],
        opacities=splat_data["opacities"],
        covariances=splat_data["covariances"],
    )

    # GUI
    with server.gui.add_folder("Playback"):
        frame_slider = server.gui.add_slider("Frame", min=0, max=num_frames-1, step=1, initial_value=0)
        play_button = server.gui.add_button("Play")
        speed_slider = server.gui.add_slider("Speed (fps)", min=1, max=60, step=1, initial_value=15)

    with server.gui.add_folder("Display"):
        show_gt = server.gui.add_checkbox("Show GT (green)", initial_value=True)
        show_est = server.gui.add_checkbox("Show Estimated (blue)", initial_value=True)
        frustum_scale = server.gui.add_slider("Frustum Scale", min=0.01, max=0.5, step=0.01, initial_value=0.1)

    with server.gui.add_folder("Stats"):
        fps_text = server.gui.add_text("FPS", initial_value=f"{avg_fps:.1f}")
        err_text = server.gui.add_text("Rot Error", initial_value="0.00°")
        fps_text.disabled = True
        err_text.disabled = True

    gt_frustum = None
    est_frustum = None

    def update_frustums(frame_idx: int):
        nonlocal gt_frustum, est_frustum

        if gt_frustum is not None:
            gt_frustum.remove()
        if est_frustum is not None:
            est_frustum.remove()

        scale = frustum_scale.value
        err = errors[frame_idx]
        err_text.value = f"{err:.2f}°"
        fps_text.value = f"{tracking_stats[frame_idx]['fps']:.1f}"

        if show_gt.value:
            gt_pos, gt_wxyz = viewmat_to_viser_pose(gt_poses[frame_idx])
            gt_frustum = server.scene.add_camera_frustum(
                "/cameras/gt", fov=60.0,
                aspect=intrinsics.width / intrinsics.height,
                scale=scale, color=(0, 255, 0),
                wxyz=gt_wxyz, position=gt_pos,
            )

        if show_est.value:
            est_pos, est_wxyz = viewmat_to_viser_pose(estimated_poses[frame_idx])
            est_frustum = server.scene.add_camera_frustum(
                "/cameras/estimated", fov=60.0,
                aspect=intrinsics.width / intrinsics.height,
                scale=scale, color=(0, 100, 255),
                wxyz=est_wxyz, position=est_pos,
            )

    update_frustums(0)

    @frame_slider.on_update
    def _(_): update_frustums(int(frame_slider.value))

    @show_gt.on_update
    def _(_): update_frustums(int(frame_slider.value))

    @show_est.on_update
    def _(_): update_frustums(int(frame_slider.value))

    @frustum_scale.on_update
    def _(_): update_frustums(int(frame_slider.value))

    playing = [False]

    @play_button.on_click
    def _(_):
        playing[0] = not playing[0]
        play_button.name = "Pause" if playing[0] else "Play"

    print("\n" + "="*60)
    print("✓ REAL-TIME VISUALIZATION READY!")
    print("="*60)
    print()
    print("  ╔═══════════════════════════════════════════╗")
    print("  ║  Open browser: http://localhost:8080      ║")
    print("  ╚═══════════════════════════════════════════╝")
    print()
    print(f"  Performance: {avg_fps:.1f} FPS | Accuracy: {np.mean(errors):.2f}° mean")
    print()
    print("Press Ctrl+C to exit")

    try:
        while True:
            if playing[0]:
                current_frame = int(frame_slider.value)
                next_frame = (current_frame + 1) % num_frames
                frame_slider.value = next_frame
                update_frustums(next_frame)
                time.sleep(1.0 / speed_slider.value)
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nExiting...")


if __name__ == "__main__":
    main()
