#!/usr/bin/env python3
"""Viser visualization of tracking: splat + animated GT and estimated camera poses."""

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
# 6D Rotation Tracking (copy from test file)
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

def apply_motion_model(pose_prev, pose_curr):
    delta = torch.linalg.inv(pose_prev) @ pose_curr
    return pose_curr @ delta

def optimize_pose_6d(localizer, query_rgb, query_depth, init_pose, intrinsics,
                     iterations=100, lr=0.01, rgb_weight=0.7, depth_weight=0.3):
    device = init_pose.device
    r6d, trans = pose_to_params_6d(init_pose)
    r6d = r6d.clone().requires_grad_(True)
    trans = trans.clone().requires_grad_(True)
    opt = torch.optim.Adam([{'params': r6d, 'lr': lr}, {'params': trans, 'lr': lr}])

    for i in range(iterations):
        opt.zero_grad()
        pose = params_to_pose_6d(r6d, trans)
        out = localizer._render_differentiable(pose, intrinsics)
        rgb_loss = F.l1_loss(out.rgb, query_rgb)
        valid = (query_depth > 0) & (out.depth > 0)
        depth_loss = F.l1_loss(out.depth[valid], query_depth[valid]) if valid.sum() > 100 else torch.tensor(0.0, device=device)
        loss = rgb_weight * rgb_loss + depth_weight * depth_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([r6d, trans], max_norm=0.5)
        opt.step()

    with torch.no_grad():
        final = params_to_pose_6d(r6d, trans)
    return final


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
    """Generate trajectory: walk and turn, then move forward in camera direction."""

    # Phase 1: Walk and turn
    poses, current_R, current_pos = generate_walk_and_turn_trajectory(
        start_pose, device,
        num_frames=turn_frames,
        turn_rate_deg=turn_rate_deg,
        forward_speed=walk_forward_speed,
        lateral_speed=walk_lateral_speed
    )

    # Phase 2: Move forward in camera direction (no rotation)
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
# Splat Loading for Viser
# ============================================================================

def load_splat_for_viser(pt_file_path: Path, use_2dgs: bool = True):
    """Load splat in format suitable for viser visualization."""
    SH_C0 = 0.28209479177387814

    data = torch.load(pt_file_path, map_location="cpu", weights_only=False)

    positions = data["means"].detach().numpy()
    scales = np.exp(data["scales"].detach().numpy())
    quats = data["quats"].detach().numpy()  # wxyz format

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
    """Convert 4x4 view matrix to viser camera pose (position, wxyz).

    View matrix: world_to_camera transform
    Viser wants: camera position in world, and camera orientation as wxyz quaternion
    """
    viewmat_np = viewmat.cpu().numpy() if torch.is_tensor(viewmat) else viewmat

    R = viewmat_np[:3, :3]
    t = viewmat_np[:3, 3]

    # Camera position in world coordinates
    cam_pos = -R.T @ t

    # Camera orientation: R is world_to_camera, so R.T is camera_to_world
    # This gives the camera's orientation in world frame
    R_cam = R.T

    # Convert rotation matrix to quaternion (wxyz)
    wxyz = tf.SO3.from_matrix(R_cam).wxyz

    return cam_pos, wxyz


def main():
    torch.cuda.empty_cache()

    print("=" * 60)
    print("Tracking Visualization with Viser")
    print("=" * 60)

    # Load components
    print("\n" + "="*50)
    print("LOADING COMPONENTS")
    print("="*50)
    print("  Loading view database...")
    database = ViewDatabase.load(Path("data/ankush_room/view_database_nerfstudio.pt"))
    print("  Loading splat renderer...")
    renderer = SplatRenderer(Path("data/ankush_room/splat_with_dino.pt"))
    print("  Creating localizer...")
    localizer = SplatLocalizer(renderer, database)
    device = renderer.device
    intrinsics = database.intrinsics
    print("  ✓ All components loaded!")

    # Generate trajectory
    print("\n" + "="*50)
    print("GENERATING TRAJECTORY")
    print("="*50)
    start_pose = torch.tensor(database.views[20].viewmat, dtype=torch.float32, device=device)

    gt_poses = generate_walk_turn_then_forward(
        start_pose, device,
        turn_frames=30,
        forward_frames=15,
        turn_rate_deg=-2.0,
        walk_forward_speed=0.02,
        walk_lateral_speed=-0.01,
        final_forward_speed=0.03
    )
    num_frames = len(gt_poses)
    print(f"  Phase 1: Walk + turn (30 frames)")
    print(f"  Phase 2: Forward (15 frames)")
    print(f"  Total: {num_frames} frames")

    # Render frames
    print("\n" + "="*50)
    print("RENDERING FRAMES")
    print("="*50)
    frames, depths = [], []
    for i, pose in enumerate(gt_poses):
        out = renderer.render(pose, intrinsics, render_semantic=False)
        frames.append(out.rgb.clone())
        depths.append(out.depth.clone())

        progress = (i + 1) / num_frames
        bar_len = 30
        filled = int(bar_len * progress)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\r[{bar}] {i+1}/{num_frames} frames rendered", end="", flush=True)
    print()

    # Run tracking
    print("\n" + "="*50)
    print("TRACKING IN PROGRESS")
    print("="*50)
    estimated_poses = []

    for i in range(num_frames):
        if i == 0:
            print(f"\n[{i+1}/{num_frames}] Coarse localizing first frame...")
            frame_np = (frames[i].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            coarse = localizer.coarse_localize(frame_np, k=1)
            init_pose = torch.tensor(coarse[0].viewmat, dtype=torch.float32, device=device)
            iters, lr = 100, 0.01
        elif i == 1:
            init_pose = estimated_poses[0].clone()
            iters, lr = 80, 0.01
        else:
            init_pose = apply_motion_model(estimated_poses[i-2], estimated_poses[i-1])
            iters, lr = 60, 0.008

        final = optimize_pose_6d(localizer, frames[i], depths[i], init_pose, intrinsics,
                                  iterations=iters, lr=lr)
        estimated_poses.append(final)

        # Progress bar style output
        progress = (i + 1) / num_frames
        bar_len = 30
        filled = int(bar_len * progress)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\r[{bar}] {i+1}/{num_frames} frames tracked", end="", flush=True)

    print("\n" + "="*50)
    print("TRACKING COMPLETE!")
    print("="*50)

    print("Tracking complete!")

    # Load splat for viser
    print("\n" + "="*50)
    print("LOADING SPLAT FOR VISER")
    print("="*50)
    splat_data = load_splat_for_viser(Path("data/ankush_room/splat_with_dino.pt"), use_2dgs=True)
    print(f"  Loaded {len(splat_data['centers']):,} Gaussians")

    # Start viser server
    print("\n" + "="*50)
    print("STARTING VISER SERVER")
    print("="*50)
    server = viser.ViserServer()
    server.scene.world_axes.visible = True

    # Add Gaussian splat
    print("  Adding Gaussian splat to scene...")
    server.scene.add_gaussian_splats(
        "/splat",
        centers=splat_data["centers"],
        rgbs=splat_data["rgbs"],
        opacities=splat_data["opacities"],
        covariances=splat_data["covariances"],
    )

    # GUI controls
    with server.gui.add_folder("Playback"):
        frame_slider = server.gui.add_slider(
            "Frame", min=0, max=num_frames-1, step=1, initial_value=0
        )
        play_button = server.gui.add_button("Play")
        speed_slider = server.gui.add_slider(
            "Speed (fps)", min=1, max=30, step=1, initial_value=10
        )

    with server.gui.add_folder("Display"):
        show_gt = server.gui.add_checkbox("Show GT (green)", initial_value=True)
        show_est = server.gui.add_checkbox("Show Estimated (blue)", initial_value=True)
        frustum_scale = server.gui.add_slider(
            "Frustum Scale", min=0.01, max=0.5, step=0.01, initial_value=0.1
        )

    # Camera frustum handles
    gt_frustum = None
    est_frustum = None

    def update_frustums(frame_idx: int):
        nonlocal gt_frustum, est_frustum

        # Remove old frustums
        if gt_frustum is not None:
            gt_frustum.remove()
        if est_frustum is not None:
            est_frustum.remove()

        scale = frustum_scale.value

        # GT camera (green)
        if show_gt.value:
            gt_pos, gt_wxyz = viewmat_to_viser_pose(gt_poses[frame_idx])
            gt_frustum = server.scene.add_camera_frustum(
                "/cameras/gt",
                fov=60.0,
                aspect=intrinsics.width / intrinsics.height,
                scale=scale,
                color=(0, 255, 0),  # Green
                wxyz=gt_wxyz,
                position=gt_pos,
            )

        # Estimated camera (blue)
        if show_est.value:
            est_pos, est_wxyz = viewmat_to_viser_pose(estimated_poses[frame_idx])
            est_frustum = server.scene.add_camera_frustum(
                "/cameras/estimated",
                fov=60.0,
                aspect=intrinsics.width / intrinsics.height,
                scale=scale,
                color=(0, 100, 255),  # Blue
                wxyz=est_wxyz,
                position=est_pos,
            )

    # Initialize
    update_frustums(0)

    # Slider callback
    @frame_slider.on_update
    def _(_):
        update_frustums(int(frame_slider.value))

    @show_gt.on_update
    def _(_):
        update_frustums(int(frame_slider.value))

    @show_est.on_update
    def _(_):
        update_frustums(int(frame_slider.value))

    @frustum_scale.on_update
    def _(_):
        update_frustums(int(frame_slider.value))

    # Play button
    playing = [False]

    @play_button.on_click
    def _(_):
        playing[0] = not playing[0]
        play_button.name = "Pause" if playing[0] else "Play"

    print("\n" + "="*60)
    print("✓ VISUALIZATION READY!")
    print("="*60)
    print()
    print("  ╔═══════════════════════════════════════════╗")
    print("  ║  Open browser: http://localhost:8080      ║")
    print("  ╚═══════════════════════════════════════════╝")
    print()
    print("Controls:")
    print("  • Frame slider  → scrub through trajectory")
    print("  • Play/Pause    → animate the trajectory")
    print("  • Green frustum → Ground Truth pose")
    print("  • Blue frustum  → Estimated (tracked) pose")
    print()
    print("Press Ctrl+C to exit")

    # Main loop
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
