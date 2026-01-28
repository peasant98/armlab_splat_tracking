#!/usr/bin/env python3
"""Tracking test: Walking through room while turning right."""

import torch
import torch.nn.functional as F
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from sequential_tracker import axis_angle_to_matrix
from splat_localization.database import ViewDatabase
from splat_localization.localizer import SplatLocalizer
from splat_localization.renderer import SplatRenderer


# ============================================================================
# 6D Rotation Representation
# ============================================================================

def rotation_matrix_to_6d(R):
    """Convert 3x3 rotation matrix to 6D representation."""
    return torch.cat([R[:, 0], R[:, 1]], dim=0)


def rotation_6d_to_matrix(r6d):
    """Convert 6D rotation to 3x3 matrix via Gram-Schmidt."""
    a1, a2 = r6d[:3], r6d[3:6]
    b1 = F.normalize(a1, dim=0)
    b2 = a2 - (b1 @ a2) * b1
    b2 = F.normalize(b2, dim=0)
    b3 = torch.linalg.cross(b1, b2)
    return torch.stack([b1, b2, b3], dim=1)


def pose_to_params_6d(pose):
    """Convert 4x4 pose to 6D rotation + translation."""
    return rotation_matrix_to_6d(pose[:3, :3]), pose[:3, 3]


def params_to_pose_6d(r6d, translation):
    """Convert 6D rotation + translation to 4x4 pose."""
    R = rotation_6d_to_matrix(r6d)
    pose = torch.eye(4, device=r6d.device, dtype=r6d.dtype)
    pose[:3, :3] = R
    pose[:3, 3] = translation
    return pose


# ============================================================================
# Tracking functions
# ============================================================================

def rot_err(p1, p2):
    """Compute rotation error in degrees."""
    R1, R2 = p1[:3, :3], p2[:3, :3]
    tr = torch.clamp((torch.trace(R1 @ R2.T) - 1) / 2, -1, 1)
    return torch.rad2deg(torch.acos(tr)).item()


def trans_err(p1, p2):
    """Compute translation error."""
    t1, t2 = p1[:3, 3], p2[:3, 3]
    return torch.norm(t1 - t2).item()


def apply_motion_model(pose_prev, pose_curr):
    """Predict next pose using constant velocity."""
    delta = torch.linalg.inv(pose_prev) @ pose_curr
    return pose_curr @ delta


def optimize_pose_6d(localizer, query_rgb, query_depth, init_pose, intrinsics,
                     iterations=100, lr=0.01, rgb_weight=0.7, depth_weight=0.3):
    """Optimize pose using 6D rotation representation."""
    device = init_pose.device

    r6d, trans = pose_to_params_6d(init_pose)
    r6d = r6d.clone().requires_grad_(True)
    trans = trans.clone().requires_grad_(True)

    opt = torch.optim.Adam([
        {'params': r6d, 'lr': lr},
        {'params': trans, 'lr': lr}
    ])

    history = []
    for i in range(iterations):
        opt.zero_grad()

        pose = params_to_pose_6d(r6d, trans)
        out = localizer._render_differentiable(pose, intrinsics)

        rgb_loss = F.l1_loss(out.rgb, query_rgb)

        valid = (query_depth > 0) & (out.depth > 0)
        if valid.sum() > 100:
            depth_loss = F.l1_loss(out.depth[valid], query_depth[valid])
        else:
            depth_loss = torch.tensor(0.0, device=device)

        loss = rgb_weight * rgb_loss + depth_weight * depth_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_([r6d, trans], max_norm=0.5)
        opt.step()

        history.append({
            "rgb": rgb_loss.item(),
            "depth": depth_loss.item(),
            "total": loss.item()
        })

    with torch.no_grad():
        final = params_to_pose_6d(r6d, trans)

    return final, history


def generate_walk_and_turn_trajectory(start_pose, device, num_frames=30,
                                      turn_rate_deg=2.0, forward_speed=0.02,
                                      lateral_speed=0.01):
    """Generate trajectory: walking forward while turning right.

    Args:
        start_pose: Initial 4x4 camera pose (view matrix)
        num_frames: Number of frames
        turn_rate_deg: Degrees to turn per frame (positive = right)
        forward_speed: Forward movement per frame (in world units)
        lateral_speed: Lateral movement per frame (slight drift right)

    Returns:
        List of 4x4 poses
    """
    R0 = start_pose[:3, :3]
    t0 = start_pose[:3, 3]

    # Camera position in world coordinates
    cam_pos = -R0.T @ t0

    poses = []
    current_R = R0.clone()
    current_pos = cam_pos.clone()

    for i in range(num_frames):
        # Create pose from current state
        pose = torch.eye(4, device=device, dtype=torch.float32)
        pose[:3, :3] = current_R
        pose[:3, 3] = -current_R @ current_pos  # Convert world pos to view translation
        poses.append(pose)

        if i < num_frames - 1:
            # Get camera directions in world space
            # For a view matrix R, camera right is R^T @ [1,0,0], forward is -R^T @ [0,0,1]
            cam_right = current_R.T @ torch.tensor([1, 0, 0], device=device, dtype=torch.float32)
            cam_forward = -current_R.T @ torch.tensor([0, 0, 1], device=device, dtype=torch.float32)

            # Move forward and slightly right
            current_pos = current_pos + cam_forward * forward_speed + cam_right * lateral_speed

            # Turn right (rotate around world Y axis for horizontal turn)
            angle = np.radians(turn_rate_deg)
            # Rotation around Y axis (up)
            axis = torch.tensor([0, 1, 0], device=device, dtype=torch.float32) * angle
            R_turn = axis_angle_to_matrix(axis)

            # Apply turn to camera orientation
            # For view matrix: new_R = R_turn @ current_R rotates the view
            current_R = R_turn @ current_R

    return poses


def visualize_trajectory(poses, renderer, intrinsics, output_path):
    """Visualize the trajectory by rendering key frames."""
    n = min(8, len(poses))
    indices = np.linspace(0, len(poses)-1, n, dtype=int)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, idx in enumerate(indices):
        with torch.no_grad():
            out = renderer.render(poses[idx], intrinsics, render_semantic=False)

        axes[i].imshow(out.rgb.cpu().numpy())
        axes[i].set_title(f'Frame {idx}')
        axes[i].axis('off')

    plt.suptitle('Walk and Turn Trajectory', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved trajectory preview: {output_path}")
    plt.close()


def visualize_tracking_results(frames, depths, estimated_poses, gt_poses,
                                renderer, intrinsics, rot_errors, trans_errors,
                                output_path):
    """Visualize tracking results."""
    n = min(8, len(frames))
    indices = np.linspace(0, len(frames)-1, n, dtype=int)

    fig, axes = plt.subplots(n, 4, figsize=(16, 3*n))

    for row, idx in enumerate(indices):
        est_pose = estimated_poses[idx]

        with torch.no_grad():
            est_out = renderer.render(est_pose, intrinsics, render_semantic=False)

        axes[row, 0].imshow(frames[idx].cpu().numpy())
        axes[row, 0].set_title(f'Frame {idx}: Query')
        axes[row, 0].axis('off')

        axes[row, 1].imshow(est_out.rgb.cpu().numpy())
        axes[row, 1].set_title(f'Est (rot={rot_errors[idx]:.1f}°, t={trans_errors[idx]:.3f})')
        axes[row, 1].axis('off')

        diff = torch.abs(est_out.rgb - frames[idx]).mean(dim=-1).cpu().numpy()
        axes[row, 2].imshow(diff, cmap='hot', vmin=0, vmax=0.3)
        axes[row, 2].set_title('RGB Diff')
        axes[row, 2].axis('off')

        depth_diff = torch.abs(est_out.depth - depths[idx]).cpu().numpy()
        axes[row, 3].imshow(depth_diff, cmap='hot', vmin=0, vmax=0.5)
        axes[row, 3].set_title('Depth Diff')
        axes[row, 3].axis('off')

    plt.suptitle(f'Walk & Turn Tracking - Rot: {np.mean(rot_errors):.2f}° (max {np.max(rot_errors):.2f}°), '
                 f'Trans: {np.mean(trans_errors):.3f} (max {np.max(trans_errors):.3f})',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    # Error plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    ax1.plot(rot_errors, 'b-o', linewidth=2, markersize=4)
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Rotation Error (deg)')
    ax1.set_title('Rotation Error Over Time')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=np.mean(rot_errors), color='r', linestyle='--',
                label=f'Mean: {np.mean(rot_errors):.2f}°')
    ax1.legend()

    ax2.plot(trans_errors, 'g-o', linewidth=2, markersize=4)
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Translation Error')
    ax2.set_title('Translation Error Over Time')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=np.mean(trans_errors), color='r', linestyle='--',
                label=f'Mean: {np.mean(trans_errors):.3f}')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path.with_name(output_path.stem + '_errors.png'), dpi=150)
    plt.close()


def main():
    torch.cuda.empty_cache()

    print("Loading...")
    database = ViewDatabase.load(Path("data/ankush_room/view_database_nerfstudio.pt"))
    renderer = SplatRenderer(Path("data/ankush_room/splat_with_dino.pt"))
    localizer = SplatLocalizer(renderer, database)
    device = renderer.device
    intrinsics = database.intrinsics

    print("\n=== Walk and Turn Trajectory ===")
    print("Walking forward while turning LEFT")
    print("2°/frame turn, 0.02 forward per frame")
    print("30 frames total (60° turn)")

    # Get starting pose
    start_pose = torch.tensor(database.views[20].viewmat, dtype=torch.float32, device=device)

    # Generate trajectory
    print("\nGenerating trajectory...")
    gt_poses = generate_walk_and_turn_trajectory(
        start_pose, device,
        num_frames=30,
        turn_rate_deg=-2.0,  # Negative = turn left
        forward_speed=0.02,
        lateral_speed=-0.01  # Drift left
    )

    # Preview trajectory
    visualize_trajectory(gt_poses, renderer, intrinsics, Path("walk_turn_trajectory_preview.png"))

    # Render frames
    print("\nRendering frames...")
    frames, depths = [], []
    for i, pose in enumerate(gt_poses):
        out = renderer.render(pose, intrinsics, render_semantic=False)
        frames.append(out.rgb.clone())
        depths.append(out.depth.clone())
        if i % 10 == 0:
            print(f"  Frame {i}: rendered")

    print(f"Generated {len(frames)} frames")

    # Track
    print("\nTracking...")
    estimated_poses = []

    for i in range(len(frames)):
        frame = frames[i]
        depth = depths[i]

        if i == 0:
            # Coarse init
            frame_np = (frame.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            coarse = localizer.coarse_localize(frame_np, k=1)
            init_pose = torch.tensor(coarse[0].viewmat, dtype=torch.float32, device=device)
            iters, lr = 150, 0.01
        elif i == 1:
            init_pose = estimated_poses[0].clone()
            iters, lr = 120, 0.01
        else:
            # Motion model prediction
            init_pose = apply_motion_model(estimated_poses[i-2], estimated_poses[i-1])
            iters, lr = 100, 0.008

        init_rot_err = rot_err(init_pose, gt_poses[i])
        init_trans_err = trans_err(init_pose, gt_poses[i])

        final, history = optimize_pose_6d(
            localizer, frame, depth, init_pose, intrinsics,
            iterations=iters, lr=lr, rgb_weight=0.7, depth_weight=0.3
        )

        estimated_poses.append(final)
        final_rot_err = rot_err(final, gt_poses[i])
        final_trans_err = trans_err(final, gt_poses[i])
        h = history[-1]

        print(f"  Frame {i:2d}: rot {init_rot_err:.2f}°->{final_rot_err:.2f}°, "
              f"trans {init_trans_err:.3f}->{final_trans_err:.3f} "
              f"(rgb={h['rgb']:.4f}, depth={h['depth']:.4f})")

    # Results
    rot_errors = [rot_err(e, g) for e, g in zip(estimated_poses, gt_poses)]
    trans_errors = [trans_err(e, g) for e, g in zip(estimated_poses, gt_poses)]

    print(f"\n=== RESULTS ===")
    print(f"Rotation:    mean={np.mean(rot_errors):.2f}°, max={np.max(rot_errors):.2f}°")
    print(f"Translation: mean={np.mean(trans_errors):.4f}, max={np.max(trans_errors):.4f}")

    # Visualization
    print("\nGenerating visualization...")
    visualize_tracking_results(
        frames, depths, estimated_poses, gt_poses, renderer, intrinsics,
        rot_errors, trans_errors, Path("tracking_walk_turn.png")
    )


if __name__ == "__main__":
    main()
