#!/usr/bin/env python3
"""Tracking with 6D rotation representation for smooth optimization."""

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
# 6D Rotation Representation (smooth and continuous)
# ============================================================================

def rotation_matrix_to_6d(R):
    """Convert 3x3 rotation matrix to 6D representation.

    Takes first two columns of R.
    """
    return torch.cat([R[:, 0], R[:, 1]], dim=0)  # (6,)


def rotation_6d_to_matrix(r6d):
    """Convert 6D rotation to 3x3 matrix via Gram-Schmidt orthogonalization.

    This is continuous and smooth everywhere.
    """
    a1 = r6d[:3]
    a2 = r6d[3:6]

    # Gram-Schmidt orthogonalization
    b1 = F.normalize(a1, dim=0)
    b2 = a2 - (b1 @ a2) * b1
    b2 = F.normalize(b2, dim=0)
    b3 = torch.cross(b1, b2)

    return torch.stack([b1, b2, b3], dim=1)  # (3, 3)


def pose_to_params_6d(pose):
    """Convert 4x4 pose to 6D rotation + translation (9 params)."""
    R = pose[:3, :3]
    t = pose[:3, 3]
    r6d = rotation_matrix_to_6d(R)
    return r6d, t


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

        # RGB loss
        rgb_loss = F.l1_loss(out.rgb, query_rgb)

        # Depth loss (only where valid)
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


def visualize_results(frames, depths, estimated_poses, gt_poses, renderer, intrinsics,
                      errors, output_path):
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
        axes[row, 1].set_title(f'Estimated (err={errors[idx]:.1f}°)')
        axes[row, 1].axis('off')

        diff = torch.abs(est_out.rgb - frames[idx]).mean(dim=-1).cpu().numpy()
        axes[row, 2].imshow(diff, cmap='hot', vmin=0, vmax=0.3)
        axes[row, 2].set_title('RGB Diff')
        axes[row, 2].axis('off')

        depth_diff = torch.abs(est_out.depth - depths[idx]).cpu().numpy()
        axes[row, 3].imshow(depth_diff, cmap='hot', vmin=0, vmax=0.5)
        axes[row, 3].set_title('Depth Diff')
        axes[row, 3].axis('off')

    plt.suptitle(f'6D Rotation Tracking - Mean: {np.mean(errors):.2f}°, Max: {np.max(errors):.2f}°',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    # Error plot
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(errors, 'b-o', linewidth=2, markersize=4)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Rotation Error (deg)')
    ax.set_title('Tracking Error Over Time (6D Rotation)')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=np.mean(errors), color='r', linestyle='--', label=f'Mean: {np.mean(errors):.2f}°')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path.with_name(output_path.stem + '_error.png'), dpi=150)
    plt.close()


def main():
    torch.cuda.empty_cache()

    print("Loading...")
    database = ViewDatabase.load(Path("data/ankush_room/view_database_nerfstudio.pt"))
    renderer = SplatRenderer(Path("data/ankush_room/splat_with_dino.pt"))
    localizer = SplatLocalizer(renderer, database)
    device = renderer.device
    intrinsics = database.intrinsics

    print("\n=== 6D Rotation Tracking ===")
    print("RGB (0.7) + Depth (0.3) loss")
    print("1 deg/frame rotation, 20 frames")
    print("Constant velocity motion model")

    # Generate rotation trajectory
    start_pose = torch.tensor(database.views[15].viewmat, dtype=torch.float32, device=device)
    R0, t0 = start_pose[:3, :3], start_pose[:3, 3]
    cam_pos = -R0.T @ t0

    frames, depths, gt_poses = [], [], []
    num_frames = 20

    print("\nGenerating trajectory...")
    for i in range(num_frames):
        ang = np.radians(i)  # 1 deg per frame
        axis = torch.tensor([0, 0, 1], device=device, dtype=torch.float32) * ang
        R_d = axis_angle_to_matrix(axis)
        R_new = R_d @ R0
        t_new = -R_new @ cam_pos

        pose = torch.eye(4, device=device, dtype=torch.float32)
        pose[:3, :3], pose[:3, 3] = R_new, t_new
        gt_poses.append(pose)

        out = renderer.render(pose, intrinsics, render_semantic=False)
        frames.append(out.rgb.clone())
        depths.append(out.depth.clone())

    print(f"Generated {num_frames} frames")

    # Track
    print("\nTracking...")
    estimated_poses = []

    for i in range(num_frames):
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

        init_err = rot_err(init_pose, gt_poses[i])

        final, history = optimize_pose_6d(
            localizer, frame, depth, init_pose, intrinsics,
            iterations=iters, lr=lr, rgb_weight=0.7, depth_weight=0.3
        )

        estimated_poses.append(final)
        final_err = rot_err(final, gt_poses[i])
        h = history[-1]

        print(f"  Frame {i:2d}: init={init_err:.2f}° -> final={final_err:.2f}° "
              f"(rgb={h['rgb']:.4f}, depth={h['depth']:.4f})")

    # Results
    errors = [rot_err(e, g) for e, g in zip(estimated_poses, gt_poses)]

    print(f"\n=== RESULTS ===")
    print(f"Mean rot error: {np.mean(errors):.2f}°")
    print(f"Max rot error: {np.max(errors):.2f}°")

    # Visualization
    print("\nGenerating visualization...")
    visualize_results(
        frames, depths, estimated_poses, gt_poses, renderer, intrinsics,
        errors, Path("tracking_6d_rotation.png")
    )


if __name__ == "__main__":
    main()
