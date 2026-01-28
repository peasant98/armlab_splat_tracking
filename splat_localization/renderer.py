"""Splat rendering module for localization.

Provides the SplatRenderer class that wraps gsplat for differentiable rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .camera_utils import CameraIntrinsics, look_at_matrix


@dataclass
class RenderOutput:
    """Output from splat rendering."""

    rgb: torch.Tensor  # (H, W, 3) RGB image in [0, 1]
    depth: torch.Tensor  # (H, W) depth map
    alpha: torch.Tensor  # (H, W) alpha/opacity map
    semantic: Optional[torch.Tensor]  # (H, W, D) rendered semantic features
    viewmat: torch.Tensor  # (4, 4) world-to-camera matrix used for rendering


def build_dino_decoder(state_dict: dict) -> nn.Sequential:
    """Build the DINO feature decoder network from state dict.

    Architecture (with LayerNorm):
        Linear(gaussian_dim -> 128) -> LayerNorm(128) -> ReLU ->
        Linear(128 -> 256) -> LayerNorm(256) -> ReLU ->
        Linear(256 -> 512) -> LayerNorm(512) -> ReLU ->
        Linear(512 -> full_dim)
    """
    # Infer dimensions from state dict
    in_dim = state_dict["0.weight"].shape[1]  # e.g., 64
    out_dim = state_dict["9.weight"].shape[0]  # e.g., 1024

    decoder = nn.Sequential(
        nn.Linear(in_dim, 128, bias=False),
        nn.LayerNorm(128),
        nn.ReLU(),
        nn.Linear(128, 256, bias=False),
        nn.LayerNorm(256),
        nn.ReLU(),
        nn.Linear(256, 512, bias=False),
        nn.LayerNorm(512),
        nn.ReLU(),
        nn.Linear(512, out_dim, bias=False),
    )
    decoder.load_state_dict(state_dict)
    decoder.eval()
    return decoder


class SplatRenderer:
    """Gaussian splat renderer using gsplat.

    Supports RGB, depth, and semantic feature rendering.
    """

    def __init__(
        self,
        splat_path: Path,
        device: str = "cuda",
        center: bool = False,
    ):
        """Initialize the renderer with a splat file.

        Args:
            splat_path: Path to .pt splat file
            device: Device for rendering ('cuda' or 'cpu')
            center: Whether to center the splat positions
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.splat_path = Path(splat_path)

        # Load splat data
        self._load_splat(center)

    def _load_splat(self, center: bool = False) -> None:
        """Load splat data from .pt file."""
        SH_C0 = 0.28209479177387814

        print(f"Loading splat: {self.splat_path}")
        data = torch.load(self.splat_path, map_location="cpu", weights_only=False)

        # Extract core data
        self.means = data["means"].detach().to(self.device)
        self.scales = data["scales"].detach().to(self.device)  # log space
        self.quats = data["quats"].detach().to(self.device)  # wxyz format
        self.opacities = data["opacities"].detach().to(self.device)  # logit space

        # Convert SH DC coefficients to RGB colors
        features_dc = data["features_dc"].detach()
        self.colors = (0.5 + SH_C0 * features_dc).clamp(0.0, 1.0).to(self.device)

        # Center positions if requested
        if center:
            self.means = self.means - self.means.mean(dim=0, keepdim=True)

        # Load DINO features and decoder if available
        self.dino_feats = None
        self.dino_decoder = None
        self.decoded_dino = None

        if "dino_feats" in data and "nn_state_dict" in data:
            self.dino_feats = data["dino_feats"].detach().to(self.device)
            self.dino_decoder = build_dino_decoder(data["nn_state_dict"])
            self.dino_decoder = self.dino_decoder.to(self.device)

            # Pre-decode DINO features
            with torch.no_grad():
                self.decoded_dino = self.dino_decoder(self.dino_feats)

            print(
                f"  DINO features: {self.dino_feats.shape[1]}D -> {self.decoded_dino.shape[1]}D"
            )

        print(f"  Loaded {len(self.means)} Gaussians")

    @property
    def num_gaussians(self) -> int:
        """Number of Gaussians in the splat."""
        return len(self.means)

    @property
    def has_semantic(self) -> bool:
        """Whether splat has semantic (DINO) features."""
        return self.decoded_dino is not None

    @property
    def semantic_dim(self) -> int:
        """Dimension of semantic features."""
        if self.decoded_dino is not None:
            return self.decoded_dino.shape[1]
        return 0

    def get_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Get axis-aligned bounding box of the splat.

        Returns:
            Tuple of (min_coords, max_coords), each (3,) arrays
        """
        means_np = self.means.cpu().numpy()
        return means_np.min(axis=0), means_np.max(axis=0)

    def get_center(self) -> np.ndarray:
        """Get center of the splat.

        Returns:
            (3,) center position
        """
        return self.means.cpu().numpy().mean(axis=0)

    def get_extent(self) -> float:
        """Get extent (max distance from center) of the splat.

        Returns:
            Maximum distance from center to any Gaussian
        """
        center = self.means.mean(dim=0)
        distances = torch.norm(self.means - center, dim=1)
        return distances.max().item()

    def render(
        self,
        viewmat: torch.Tensor,
        intrinsics: CameraIntrinsics,
        render_semantic: bool = True,
        background: Optional[torch.Tensor] = None,
    ) -> RenderOutput:
        """Render the splat at a given camera pose.

        Args:
            viewmat: (4, 4) world-to-camera transformation matrix
            intrinsics: Camera intrinsic parameters
            render_semantic: Whether to render semantic features
            background: Optional (3,) background color, default white

        Returns:
            RenderOutput with RGB, depth, alpha, and optional semantic features
        """
        from gsplat import rasterization

        # Ensure viewmat is on device
        if not isinstance(viewmat, torch.Tensor):
            viewmat = torch.tensor(viewmat, dtype=torch.float32, device=self.device)
        else:
            viewmat = viewmat.to(self.device)

        # Prepare intrinsics matrix
        K = intrinsics.to_matrix().to(self.device)

        # Normalize quaternions
        quats = F.normalize(self.quats, dim=-1)

        # Convert scales from log space
        scales = torch.exp(self.scales)

        # Convert opacities from logit space
        opacities = torch.sigmoid(self.opacities.squeeze(-1))

        # Prepare for batched rendering
        viewmat_batch = viewmat.unsqueeze(0)  # (1, 4, 4)
        K_batch = K.unsqueeze(0)  # (1, 3, 3)

        width = intrinsics.width
        height = intrinsics.height

        if background is None:
            background = torch.ones(3, device=self.device)

        # Render RGB + depth
        with torch.no_grad():
            renders, alphas, meta = rasterization(
                means=self.means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=self.colors,
                viewmats=viewmat_batch,
                Ks=K_batch,
                width=width,
                height=height,
                render_mode="RGB+ED",
                packed=False,
                backgrounds=background.unsqueeze(0),
            )

        rgb = renders[0, :, :, :3]  # (H, W, 3)
        depth = renders[0, :, :, 3]  # (H, W)
        alpha = alphas[0, :, :, 0]  # (H, W)

        # Render semantic features if available and requested
        semantic = None
        if render_semantic and self.decoded_dino is not None:
            semantic = self._render_semantic(
                viewmat_batch, K_batch, quats, scales, opacities, width, height
            )

        return RenderOutput(
            rgb=rgb.clamp(0, 1),
            depth=depth,
            alpha=alpha,
            semantic=semantic,
            viewmat=viewmat,
        )

    def _render_semantic(
        self,
        viewmat: torch.Tensor,
        K: torch.Tensor,
        quats: torch.Tensor,
        scales: torch.Tensor,
        opacities: torch.Tensor,
        width: int,
        height: int,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        """Render semantic features by chunking through feature dimensions.

        Args:
            viewmat: (1, 4, 4) view matrix batch
            K: (1, 3, 3) intrinsics batch
            quats: (N, 4) normalized quaternions
            scales: (N, 3) scales (not in log space)
            opacities: (N,) opacities (not in logit space)
            width: Image width
            height: Image height
            chunk_size: Number of feature channels to render at once

        Returns:
            (H, W, D) semantic feature map
        """
        from gsplat import rasterization

        feature_dim = self.decoded_dino.shape[1]
        semantic_chunks = []

        # Render in chunks to avoid memory issues
        for i in range(0, feature_dim, chunk_size):
            chunk_end = min(i + chunk_size, feature_dim)
            chunk_features = self.decoded_dino[:, i:chunk_end]

            with torch.no_grad():
                renders, _, _ = rasterization(
                    means=self.means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    colors=chunk_features,
                    viewmats=viewmat,
                    Ks=K,
                    width=width,
                    height=height,
                    render_mode="RGB",  # Just render colors (features)
                    packed=False,
                )

            semantic_chunks.append(renders[0])  # (H, W, chunk_size)

        # Concatenate all chunks
        semantic = torch.cat(semantic_chunks, dim=-1)  # (H, W, D)

        return semantic

    def render_from_look_at(
        self,
        camera_pos: np.ndarray,
        target: np.ndarray,
        intrinsics: CameraIntrinsics,
        render_semantic: bool = True,
    ) -> RenderOutput:
        """Render from a look-at camera configuration.

        Args:
            camera_pos: (3,) camera position in world coordinates
            target: (3,) target point to look at
            intrinsics: Camera intrinsic parameters
            render_semantic: Whether to render semantic features

        Returns:
            RenderOutput with RGB, depth, alpha, and optional semantic features
        """
        viewmat = look_at_matrix(camera_pos, target)
        viewmat_tensor = torch.tensor(viewmat, dtype=torch.float32, device=self.device)
        return self.render(viewmat_tensor, intrinsics, render_semantic)

    def render_from_spherical(
        self,
        elevation_deg: float,
        azimuth_deg: float,
        distance: Optional[float] = None,
        intrinsics: Optional[CameraIntrinsics] = None,
        fov_deg: float = 60.0,
        width: int = 800,
        height: int = 600,
        render_semantic: bool = True,
    ) -> RenderOutput:
        """Render from spherical coordinates around the splat center.

        Args:
            elevation_deg: Camera elevation angle in degrees
            azimuth_deg: Camera azimuth angle in degrees
            distance: Distance from center (auto-computed if None)
            intrinsics: Camera intrinsics (created from fov if None)
            fov_deg: Field of view if intrinsics not provided
            width: Image width if intrinsics not provided
            height: Image height if intrinsics not provided
            render_semantic: Whether to render semantic features

        Returns:
            RenderOutput with RGB, depth, alpha, and optional semantic features
        """
        # Compute camera position from spherical coordinates
        center = self.get_center()
        if distance is None:
            distance = self.get_extent() * 2.5

        elev_rad = np.radians(elevation_deg)
        azim_rad = np.radians(azimuth_deg)

        cam_x = center[0] + distance * np.cos(elev_rad) * np.cos(azim_rad)
        cam_y = center[1] + distance * np.cos(elev_rad) * np.sin(azim_rad)
        cam_z = center[2] + distance * np.sin(elev_rad)
        camera_pos = np.array([cam_x, cam_y, cam_z])

        if intrinsics is None:
            intrinsics = CameraIntrinsics.from_fov(fov_deg, width, height)

        return self.render_from_look_at(
            camera_pos, center, intrinsics, render_semantic
        )

    def to_numpy_dict(self) -> Dict[str, np.ndarray]:
        """Export splat data as numpy dictionary.

        Returns:
            Dictionary with centers, colors, opacities, scales, quats
        """
        return {
            "centers": self.means.cpu().numpy(),
            "colors": self.colors.cpu().numpy(),
            "opacities": torch.sigmoid(self.opacities.squeeze(-1)).cpu().numpy(),
            "scales": torch.exp(self.scales).cpu().numpy(),
            "quats": F.normalize(self.quats, dim=-1).cpu().numpy(),
        }
