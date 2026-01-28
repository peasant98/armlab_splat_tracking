"""Splat localization module.

Provides the SplatLocalizer class for visual localization against a Gaussian splat.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage

from .camera_utils import (
    CameraIntrinsics,
    pose_to_params,
    params_to_pose,
)
from .database import ViewDatabase, QueryResult
from .dino_utils import DINOv3Extractor, compute_feature_similarity
from .renderer import SplatRenderer, RenderOutput


@dataclass
class LocalizationResult:
    """Result from localization."""

    pose: torch.Tensor  # (4, 4) estimated w2c pose
    confidence: float  # Combined similarity score [0, 1]
    best_match_image: str  # Path to best matching training image
    best_match_pose: torch.Tensor  # Pose of best match (coarse init)
    coarse_candidates: List[QueryResult] = field(default_factory=list)
    optimization_history: List[float] = field(default_factory=list)


class SplatLocalizer:
    """Visual localization against a Gaussian splat.

    Supports:
    - Coarse localization via image retrieval from training views
    - Fine localization via differentiable pose optimization
    """

    def __init__(
        self,
        renderer: SplatRenderer,
        database: ViewDatabase,
        dino_extractor: Optional[DINOv3Extractor] = None,
        device: str = "cuda",
    ):
        """Initialize the localizer.

        Args:
            renderer: SplatRenderer for rendering
            database: ViewDatabase with training views
            dino_extractor: Optional DINO feature extractor
            device: Device for computation
        """
        self.renderer = renderer
        self.database = database
        self.dino_extractor = dino_extractor or database.dino_extractor
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Default optimization parameters
        self.fine_iterations = 200
        self.fine_lr = 0.01
        self.rgb_weight = 0.3
        self.semantic_weight = 0.7

    def localize(
        self,
        query_image: np.ndarray,
        intrinsics: Optional[CameraIntrinsics] = None,
        use_coarse: bool = True,
        use_fine: bool = True,
        coarse_k: int = 5,
        fine_iterations: Optional[int] = None,
        verbose: bool = True,
    ) -> LocalizationResult:
        """Localize a query image against the splat.

        Args:
            query_image: (H, W, 3) RGB query image
            intrinsics: Camera intrinsics (uses database intrinsics if None)
            use_coarse: Whether to use coarse localization
            use_fine: Whether to use fine optimization
            coarse_k: Number of coarse candidates to retrieve
            fine_iterations: Number of fine optimization iterations
            verbose: Print progress information

        Returns:
            LocalizationResult with estimated pose and confidence
        """
        if intrinsics is None:
            intrinsics = self.database.intrinsics
            if intrinsics is None:
                raise ValueError("No intrinsics provided and database has none")

        # Ensure proper image format
        if query_image.dtype != np.uint8:
            query_image = (query_image * 255).clip(0, 255).astype(np.uint8)

        # Coarse localization
        coarse_candidates = []
        initial_pose = None
        best_match_image = ""
        confidence = 0.0

        if use_coarse:
            if verbose:
                print("Running coarse localization...")
            coarse_candidates = self.coarse_localize(query_image, k=coarse_k)

            if coarse_candidates:
                best = coarse_candidates[0]
                initial_pose = torch.tensor(
                    best.viewmat, dtype=torch.float32, device=self.device
                )
                best_match_image = best.image_path
                confidence = best.score
                if verbose:
                    print(f"  Best match: {best_match_image}")
                    print(f"  Score: {confidence:.4f} (RGB: {best.rgb_score:.3f}, "
                          f"SSIM: {best.ssim_score:.3f}, DINO: {best.dino_score:.3f})")
        else:
            # No coarse, need an initial pose
            # Use center view as default
            center = self.renderer.get_center()
            distance = self.renderer.get_extent() * 2.5
            camera_pos = center + np.array([0, -distance, distance * 0.3])
            from .camera_utils import look_at_matrix
            initial_pose = torch.tensor(
                look_at_matrix(camera_pos, center),
                dtype=torch.float32,
                device=self.device,
            )

        if initial_pose is None:
            raise RuntimeError("Could not determine initial pose")

        best_match_pose = initial_pose.clone()

        # Fine localization
        optimization_history = []
        final_pose = initial_pose

        if use_fine:
            if verbose:
                print("Running fine localization...")

            iterations = fine_iterations or self.fine_iterations
            final_pose, optimization_history = self.fine_localize(
                query_image,
                initial_pose,
                intrinsics,
                iterations=iterations,
                verbose=verbose,
            )

            # Update confidence based on final loss
            if optimization_history:
                final_loss = optimization_history[-1]
                # Convert loss to confidence (lower is better)
                confidence = max(0.0, 1.0 - final_loss)

        return LocalizationResult(
            pose=final_pose,
            confidence=confidence,
            best_match_image=best_match_image,
            best_match_pose=best_match_pose,
            coarse_candidates=coarse_candidates,
            optimization_history=optimization_history,
        )

    def coarse_localize(
        self,
        query_image: np.ndarray,
        k: int = 5,
    ) -> List[QueryResult]:
        """Perform coarse localization via image retrieval.

        Args:
            query_image: (H, W, 3) RGB query image
            k: Number of candidates to return

        Returns:
            List of top-k QueryResult with poses and scores
        """
        return self.database.query_nearest(query_image, k=k)

    def fine_localize(
        self,
        query_image: np.ndarray,
        initial_pose: torch.Tensor,
        intrinsics: CameraIntrinsics,
        iterations: int = 200,
        lr: float = 0.01,
        verbose: bool = True,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Perform fine localization via differentiable pose optimization.

        Args:
            query_image: (H, W, 3) RGB query image, uint8
            initial_pose: (4, 4) initial w2c pose
            intrinsics: Camera intrinsics
            iterations: Number of optimization iterations
            lr: Learning rate
            verbose: Print progress

        Returns:
            Tuple of (optimized_pose, loss_history)
        """
        # Convert query image to tensor
        if query_image.dtype == np.uint8:
            query_tensor = torch.from_numpy(query_image).float() / 255.0
        else:
            query_tensor = torch.from_numpy(query_image).float()
        query_tensor = query_tensor.to(self.device)

        # Extract query DINO features if available
        query_semantic = None
        if self.renderer.has_semantic and self.dino_extractor is not None:
            query_features, _ = self.dino_extractor.extract_features(query_image)
            # Resize to render resolution
            query_semantic = torch.from_numpy(query_features).float().to(self.device)
            # Interpolate to image size
            query_semantic = query_semantic.permute(2, 0, 1).unsqueeze(0)  # (1, D, h, w)
            query_semantic = F.interpolate(
                query_semantic,
                size=(intrinsics.height, intrinsics.width),
                mode="bilinear",
                align_corners=False,
            )
            query_semantic = query_semantic.squeeze(0).permute(1, 2, 0)  # (H, W, D)

        # Parameterize pose for optimization
        axis_angle, translation = pose_to_params(initial_pose)
        axis_angle = axis_angle.clone().requires_grad_(True)
        translation = translation.clone().requires_grad_(True)

        optimizer = torch.optim.Adam([axis_angle, translation], lr=lr)

        loss_history = []

        for i in range(iterations):
            optimizer.zero_grad()

            # Build pose from parameters
            pose = params_to_pose(axis_angle, translation)

            # Render at current pose
            render_output = self._render_differentiable(pose, intrinsics)

            # Compute loss
            loss = self._compute_localization_loss(
                render_output, query_tensor, query_semantic
            )

            loss.backward()
            optimizer.step()

            loss_val = loss.item()
            loss_history.append(loss_val)

            if verbose and (i + 1) % 50 == 0:
                print(f"  Iteration {i + 1}/{iterations}: loss = {loss_val:.6f}")

        # Build final pose
        with torch.no_grad():
            final_pose = params_to_pose(axis_angle, translation)

        return final_pose, loss_history

    def _render_differentiable(
        self,
        viewmat: torch.Tensor,
        intrinsics: CameraIntrinsics,
    ) -> RenderOutput:
        """Render splat with gradients enabled.

        This is a simplified version that supports gradient flow.
        """
        from gsplat import rasterization

        # Prepare data with gradients
        means = self.renderer.means
        quats = F.normalize(self.renderer.quats, dim=-1)
        scales = torch.exp(self.renderer.scales)
        opacities = torch.sigmoid(self.renderer.opacities.squeeze(-1))
        colors = self.renderer.colors

        K = intrinsics.to_matrix().to(self.device)
        viewmat_batch = viewmat.unsqueeze(0)
        K_batch = K.unsqueeze(0)

        renders, alphas, meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat_batch,
            Ks=K_batch,
            width=intrinsics.width,
            height=intrinsics.height,
            render_mode="RGB+ED",
            packed=False,
        )

        rgb = renders[0, :, :, :3]
        depth = renders[0, :, :, 3]
        alpha = alphas[0, :, :, 0]

        # For semantic, we need a non-gradient version for now
        semantic = None
        if self.renderer.has_semantic:
            with torch.no_grad():
                semantic = self.renderer._render_semantic(
                    viewmat_batch,
                    K_batch,
                    quats,
                    scales,
                    opacities,
                    intrinsics.width,
                    intrinsics.height,
                )

        return RenderOutput(
            rgb=rgb,
            depth=depth,
            alpha=alpha,
            semantic=semantic,
            viewmat=viewmat,
        )

    def _compute_localization_loss(
        self,
        render_output: RenderOutput,
        query_rgb: torch.Tensor,
        query_semantic: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute localization loss.

        Loss = rgb_weight * L1(rgb) + semantic_weight * (1 - cosine_sim)

        Args:
            render_output: Rendered output
            query_rgb: (H, W, 3) query RGB in [0, 1]
            query_semantic: Optional (H, W, D) query semantic features

        Returns:
            Scalar loss tensor
        """
        rendered_rgb = render_output.rgb

        # Resize if dimensions don't match
        if rendered_rgb.shape[:2] != query_rgb.shape[:2]:
            rendered_rgb = F.interpolate(
                rendered_rgb.permute(2, 0, 1).unsqueeze(0),
                size=query_rgb.shape[:2],
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).permute(1, 2, 0)

        # RGB L1 loss
        rgb_loss = F.l1_loss(rendered_rgb, query_rgb)

        # Semantic cosine similarity loss
        semantic_loss = torch.tensor(0.0, device=self.device)
        if query_semantic is not None and render_output.semantic is not None:
            rendered_sem = render_output.semantic

            # Resize if needed
            if rendered_sem.shape[:2] != query_semantic.shape[:2]:
                rendered_sem = F.interpolate(
                    rendered_sem.permute(2, 0, 1).unsqueeze(0),
                    size=query_semantic.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).permute(1, 2, 0)

            # Normalize features
            rendered_sem_norm = F.normalize(rendered_sem, p=2, dim=-1)
            query_sem_norm = F.normalize(query_semantic, p=2, dim=-1)

            # Cosine similarity (mean over spatial dimensions)
            cos_sim = (rendered_sem_norm * query_sem_norm).sum(dim=-1).mean()

            # Convert to loss (1 - similarity)
            semantic_loss = 1.0 - cos_sim

        total_loss = self.rgb_weight * rgb_loss + self.semantic_weight * semantic_loss

        return total_loss

    def evaluate_pose(
        self,
        pose: torch.Tensor,
        query_image: np.ndarray,
        intrinsics: Optional[CameraIntrinsics] = None,
    ) -> Tuple[float, RenderOutput]:
        """Evaluate how well a pose matches a query image.

        Args:
            pose: (4, 4) w2c pose to evaluate
            query_image: (H, W, 3) RGB query image
            intrinsics: Camera intrinsics

        Returns:
            Tuple of (similarity_score, render_output)
        """
        if intrinsics is None:
            intrinsics = self.database.intrinsics

        # Render at pose
        render_output = self.renderer.render(pose, intrinsics)

        # Compute similarity
        rendered_rgb = render_output.rgb.cpu().numpy()
        if rendered_rgb.max() <= 1.0:
            rendered_rgb = (rendered_rgb * 255).astype(np.uint8)

        if query_image.dtype != np.uint8:
            query_image = (query_image * 255).clip(0, 255).astype(np.uint8)

        # Use database similarity computation
        rgb_sim = self.database._compute_rgb_similarity(rendered_rgb, query_image)
        ssim_sim = self.database._compute_ssim(rendered_rgb, query_image)

        dino_sim = 0.5
        if self.dino_extractor is not None:
            query_features, _ = self.dino_extractor.extract_features(query_image)
            rendered_features, _ = self.dino_extractor.extract_features(rendered_rgb)
            dino_sim = compute_feature_similarity(query_features, rendered_features)

        combined_score = (
            self.database.rgb_weight * rgb_sim
            + self.database.ssim_weight * ssim_sim
            + self.database.dino_weight * dino_sim
        )

        return combined_score, render_output


def localize_image(
    splat_path: Path,
    database_path: Path,
    query_image_path: Path,
    output_path: Optional[Path] = None,
    use_fine: bool = True,
) -> LocalizationResult:
    """Convenience function to localize a single image.

    Args:
        splat_path: Path to splat .pt file
        database_path: Path to database .pt file
        query_image_path: Path to query image
        output_path: Optional path to save visualization
        use_fine: Whether to use fine optimization

    Returns:
        LocalizationResult
    """
    # Load components
    renderer = SplatRenderer(splat_path)
    database = ViewDatabase.load(database_path, renderer=renderer)
    localizer = SplatLocalizer(renderer, database)

    # Load query image
    query_image = np.array(PILImage.open(query_image_path).convert("RGB"))

    # Localize
    result = localizer.localize(query_image, use_fine=use_fine)

    # Optionally save visualization
    if output_path is not None:
        import matplotlib.pyplot as plt

        # Render at estimated pose
        render_output = renderer.render(result.pose, database.intrinsics)
        rendered_rgb = render_output.rgb.cpu().numpy()

        # Load best match
        if database.dataset_dir and result.best_match_image:
            match_path = database.dataset_dir / result.best_match_image
            if match_path.exists():
                best_match = np.array(PILImage.open(match_path).convert("RGB"))
            else:
                best_match = np.zeros_like(query_image)
        else:
            best_match = np.zeros_like(query_image)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(query_image)
        axes[0].set_title("Query Image")
        axes[0].axis("off")

        axes[1].imshow(best_match)
        axes[1].set_title(f"Best Match\nScore: {result.confidence:.3f}")
        axes[1].axis("off")

        axes[2].imshow(rendered_rgb)
        axes[2].set_title("Rendered at Estimated Pose")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    return result
