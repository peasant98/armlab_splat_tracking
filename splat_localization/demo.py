#!/usr/bin/env python3
"""Demo script for splat localization system.

Usage:
    # Build database from dataset (one-time)
    python -m splat_localization.demo build \
        --splat outputs/ankush_room/dig/splat.pt \
        --dataset /home/arm-beast/Downloads/ankush_room \
        --output ankush_room_views.pt

    # Localize a query image
    python -m splat_localization.demo localize \
        --splat outputs/ankush_room/dig/splat.pt \
        --database ankush_room_views.pt \
        --query test_image.jpg \
        --output localization_result.png

    # Render novel views for testing
    python -m splat_localization.demo render \
        --splat outputs/ankush_room/dig/splat.pt \
        --output rendered_views/
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import tyro
from PIL import Image as PILImage

from . import (
    SplatRenderer,
    ViewDatabase,
    SplatLocalizer,
    CameraIntrinsics,
)


def build_database(
    splat: Path,
    dataset: Path,
    output: Path,
    max_images: Optional[int] = None,
) -> None:
    """Build view database from dataset.

    Args:
        splat: Path to splat .pt file
        dataset: Path to dataset directory with images/ and transforms.json
        output: Output path for database .pt file
        max_images: Maximum number of images to process (None for all)
    """
    print(f"Building database for: {splat}")
    print(f"Dataset directory: {dataset}")

    renderer = SplatRenderer(splat)
    database = ViewDatabase(renderer)

    database.build_from_dataset(
        dataset,
        extract_features=True,
        max_images=max_images,
        verbose=True,
    )

    database.save(output)
    print(f"\nDatabase saved to: {output}")


def localize_query(
    splat: Path,
    database: Path,
    query: Path,
    output: Optional[Path] = None,
    use_fine: bool = True,
    fine_iterations: int = 200,
) -> None:
    """Localize a query image against the splat.

    Args:
        splat: Path to splat .pt file
        database: Path to database .pt file
        query: Path to query image
        output: Output path for visualization
        use_fine: Whether to use fine optimization
        fine_iterations: Number of fine optimization iterations
    """
    print(f"Loading splat: {splat}")
    renderer = SplatRenderer(splat)

    print(f"Loading database: {database}")
    db = ViewDatabase.load(database, renderer=renderer)

    localizer = SplatLocalizer(renderer, db)

    print(f"Loading query image: {query}")
    query_image = np.array(PILImage.open(query).convert("RGB"))

    print(f"\nLocalizing...")
    result = localizer.localize(
        query_image,
        use_fine=use_fine,
        fine_iterations=fine_iterations,
        verbose=True,
    )

    print(f"\n{'=' * 50}")
    print(f"Localization Result:")
    print(f"  Confidence: {result.confidence:.4f}")
    print(f"  Best match: {result.best_match_image}")
    print(f"  Pose:\n{result.pose.cpu().numpy()}")

    if result.coarse_candidates:
        print(f"\nTop coarse candidates:")
        for i, cand in enumerate(result.coarse_candidates[:5]):
            print(f"  {i+1}. {cand.image_path}: {cand.score:.4f}")

    if output is not None:
        print(f"\nSaving visualization to: {output}")

        # Render at estimated pose
        render_output = renderer.render(result.pose, db.intrinsics)
        rendered_rgb = render_output.rgb.cpu().numpy()

        # Load best match if available
        best_match = np.zeros_like(query_image)
        if db.dataset_dir and result.best_match_image:
            match_path = db.dataset_dir / result.best_match_image
            if match_path.exists():
                best_match = np.array(PILImage.open(match_path).convert("RGB"))

        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].imshow(query_image)
        axes[0, 0].set_title("Query Image", fontsize=12)
        axes[0, 0].axis("off")

        axes[0, 1].imshow(best_match)
        axes[0, 1].set_title(f"Best Match\n({result.best_match_image})", fontsize=12)
        axes[0, 1].axis("off")

        axes[1, 0].imshow(rendered_rgb)
        axes[1, 0].set_title("Rendered at Estimated Pose", fontsize=12)
        axes[1, 0].axis("off")

        # Plot optimization history if available
        if result.optimization_history:
            axes[1, 1].plot(result.optimization_history)
            axes[1, 1].set_xlabel("Iteration")
            axes[1, 1].set_ylabel("Loss")
            axes[1, 1].set_title("Optimization History")
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(
                0.5, 0.5, "No fine optimization",
                ha="center", va="center", fontsize=12
            )
            axes[1, 1].axis("off")

        plt.suptitle(f"Localization Result (confidence: {result.confidence:.4f})", fontsize=14)
        plt.tight_layout()
        plt.savefig(output, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Visualization saved to: {output}")


def render_novel_views(
    splat: Path,
    output: Path,
    num_views: int = 8,
    elevation: float = 30.0,
    width: int = 800,
    height: int = 600,
    fov: float = 60.0,
) -> None:
    """Render novel views from the splat.

    Args:
        splat: Path to splat .pt file
        output: Output directory for rendered images
        num_views: Number of views to render (evenly spaced azimuth)
        elevation: Camera elevation in degrees
        width: Render width
        height: Render height
        fov: Field of view in degrees
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    print(f"Loading splat: {splat}")
    renderer = SplatRenderer(splat)

    intrinsics = CameraIntrinsics.from_fov(fov, width, height)

    print(f"Rendering {num_views} views...")
    azimuths = np.linspace(0, 360, num_views, endpoint=False)

    for i, azimuth in enumerate(azimuths):
        render_output = renderer.render_from_spherical(
            elevation_deg=elevation,
            azimuth_deg=azimuth,
            intrinsics=intrinsics,
            render_semantic=False,
        )

        rgb = render_output.rgb.cpu().numpy()
        rgb_uint8 = (rgb * 255).clip(0, 255).astype(np.uint8)

        out_path = output / f"view_{i:03d}_az{azimuth:.0f}.png"
        PILImage.fromarray(rgb_uint8).save(out_path)
        print(f"  Saved: {out_path}")

    print(f"\nRendered {num_views} views to: {output}")


def main():
    """Main entry point with subcommands."""
    import sys

    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1]

    if command == "build":
        # Remove command from argv for tyro
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        tyro.cli(build_database)
    elif command == "localize":
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        tyro.cli(localize_query)
    elif command == "render":
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        tyro.cli(render_novel_views)
    else:
        print(f"Unknown command: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
