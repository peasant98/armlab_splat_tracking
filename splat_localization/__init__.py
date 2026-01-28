"""Splat Localization System.

A module for visual localization against Gaussian splats.

Components:
    - SplatRenderer: Renders splats at arbitrary camera poses (RGB, depth, semantics)
    - ViewDatabase: Stores pre-computed views for fast coarse localization
    - SplatLocalizer: Full localization pipeline (coarse + fine)

Example usage:
    from splat_localization import SplatRenderer, ViewDatabase, SplatLocalizer
    from pathlib import Path

    # Setup
    splat_path = Path("outputs/scene/splat.pt")
    dataset_dir = Path("/path/to/dataset")

    renderer = SplatRenderer(splat_path)

    # Build view database from training images (one-time)
    database = ViewDatabase(renderer)
    database.build_from_dataset(dataset_dir)
    database.save("scene_views.pt")

    # Localize a query image
    localizer = SplatLocalizer(renderer, database)
    query = np.array(Image.open("query.jpg"))
    result = localizer.localize(query)

    print(f"Estimated pose: {result.pose}")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Best match: {result.best_match_image}")
"""

from .camera_utils import (
    CameraIntrinsics,
    look_at_matrix,
    c2w_to_w2c,
    w2c_to_c2w,
    nerfstudio_c2w_to_gsplat_w2c,
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    pose_to_params,
    params_to_pose,
)
from .dino_utils import (
    load_dinov3_model,
    extract_features,
    compute_global_descriptor,
    compute_feature_similarity,
    DINOv3Extractor,
)
from .renderer import (
    SplatRenderer,
    RenderOutput,
    build_dino_decoder,
)
from .database import (
    ViewDatabase,
    ViewEntry,
    QueryResult,
)
from .localizer import (
    SplatLocalizer,
    LocalizationResult,
    localize_image,
)

__all__ = [
    # Camera utilities
    "CameraIntrinsics",
    "look_at_matrix",
    "c2w_to_w2c",
    "w2c_to_c2w",
    "nerfstudio_c2w_to_gsplat_w2c",
    "axis_angle_to_matrix",
    "matrix_to_axis_angle",
    "pose_to_params",
    "params_to_pose",
    # DINO utilities
    "load_dinov3_model",
    "extract_features",
    "compute_global_descriptor",
    "compute_feature_similarity",
    "DINOv3Extractor",
    # Renderer
    "SplatRenderer",
    "RenderOutput",
    "build_dino_decoder",
    # Database
    "ViewDatabase",
    "ViewEntry",
    "QueryResult",
    # Localizer
    "SplatLocalizer",
    "LocalizationResult",
    "localize_image",
]

__version__ = "0.1.0"
