"""View database for coarse localization.

Stores pre-computed views from training images for fast retrieval.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np
import torch
from PIL import Image as PILImage
from skimage.metrics import structural_similarity as ssim

from .camera_utils import CameraIntrinsics, c2w_to_w2c, nerfstudio_c2w_to_gsplat_w2c
from .dino_utils import DINOv3Extractor, compute_feature_similarity
from .renderer import SplatRenderer


@dataclass
class ViewEntry:
    """Single view in the database."""

    image_path: str  # Relative path to training image
    viewmat: np.ndarray  # (4, 4) world-to-camera matrix
    intrinsics: CameraIntrinsics  # Camera parameters
    dino_features: Optional[np.ndarray] = None  # (h, w, D) DINO features
    global_descriptor: Optional[np.ndarray] = None  # (D,) global DINO descriptor


@dataclass
class QueryResult:
    """Result from database query."""

    image_path: str
    viewmat: np.ndarray  # (4, 4) w2c
    intrinsics: CameraIntrinsics
    score: float  # Combined similarity score
    rgb_score: float
    ssim_score: float
    dino_score: float


class ViewDatabase:
    """Database of views for coarse localization.

    Stores training images and their poses for efficient image retrieval.
    """

    def __init__(
        self,
        renderer: Optional[SplatRenderer] = None,
        dino_extractor: Optional[DINOv3Extractor] = None,
    ):
        """Initialize the database.

        Args:
            renderer: Optional SplatRenderer (not currently used for building)
            dino_extractor: Optional DINOv3 feature extractor
        """
        self.renderer = renderer
        self.dino_extractor = dino_extractor
        self.views: List[ViewEntry] = []
        self.intrinsics: Optional[CameraIntrinsics] = None
        self.dataset_dir: Optional[Path] = None

        # Similarity weights (from find_similar.py)
        self.rgb_weight = 0.4
        self.ssim_weight = 0.1
        self.dino_weight = 0.5

    def build_from_dataset(
        self,
        dataset_dir: Path,
        extract_features: bool = True,
        max_images: Optional[int] = None,
        verbose: bool = True,
    ) -> None:
        """Build database from dataset directory.

        Loads images from dataset_dir/images/ and poses from transforms.json.

        Args:
            dataset_dir: Path to dataset directory
            extract_features: Whether to extract DINO features
            max_images: Maximum number of images to load (None for all)
            verbose: Print progress information
        """
        dataset_dir = Path(dataset_dir)
        self.dataset_dir = dataset_dir

        # Load transforms.json
        transforms_path = dataset_dir / "transforms.json"
        if not transforms_path.exists():
            raise FileNotFoundError(f"transforms.json not found at {transforms_path}")

        with open(transforms_path) as f:
            transforms_data = json.load(f)

        # Extract camera intrinsics
        self.intrinsics = CameraIntrinsics.from_transforms_json(transforms_data)
        if verbose:
            print(f"Camera: {self.intrinsics.width}x{self.intrinsics.height}, "
                  f"fx={self.intrinsics.fx:.1f}, fy={self.intrinsics.fy:.1f}")

        # Initialize DINO extractor if needed
        if extract_features and self.dino_extractor is None:
            self.dino_extractor = DINOv3Extractor()

        # Process frames
        frames = transforms_data["frames"]
        if max_images is not None:
            frames = frames[:max_images]

        if verbose:
            print(f"Loading {len(frames)} views from {dataset_dir}")

        self.views = []
        for i, frame in enumerate(frames):
            # Get image path (relative to dataset_dir)
            image_path = frame["file_path"]

            # Get camera-to-world matrix and convert to world-to-camera
            c2w = np.array(frame["transform_matrix"], dtype=np.float32)
            w2c = c2w_to_w2c(c2w)

            # Extract DINO features if requested
            dino_features = None
            global_descriptor = None

            if extract_features and self.dino_extractor is not None:
                full_image_path = dataset_dir / image_path
                if full_image_path.exists():
                    # Load image
                    img = np.array(PILImage.open(full_image_path).convert("RGB"))
                    # Extract features
                    dino_features, _ = self.dino_extractor.extract_features(img)
                    # Compute global descriptor
                    dino_features_flat = dino_features.reshape(-1, dino_features.shape[-1])
                    global_descriptor = dino_features_flat.mean(axis=0)
                    global_descriptor = global_descriptor / (
                        np.linalg.norm(global_descriptor) + 1e-8
                    )

            view = ViewEntry(
                image_path=image_path,
                viewmat=w2c,
                intrinsics=self.intrinsics,
                dino_features=dino_features,
                global_descriptor=global_descriptor,
            )
            self.views.append(view)

            if verbose and (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(frames)} views...")

        if verbose:
            print(f"Database built with {len(self.views)} views")

    def build_from_nerfstudio(
        self,
        config_path: Path,
        extract_features: bool = True,
        max_images: Optional[int] = None,
        verbose: bool = True,
    ) -> None:
        """Build database from nerfstudio checkpoint.

        This method loads poses directly from the nerfstudio dataparser,
        which have the correct transformations applied (dataparser_transform
        and dataparser_scale). It also handles the coordinate system
        conversion from OpenGL (nerfstudio) to OpenCV (gsplat).

        Args:
            config_path: Path to nerfstudio config.yml file
            extract_features: Whether to extract DINO features
            max_images: Maximum number of images to load (None for all)
            verbose: Print progress information
        """
        from nerfstudio.utils.eval_utils import eval_setup

        config_path = Path(config_path)

        if verbose:
            print(f"Loading nerfstudio model from: {config_path}")

        # Load the trained model to get dataparser outputs
        _, pipeline, _, step = eval_setup(config_path, test_mode='inference')
        dataparser_outputs = pipeline.datamanager.train_dataparser_outputs

        # Get cameras and image paths
        cameras = dataparser_outputs.cameras
        image_filenames = dataparser_outputs.image_filenames

        # Store dataset directory (parent of images/)
        if len(image_filenames) > 0:
            first_image = Path(image_filenames[0])
            # Go up to find the dataset directory
            self.dataset_dir = first_image.parent.parent

        # Initialize DINO extractor if needed
        if extract_features and self.dino_extractor is None:
            self.dino_extractor = DINOv3Extractor()

        # Get number of frames to process
        n_frames = len(image_filenames)
        if max_images is not None:
            n_frames = min(n_frames, max_images)

        if verbose:
            print(f"Processing {n_frames} views")

        self.views = []
        for i in range(n_frames):
            # Get image path (relative to dataset_dir)
            full_image_path = Path(image_filenames[i])
            image_path = str(full_image_path.relative_to(self.dataset_dir))

            # Get transformed c2w from nerfstudio (3x4)
            c2w_nerfstudio = cameras.camera_to_worlds[i].cpu().numpy()

            # Convert to gsplat w2c with coordinate system fix
            w2c = nerfstudio_c2w_to_gsplat_w2c(c2w_nerfstudio)

            # Get intrinsics for this camera
            fx = cameras.fx[i].item()
            fy = cameras.fy[i].item()
            cx = cameras.cx[i].item()
            cy = cameras.cy[i].item()
            height = int(cameras.height[i].item())
            width = int(cameras.width[i].item())

            intrinsics = CameraIntrinsics(
                fx=fx, fy=fy, cx=cx, cy=cy,
                width=width, height=height
            )

            # Set global intrinsics from first camera
            if self.intrinsics is None:
                self.intrinsics = intrinsics

            # Extract DINO features if requested
            dino_features = None
            global_descriptor = None

            if extract_features and self.dino_extractor is not None:
                if full_image_path.exists():
                    # Load image
                    img = np.array(PILImage.open(full_image_path).convert("RGB"))
                    # Extract features
                    dino_features, _ = self.dino_extractor.extract_features(img)
                    # Compute global descriptor
                    dino_features_flat = dino_features.reshape(-1, dino_features.shape[-1])
                    global_descriptor = dino_features_flat.mean(axis=0)
                    global_descriptor = global_descriptor / (
                        np.linalg.norm(global_descriptor) + 1e-8
                    )

            view = ViewEntry(
                image_path=image_path,
                viewmat=w2c,
                intrinsics=intrinsics,
                dino_features=dino_features,
                global_descriptor=global_descriptor,
            )
            self.views.append(view)

            if verbose and (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{n_frames} views...")

        if verbose:
            print(f"Database built with {len(self.views)} views")
            if self.intrinsics:
                print(f"Camera: {self.intrinsics.width}x{self.intrinsics.height}, "
                      f"fx={self.intrinsics.fx:.1f}, fy={self.intrinsics.fy:.1f}")

    def save(self, path: Path) -> None:
        """Save database to file.

        Args:
            path: Path to save database (as .pt file)
        """
        path = Path(path)

        # Prepare data for saving
        views_data = []
        for view in self.views:
            view_dict = {
                "image_path": view.image_path,
                "viewmat": view.viewmat,
                "intrinsics": {
                    "fx": view.intrinsics.fx,
                    "fy": view.intrinsics.fy,
                    "cx": view.intrinsics.cx,
                    "cy": view.intrinsics.cy,
                    "width": view.intrinsics.width,
                    "height": view.intrinsics.height,
                },
            }
            if view.dino_features is not None:
                view_dict["dino_features"] = view.dino_features
            if view.global_descriptor is not None:
                view_dict["global_descriptor"] = view.global_descriptor
            views_data.append(view_dict)

        save_dict = {
            "views": views_data,
            "dataset_dir": str(self.dataset_dir) if self.dataset_dir else None,
            "intrinsics": {
                "fx": self.intrinsics.fx,
                "fy": self.intrinsics.fy,
                "cx": self.intrinsics.cx,
                "cy": self.intrinsics.cy,
                "width": self.intrinsics.width,
                "height": self.intrinsics.height,
            } if self.intrinsics else None,
            "weights": {
                "rgb": self.rgb_weight,
                "ssim": self.ssim_weight,
                "dino": self.dino_weight,
            },
        }

        torch.save(save_dict, path)
        print(f"Database saved to {path}")

    @classmethod
    def load(
        cls,
        path: Path,
        renderer: Optional[SplatRenderer] = None,
        dino_extractor: Optional[DINOv3Extractor] = None,
    ) -> "ViewDatabase":
        """Load database from file.

        Args:
            path: Path to database file
            renderer: Optional SplatRenderer
            dino_extractor: Optional DINOv3Extractor

        Returns:
            Loaded ViewDatabase instance
        """
        path = Path(path)
        data = torch.load(path, map_location="cpu", weights_only=False)

        db = cls(renderer=renderer, dino_extractor=dino_extractor)

        # Load dataset directory
        if data.get("dataset_dir"):
            db.dataset_dir = Path(data["dataset_dir"])

        # Load intrinsics
        if data.get("intrinsics"):
            intr = data["intrinsics"]
            db.intrinsics = CameraIntrinsics(
                fx=intr["fx"],
                fy=intr["fy"],
                cx=intr["cx"],
                cy=intr["cy"],
                width=intr["width"],
                height=intr["height"],
            )

        # Load weights
        if data.get("weights"):
            db.rgb_weight = data["weights"]["rgb"]
            db.ssim_weight = data["weights"]["ssim"]
            db.dino_weight = data["weights"]["dino"]

        # Load views
        db.views = []
        for view_data in data["views"]:
            intr = view_data["intrinsics"]
            view = ViewEntry(
                image_path=view_data["image_path"],
                viewmat=view_data["viewmat"],
                intrinsics=CameraIntrinsics(
                    fx=intr["fx"],
                    fy=intr["fy"],
                    cx=intr["cx"],
                    cy=intr["cy"],
                    width=intr["width"],
                    height=intr["height"],
                ),
                dino_features=view_data.get("dino_features"),
                global_descriptor=view_data.get("global_descriptor"),
            )
            db.views.append(view)

        print(f"Database loaded from {path}: {len(db.views)} views")
        return db

    def _compute_rgb_similarity(
        self, img1: np.ndarray, img2: np.ndarray
    ) -> float:
        """Compute RGB similarity as 1 - normalized MSE.

        Args:
            img1: (H, W, 3) first image, uint8
            img2: (H, W, 3) second image, uint8

        Returns:
            Similarity in [0, 1]
        """
        # Resize images to match if needed
        if img1.shape[:2] != img2.shape[:2]:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

        mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
        normalized_mse = mse / (255.0 ** 2)
        return 1.0 - normalized_mse

    def _compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute SSIM between two images.

        Args:
            img1: (H, W, 3) first image, uint8
            img2: (H, W, 3) second image, uint8

        Returns:
            SSIM score in [-1, 1], typically [0, 1] for similar images
        """
        # Resize images to match if needed
        if img1.shape[:2] != img2.shape[:2]:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

        # Convert to grayscale
        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)

        return ssim(gray1, gray2)

    def _compute_dino_similarity(
        self,
        query_features: np.ndarray,
        db_features: np.ndarray,
    ) -> float:
        """Compute DINO feature similarity.

        Args:
            query_features: (h1, w1, D) or (D,) query features
            db_features: (h2, w2, D) or (D,) database features

        Returns:
            Cosine similarity in [0, 1]
        """
        # Handle global descriptors (1D)
        if query_features.ndim == 1 and db_features.ndim == 1:
            # Direct cosine similarity
            cos_sim = np.dot(query_features, db_features)
            return (cos_sim + 1.0) / 2.0

        # Handle spatial features (3D)
        return compute_feature_similarity(query_features, db_features)

    def query_nearest(
        self,
        query_image: np.ndarray,
        k: int = 5,
        use_global_descriptor: bool = True,
        verbose: bool = False,
    ) -> List[QueryResult]:
        """Query database for most similar views.

        Args:
            query_image: (H, W, 3) RGB query image, uint8 or float [0, 1]
            k: Number of top results to return
            use_global_descriptor: Use fast global descriptor matching
            verbose: Print progress information

        Returns:
            List of top-k QueryResult sorted by combined score (descending)
        """
        if len(self.views) == 0:
            raise ValueError("Database is empty. Call build_from_dataset first.")

        # Ensure uint8
        if query_image.dtype != np.uint8:
            query_image = (query_image * 255).clip(0, 255).astype(np.uint8)

        # Extract query DINO features
        query_features = None
        query_global = None
        if self.dino_extractor is not None:
            query_features, _ = self.dino_extractor.extract_features(query_image)
            if use_global_descriptor:
                query_features_flat = query_features.reshape(-1, query_features.shape[-1])
                query_global = query_features_flat.mean(axis=0)
                query_global = query_global / (np.linalg.norm(query_global) + 1e-8)

        results = []
        for i, view in enumerate(self.views):
            # Load database image
            if self.dataset_dir is None:
                raise ValueError("dataset_dir not set. Load or build database first.")

            db_image_path = self.dataset_dir / view.image_path
            if not db_image_path.exists():
                if verbose:
                    print(f"  Warning: Image not found: {db_image_path}")
                continue

            db_image = np.array(PILImage.open(db_image_path).convert("RGB"))

            # Compute RGB similarity
            rgb_score = self._compute_rgb_similarity(query_image, db_image)

            # Compute SSIM
            ssim_score = self._compute_ssim(query_image, db_image)

            # Compute DINO similarity
            dino_score = 0.5  # Default neutral score
            if query_features is not None:
                if use_global_descriptor and view.global_descriptor is not None and query_global is not None:
                    dino_score = self._compute_dino_similarity(
                        query_global, view.global_descriptor
                    )
                elif view.dino_features is not None:
                    dino_score = self._compute_dino_similarity(
                        query_features, view.dino_features
                    )

            # Combined score
            combined_score = (
                self.rgb_weight * rgb_score
                + self.ssim_weight * ssim_score
                + self.dino_weight * dino_score
            )

            results.append(
                QueryResult(
                    image_path=view.image_path,
                    viewmat=view.viewmat,
                    intrinsics=view.intrinsics,
                    score=combined_score,
                    rgb_score=rgb_score,
                    ssim_score=ssim_score,
                    dino_score=dino_score,
                )
            )

            if verbose and (i + 1) % 50 == 0:
                print(f"  Queried {i + 1}/{len(self.views)} views...")

        # Sort by combined score (descending)
        results.sort(key=lambda x: x.score, reverse=True)

        return results[:k]

    def query_nearest_fast(
        self,
        query_image: np.ndarray,
        k: int = 5,
    ) -> List[QueryResult]:
        """Fast query using only global DINO descriptors.

        Skips RGB and SSIM computation for speed.

        Args:
            query_image: (H, W, 3) RGB query image
            k: Number of top results to return

        Returns:
            List of top-k QueryResult sorted by DINO score
        """
        if len(self.views) == 0:
            raise ValueError("Database is empty.")

        if self.dino_extractor is None:
            self.dino_extractor = DINOv3Extractor()

        # Ensure uint8
        if query_image.dtype != np.uint8:
            query_image = (query_image * 255).clip(0, 255).astype(np.uint8)

        # Extract query global descriptor
        query_features, _ = self.dino_extractor.extract_features(query_image)
        query_features_flat = query_features.reshape(-1, query_features.shape[-1])
        query_global = query_features_flat.mean(axis=0)
        query_global = query_global / (np.linalg.norm(query_global) + 1e-8)

        # Batch compute similarities
        results = []
        for view in self.views:
            if view.global_descriptor is None:
                continue

            cos_sim = np.dot(query_global, view.global_descriptor)
            dino_score = (cos_sim + 1.0) / 2.0

            results.append(
                QueryResult(
                    image_path=view.image_path,
                    viewmat=view.viewmat,
                    intrinsics=view.intrinsics,
                    score=dino_score,  # Use DINO score as combined
                    rgb_score=0.0,
                    ssim_score=0.0,
                    dino_score=dino_score,
                )
            )

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:k]

    def __len__(self) -> int:
        """Number of views in database."""
        return len(self.views)
