"""DINO utilities for splat localization.

Provides DINOv3 model loading and feature extraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image as PILImage

# DINOv3 Configuration
DINOV3_HUB_PATH = Path.home() / "Downloads/test_vfm/dinov3"
DINOV3_WEIGHTS = (
    Path.home()
    / "Downloads/DINO/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
)
MAX_DINO_SIZE = 1260
DINO_PATCH_SIZE = 16  # ViT-L/16
DINO_FEATURE_DIM = 1024


def load_dinov3_model(device: str = "cuda") -> nn.Module:
    """Load DINOv3 model.

    Args:
        device: Device to load model on ('cuda' or 'cpu')

    Returns:
        DINOv3 model in eval mode
    """
    print("Loading DINOv3 model...")

    model = torch.hub.load(
        str(DINOV3_HUB_PATH),
        "dinov3_vitl16",
        source="local",
        weights=str(DINOV3_WEIGHTS),
    )

    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  DINOv3 ViT-L/16 loaded: {total_params:,} parameters")
    return model


def get_dino_resolution(
    height: int, width: int, patch_size: int = DINO_PATCH_SIZE
) -> Tuple[int, int]:
    """Get image resolution suitable for DINO extraction.

    Ensures dimensions are divisible by patch size and respect max size.

    Args:
        height: Original image height
        width: Original image width
        patch_size: DINO patch size (default 16)

    Returns:
        Tuple of (new_height, new_width) suitable for DINO
    """
    if height < width:
        new_width = MAX_DINO_SIZE
        new_height = (int((height / width) * MAX_DINO_SIZE) // patch_size) * patch_size
    else:
        new_height = MAX_DINO_SIZE
        new_width = (int((width / height) * MAX_DINO_SIZE) // patch_size) * patch_size
    return new_height, new_width


def extract_features(
    model: nn.Module,
    image: np.ndarray,
    device: str = "cuda",
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Extract DINOv3 patch features from an image.

    Args:
        model: DINOv3 model
        image: (H, W, 3) RGB image, float [0, 1] or uint8 [0, 255]
        device: Device for inference

    Returns:
        Tuple of:
            - features: (h, w, D) feature map where h, w are patch grid dimensions
            - processed_size: (new_H, new_W) after resizing
    """
    H, W = image.shape[:2]

    new_H, new_W = get_dino_resolution(H, W, DINO_PATCH_SIZE)

    # Ensure uint8
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = (image * 255).clip(0, 255).astype(np.uint8)

    # Resize image
    pil_img = PILImage.fromarray(image).resize(
        (new_W, new_H), PILImage.Resampling.BICUBIC
    )
    image_resized = np.array(pil_img)

    # Convert to tensor and normalize to [0, 1]
    img_tensor = torch.from_numpy(image_resized).float().permute(2, 0, 1) / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)

    with torch.inference_mode():
        n_layers = len(model.blocks)
        feats = model.get_intermediate_layers(
            img_tensor, n=range(n_layers), reshape=True, norm=True
        )
        patch_features = feats[-1].squeeze(0)

    # Convert to numpy: (D, h, w) -> (h, w, D)
    features = patch_features.permute(1, 2, 0).cpu().numpy()

    return features, (new_H, new_W)


def compute_global_descriptor(
    features: np.ndarray, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """Compute global descriptor from patch features.

    Args:
        features: (h, w, D) feature map
        mask: Optional (h, w) binary mask of valid regions

    Returns:
        (D,) global descriptor (mean of valid features, L2 normalized)
    """
    h, w, D = features.shape

    if mask is not None:
        # Resize mask to patch resolution if needed
        if mask.shape[:2] != (h, w):
            from PIL import Image as PILImage

            mask_pil = PILImage.fromarray((mask * 255).astype(np.uint8))
            mask = np.array(
                mask_pil.resize((w, h), PILImage.Resampling.NEAREST)
            ) > 127

        valid_features = features[mask]
    else:
        valid_features = features.reshape(-1, D)

    if len(valid_features) == 0:
        return np.zeros(D, dtype=np.float32)

    # Mean pooling and L2 normalize
    global_desc = valid_features.mean(axis=0)
    global_desc = global_desc / (np.linalg.norm(global_desc) + 1e-8)

    return global_desc.astype(np.float32)


def compute_feature_similarity(
    features1: np.ndarray,
    features2: np.ndarray,
    normalize: bool = True,
) -> float:
    """Compute cosine similarity between two feature maps.

    Args:
        features1: (h1, w1, D) first feature map
        features2: (h2, w2, D) second feature map
        normalize: Whether to L2 normalize features before comparison

    Returns:
        Cosine similarity in [0, 1] range
    """
    # Convert to torch for easier manipulation
    f1 = torch.from_numpy(features1).float()
    f2 = torch.from_numpy(features2).float()

    if normalize:
        f1 = F.normalize(f1, p=2, dim=-1)
        f2 = F.normalize(f2, p=2, dim=-1)

    # Resize features to match spatial dimensions if different
    if f1.shape[:2] != f2.shape[:2]:
        f2 = f2.permute(2, 0, 1).unsqueeze(0)  # (1, D, h2, w2)
        f2 = F.interpolate(f2, size=f1.shape[:2], mode="bilinear", align_corners=False)
        f2 = f2.squeeze(0).permute(1, 2, 0)  # (h1, w1, D)
        if normalize:
            f2 = F.normalize(f2, p=2, dim=-1)

    # Compute element-wise cosine similarity
    cos_sim = (f1 * f2).sum(dim=-1)  # (h, w)
    mean_cos_sim = cos_sim.mean().item()

    # Map from [-1, 1] to [0, 1]
    similarity = (mean_cos_sim + 1.0) / 2.0

    return max(0.0, min(1.0, similarity))


class DINOv3Extractor:
    """DINOv3 feature extractor class for convenient use.

    This wraps the model loading and provides a simple interface
    for feature extraction with ImageNet normalization.
    """

    def __init__(self, device: str = "cuda"):
        """Initialize the extractor.

        Args:
            device: Device to run inference on
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.patch_size = DINO_PATCH_SIZE
        self.feature_dim = DINO_FEATURE_DIM

        # ImageNet normalization
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)

        # Load model
        self.model = load_dinov3_model(str(self.device))

    def preprocess(self, img: np.ndarray) -> torch.Tensor:
        """Preprocess image for DINOv3.

        Args:
            img: (H, W, 3) RGB image, uint8 [0, 255] or float [0, 1]

        Returns:
            (1, 3, H, W) normalized tensor
        """
        # Ensure float [0, 1]
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0

        # Convert to tensor: (H, W, 3) -> (1, 3, H, W)
        img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)

        # Apply ImageNet normalization
        img_tensor = (img_tensor - self.mean) / self.std

        return img_tensor

    @torch.no_grad()
    def extract_features(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Extract patch features from image.

        Args:
            image: (H, W, 3) RGB image, uint8 or float

        Returns:
            Tuple of:
                - features: (h, w, D) feature map
                - processed_size: (new_H, new_W)
        """
        H, W = image.shape[:2]

        new_H, new_W = get_dino_resolution(H, W, self.patch_size)

        # Ensure uint8 for PIL
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).clip(0, 255).astype(np.uint8)

        # Resize
        pil_img = PILImage.fromarray(image).resize(
            (new_W, new_H), PILImage.Resampling.BICUBIC
        )
        image_resized = np.array(pil_img)

        # Preprocess with ImageNet normalization
        img_tensor = self.preprocess(image_resized)

        # Extract features
        n_layers = len(self.model.blocks)
        descriptors = self.model.get_intermediate_layers(
            img_tensor, n=range(n_layers), reshape=True, norm=True
        )[-1].squeeze(0)  # (D, h, w)

        # Convert to numpy: (D, h, w) -> (h, w, D)
        features = descriptors.permute(1, 2, 0).cpu().numpy()

        return features, (new_H, new_W)

    def compute_similarity(
        self, image1: np.ndarray, image2: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Compute DINO feature similarity between two images.

        Args:
            image1: (H1, W1, 3) first RGB image
            image2: (H2, W2, 3) second RGB image

        Returns:
            Tuple of:
                - similarity: Cosine similarity in [0, 1]
                - features1: (h1, w1, D) first feature map
                - features2: (h2, w2, D) second feature map
        """
        features1, _ = self.extract_features(image1)
        features2, _ = self.extract_features(image2)

        similarity = compute_feature_similarity(features1, features2)

        return similarity, features1, features2
