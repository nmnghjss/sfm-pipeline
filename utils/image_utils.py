"""Helpers for binary image mask generation and COLMAP camera intrinsics."""

import os

import cv2
import numpy as np
from PIL import Image

from sfm.read_write_model import (
    read_cameras_binary,
    write_cameras_binary,
    write_cameras_text,
)
from script.crop_images import compute_center_crop_bounds

__all__ = [
    "create_image_masks",
    "create_mask_for_image",
    "update_cameras_for_center_crop",
]


def create_image_masks(
    images_dir: str,
    image_paths: list,
    mask_dir: str,
    corner_width: float,
    corner_height: float,
    center_width: float,
    center_height: float,
) -> str:
    """Create binary masks while preserving the input image relative paths."""
    mask_sizes = (corner_width, corner_height, center_width, center_height)
    if any(value < 0 or value > 1 for value in mask_sizes):
        raise ValueError("Mask dimension ratios must be between 0 and 1")

    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                image_width, image_height = image.size
        except (OSError, ValueError) as error:
            raise ValueError(f"Failed to read image header for mask creation: {image_path}") from error

        corner_w = int(round(corner_width * image_width))
        corner_h = int(round(corner_height * image_height))
        center_w = int(round(center_width * image_width))
        center_h = int(round(center_height * image_height))

        mask = np.full((image_height, image_width), 255, dtype=np.uint8)

        # Mask the four corner rectangles.
        mask[:corner_h, :corner_w] = 0
        mask[:corner_h, image_width - corner_w:] = 0
        mask[image_height - corner_h:, :corner_w] = 0
        mask[image_height - corner_h:, image_width - corner_w:] = 0

        # Mask the centered rectangle.
        center_x0 = max((image_width - center_w) // 2, 0)
        center_y0 = max((image_height - center_h) // 2, 0)
        mask[center_y0:center_y0 + center_h, center_x0:center_x0 + center_w] = 0

        relative_path = os.path.relpath(image_path, images_dir)
        mask_path = os.path.join(mask_dir, relative_path + ".png")
        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        print(f"Creating mask for {image_path} -> {mask_path}")

        # Store the lossless mask as <original filename>.png.
        encoded_mask = cv2.imencode(".png", mask)[1]
        encoded_mask.tofile(mask_path)

    return mask_dir


def create_mask_for_image(
    image_path: str,
    mask_path: str,
    corner_width: float,
    corner_height: float,
    center_width: float,
    center_height: float,
) -> str:
    """Create one binary mask with the same dimensions as an input image."""
    try:
        with Image.open(image_path) as image:
            image_width, image_height = image.size
    except (OSError, ValueError) as error:
        raise ValueError(f"Failed to read image header for mask creation: {image_path}") from error

    mask_sizes = (corner_width, corner_height, center_width, center_height)
    if any(value < 0 or value > 1 for value in mask_sizes):
        raise ValueError("Mask dimension ratios must be between 0 and 1")

    corner_w = int(round(corner_width * image_width))
    corner_h = int(round(corner_height * image_height))
    center_w = int(round(center_width * image_width))
    center_h = int(round(center_height * image_height))
    mask = np.full((image_height, image_width), 255, dtype=np.uint8)
    mask[:corner_h, :corner_w] = 0
    mask[:corner_h, image_width - corner_w:] = 0
    mask[image_height - corner_h:, :corner_w] = 0
    mask[image_height - corner_h:, image_width - corner_w:] = 0

    center_x0 = max((image_width - center_w) // 2, 0)
    center_y0 = max((image_height - center_h) // 2, 0)
    mask[center_y0:center_y0 + center_h, center_x0:center_x0 + center_w] = 0

    os.makedirs(os.path.dirname(mask_path), exist_ok=True)
    encoded_mask = cv2.imencode(".png", mask)[1]
    encoded_mask.tofile(mask_path)
    return mask_path


def update_cameras_for_center_crop(cameras_bin_path, crop_width, crop_height, logger):
    """Update COLMAP intrinsics after a centered crop.

    The crop is symmetric, so the principal point shifts by the same offset
    applied to the image and the cropped size may be one pixel smaller than
    the requested size.
    """
    cameras = read_cameras_binary(cameras_bin_path)
    updated_cameras = {}

    principal_point_indices = {
        "SIMPLE_PINHOLE": (1, 2),
        "PINHOLE": (2, 3),
        "SIMPLE_RADIAL": (1, 2),
        "RADIAL": (1, 2),
        "OPENCV": (2, 3),
        "OPENCV_FISHEYE": (2, 3),
        "FULL_OPENCV": (2, 3),
        "FOV": (2, 3),
        "SIMPLE_RADIAL_FISHEYE": (1, 2),
        "RADIAL_FISHEYE": (1, 2),
        "THIN_PRISM_FISHEYE": (2, 3),
    }

    for camera_id, camera in cameras.items():
        left, top, new_width, new_height = compute_center_crop_bounds(
            camera.width, camera.height, crop_width, crop_height)

        params = np.array(camera.params, dtype=np.float64, copy=True)
        try:
            cx_index, cy_index = principal_point_indices[camera.model]
            params[cx_index] = camera.params[cx_index] - left
            params[cy_index] = camera.params[cy_index] - top
        except KeyError:
            raise ValueError(f"Unsupported COLMAP camera model: {camera.model}")

        updated_camera = camera._replace(
            width=new_width,
            height=new_height,
            params=params,
        )
        updated_cameras[camera_id] = updated_camera
        logger.info(
            f"Camera {camera_id} ({camera.model}): "
            f"size {camera.width}x{camera.height} -> {new_width}x{new_height}, "
            f"principal point ({camera.params[cx_index]:.3f}, "
            f"{camera.params[cy_index]:.3f}) -> "
            f"({params[cx_index]:.3f}, {params[cy_index]:.3f})"
        )

    write_cameras_binary(updated_cameras, cameras_bin_path)
    cameras_txt_path = os.path.splitext(cameras_bin_path)[0] + ".txt"
    if os.path.isfile(cameras_txt_path):
        write_cameras_text(updated_cameras, cameras_txt_path)

    return updated_cameras
