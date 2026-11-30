"""
裁剪图像脚本：以图像中心为中心，裁取指定宽高的区域，保存到输出文件夹。

用法:
    python crop_images.py -i /path/to/input -o /path/to/output -w 512 -h 512
    python crop_images.py -i input -o output --crop_width 640 --crop_height 480

裁剪以图像中心为基准，左右、上下切除的像素数完全对称；当原图与目标尺寸的
差值无法被 2 整除时，输出图像会比指定尺寸小 1 像素。
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


def find_images(root_dir, extensions=None):
    """递归查找所有图像文件，返回 Path 列表（已排序）。"""
    if extensions is None:
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    images = []
    root = Path(root_dir)
    for file in root.rglob('*'):
        if file.is_file() and file.suffix.lower() in extensions:
            images.append(file)
    return sorted(images)


def compute_center_crop_bounds(width, height, crop_width, crop_height):
    """计算中心对称裁剪的边界，返回 (left, top, new_width, new_height)。

    左右、上下切除的像素数完全相同；当原图与目标尺寸的差值无法被 2 整除时，
    输出尺寸会比目标尺寸小 1 像素（原图小于目标尺寸时保持原尺寸不裁剪）。
    """
    if crop_width <= 0 or crop_height <= 0:
        raise ValueError("crop_width and crop_height must be positive integers")

    left = max((width - crop_width + 1) // 2, 0)
    top = max((height - crop_height + 1) // 2, 0)
    return left, top, width - 2 * left, height - 2 * top


def crop_center(image, crop_width, crop_height):
    """以图像中心为基准对称裁剪，左右、上下切除的像素数相同。

    输出尺寸可能比 crop_width x crop_height 小 1 像素，裁剪偏移由
    compute_center_crop_bounds 统一计算。
    """
    h, w = image.shape[:2]
    left, top, new_width, new_height = compute_center_crop_bounds(
        w, h, crop_width, crop_height)
    return image[top:top + new_height, left:left + new_width]


def read_image_unicode(image_path):
    """Read an image through Unicode-safe Python file I/O."""
    try:
        image_data = image_path.read_bytes()
    except OSError:
        return None
    return cv2.imdecode(
        np.frombuffer(image_data, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )


def write_image_unicode(image_path, image):
    """Write an image through Unicode-safe Python file I/O."""
    extension = image_path.suffix or '.png'
    success, encoded = cv2.imencode(extension, image)
    if not success:
        return False
    try:
        image_path.write_bytes(encoded.tobytes())
    except OSError:
        return False
    return True


def crop_images(input_dir, output_dir, crop_width, crop_height, extensions=None):
    """Crop all images in ``input_dir`` and write them to ``output_dir``.

    Cropping is symmetric (equal pixels removed from opposite sides), so an
    output image may be one pixel smaller than the requested size.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if crop_width <= 0 or crop_height <= 0:
        raise ValueError("crop_width and crop_height must be positive integers")

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    images = find_images(input_dir, extensions)
    if not images:
        print(f"No images found in: {input_dir}")
        return {"processed": 0, "failed": 0, "total": 0}

    print(f"Found {len(images)} images")
    output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    failed = 0
    for img_path in images:
        # 保持输入目录下的相对子目录结构
        rel_path = img_path.relative_to(input_dir)
        out_path = output_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        img = read_image_unicode(img_path)
        if img is None:
            print(f"  [WARN] Cannot read image: {img_path}")
            failed += 1
            continue

        cropped = crop_center(img, crop_width, crop_height)

        if not write_image_unicode(out_path, cropped):
            print(f"  [WARN] Failed to write: {out_path}")
            failed += 1
            continue
        processed += 1
        if processed % 100 == 0:
            print(f"  Processed {processed}/{len(images)}")

    print(f"Done. Cropped {processed} images, failed {failed}. Output: {output_dir}")
    return {"processed": processed, "failed": failed, "total": len(images)}


def crop_images_inplace(input_dir, crop_width, crop_height, extensions=None,
                        max_workers=None):
    """Crop all images and atomically replace each original file in place.

    Cropping is symmetric (equal pixels removed from opposite sides), so an
    output image may be one pixel smaller than the requested size.

    A temporary file is created beside the original image first.  The original
    is replaced only after OpenCV successfully encodes the cropped image.
    """
    input_dir = Path(input_dir)

    if crop_width <= 0 or crop_height <= 0:
        raise ValueError("crop_width and crop_height must be positive integers")

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    images = find_images(input_dir, extensions)
    if not images:
        print(f"No images found in: {input_dir}")
        return {"processed": 0, "failed": 0, "total": 0}

    print(f"Found {len(images)} images")
    def process_one(img_path):
        img = read_image_unicode(img_path)
        if img is None:
            return False, f"Cannot read image: {img_path}"

        cropped = crop_center(img, crop_width, crop_height)
        extension = img_path.suffix or ".png"
        success, encoded = cv2.imencode(extension, cropped)
        if not success:
            return False, f"Failed to encode: {img_path}"

        temp_path = img_path.with_name(f".{img_path.name}.crop.tmp{extension}")
        try:
            temp_path.write_bytes(encoded.tobytes())
            os.replace(temp_path, img_path)
        except OSError as error:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False, f"Failed to replace {img_path}: {error}"

        return True, None

    processed = 0
    failed = 0
    worker_count = max_workers or min(32, (os.cpu_count() or 1) - 4)
    worker_count = max(1, worker_count)  # Ensure at least one worker
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {executor.submit(process_one, img_path): img_path for img_path in images}
        for future in as_completed(futures):
            img_path = futures[future]
            try:
                succeeded, error_message = future.result()
            except Exception as error:
                succeeded = False
                error_message = f"Unexpected failure for {img_path}: {error}"

            if not succeeded:
                print(f"  [WARN] {error_message}")
                failed += 1
                continue

            processed += 1
            if processed % 100 == 0:
                print(f"  Processed {processed}/{len(images)}")

    print(f"Done. Cropped in place {processed} images, failed {failed}. Input: {input_dir}")
    return {"processed": processed, "failed": failed, "total": len(images)}


def main():
    parser = argparse.ArgumentParser(description="以图像中心为中心裁剪图像")
    parser.add_argument("--input_dir", "-i", required=True, help="输入图像文件夹")
    parser.add_argument("--output_dir", "-o", required=True, help="输出文件夹")
    parser.add_argument("--crop_width", "-cw", type=int, default=512, help="裁剪区域宽度（像素）")
    parser.add_argument("--crop_height", "-ch", type=int, default=512, help="裁剪区域高度（像素）")
    parser.add_argument("--extensions", type=str, default="",
                        help="可选：逗号分隔的图像扩展名，如 '.jpg,.png'（默认常见格式）")
    args = parser.parse_args()

    extensions = None
    if args.extensions.strip():
        extensions = {
            ext.strip().lower() if ext.strip().startswith('.') else '.' + ext.strip().lower()
            for ext in args.extensions.split(',') if ext.strip()
        }

    try:
        crop_images(
            args.input_dir,
            args.output_dir,
            args.crop_width,
            args.crop_height,
            extensions,
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
