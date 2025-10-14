#!/usr/bin/env python
"""
detect_and_crop.py - Face detection and cropping for images using InsightFace

DESCRIPTION:
    Detects faces in images and crops them in one step using multiple GPUs for parallel processing.
    Selects the best face per image based on detection confidence and relative size.

USAGE:
    python detect_and_crop.py [OPTIONS]

EXAMPLES:
    python detect_and_crop.py --image_dir ./source --output_dir ./cropped
    python detect_and_crop.py --gpu_ids 0 1 --enlargement_factor 1.8 --max_size 256
"""
import os, cv2, torch, argparse
from glob import glob
from itertools import islice
from multiprocessing import Process, set_start_method
from pathlib import Path
from tqdm import tqdm
from insightface.app import FaceAnalysis

def chunked(it, size):
    it = iter(it)
    while (chunk := list(islice(it, size))):
        yield chunk

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path

def enlarge_bbox(bbox, enlargement_factor, img_width, img_height):
    """Enlarge bounding box and make it square"""
    x1, y1, x2, y2 = bbox
    width, height = x2 - x1, y2 - y1
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2

    # Calculate enlarged square size
    square_size = max(width, height) * enlargement_factor

    # Calculate square bbox coordinates
    new_x1 = max(0, int(center_x - square_size / 2))
    new_y1 = max(0, int(center_y - square_size / 2))
    new_x2 = min(img_width, int(center_x + square_size / 2))
    new_y2 = min(img_height, int(center_y + square_size / 2))

    # Ensure square after clamping
    actual_width, actual_height = new_x2 - new_x1, new_y2 - new_y1
    if actual_width != actual_height:
        min_size = min(actual_width, actual_height)
        new_x1 = max(0, int(center_x - min_size / 2))
        new_y1 = max(0, int(center_y - min_size / 2))
        new_x2 = min(img_width, new_x1 + min_size)
        new_y2 = min(img_height, new_y1 + min_size)

    return [new_x1, new_y1, new_x2, new_y2]

def detect_and_crop_image(img_path, app, output_dir, enlargement_factor, max_size):
    """Detect face and crop image in one step"""
    img = cv2.imread(img_path)
    if img is None:
        return False

    faces = app.get(img, max_num=0)
    if not faces:
        return False

    # Find best face
    best_face = None
    best_score = 0
    img_area = img.shape[0] * img.shape[1]

    for f in faces:
        bbox_area = (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        size_ratio = bbox_area / img_area
        combined_score = f.det_score * (1 + size_ratio)

        if combined_score > best_score:
            best_score = combined_score
            best_face = f

    if not best_face:
        return False

    # Enlarge and crop
    h, w = img.shape[:2]
    enlarged_bbox = enlarge_bbox(best_face.bbox, enlargement_factor, w, h)
    x1, y1, x2, y2 = enlarged_bbox

    cropped = img[y1:y2, x1:x2]
    if cropped.size == 0:
        return False

    # Resize if needed
    if max_size and (cropped.shape[0] != max_size or cropped.shape[1] != max_size):
        cropped = cv2.resize(cropped, (max_size, max_size),
                           interpolation=cv2.INTER_LANCZOS4 if max_size < cropped.shape[0] else cv2.INTER_CUBIC)

    # Save cropped image
    # output_path = output_dir / f"{Path(img_path).stem}.jpg"
    # cv2.imwrite(str(output_path), cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
    output_path = output_dir / f"{Path(img_path).stem}.png"
    cv2.imwrite(str(output_path), cropped)
    return True

def worker(gpu_id: int, image_paths, output_dir, enlargement_factor, max_size, batch: int = 32):
    """Worker function for GPU processing"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider"], batch_size=1)
    app.prepare(ctx_id=0, det_size=(640, 640))

    output_dir = ensure_dir(Path(output_dir))

    processed = 0
    for chunk in tqdm(chunked(image_paths, batch), desc=f"GPU{gpu_id}", position=gpu_id):
        for img_path in chunk:
            if detect_and_crop_image(img_path, app, output_dir, enlargement_factor, max_size):
                processed += 1

    print(f"[GPU{gpu_id}] Processed {processed}/{len(image_paths)} images")

def main():
    parser = argparse.ArgumentParser(description="Face detection and cropping for images")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0],
                        help="GPU IDs to use (default: [0])")
    parser.add_argument("--image_dir", type=str, default="./images",
                        help="Directory containing images")
    parser.add_argument("--output_dir", type=str, default="./cropped_images",
                        help="Directory to save cropped images")
    parser.add_argument("--enlargement_factor", type=float, default=1.6,
                        help="Factor to enlarge face bbox (default: 1.6)")
    parser.add_argument("--max_size", type=int, default=512,
                        help="Target size for cropped images (default: 512)")
    args = parser.parse_args()

    # Get image paths
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob(os.path.join(args.image_dir, '**', ext), recursive=True))
    image_paths = sorted(image_paths)

    if not image_paths:
        raise SystemExit(f"No images found in {args.image_dir}")

    print(f"🖼️  Found {len(image_paths)} images")

    # Verify GPUs
    gpu_ids = args.gpu_ids
    n_gpu_available = torch.cuda.device_count()
    if n_gpu_available == 0:
        raise SystemExit("No CUDA-visible GPU found.")

    for gpu_id in gpu_ids:
        if gpu_id >= n_gpu_available:
            raise SystemExit(f"GPU {gpu_id} not available. Only {n_gpu_available} GPUs found.")

    print(f"🚀 Using GPU IDs: {gpu_ids}")

    # Split work across GPUs
    splits = [image_paths[i::len(gpu_ids)] for i in range(len(gpu_ids))]

    set_start_method("spawn", force=True)
    procs = [Process(target=worker, args=(gpu_id, split, args.output_dir,
                                         args.enlargement_factor, args.max_size))
             for gpu_id, split in zip(gpu_ids, splits)]

    for p in procs:
        p.start()
    for p in procs:
        p.join()

    print("✅ Face detection and cropping completed!")

if __name__ == "__main__":
    main()