#!/usr/bin/env python
"""
crop_frames.py - Crop video frames using bbox information from detection JSON files
"""
import os
import cv2
import json
import argparse
import glob
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Process, set_start_method
from itertools import islice


def chunked(it, size):
    """Split iterable into chunks of given size"""
    it = iter(it)
    while (chunk := list(islice(it, size))):
        yield chunk


def ensure_dir(path: Path):
    """Create directory if it doesn't exist"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def enlarge_bbox(bbox, enlargement_factor, img_width, img_height):
    """
    Enlarge bounding box by the given factor and make it square while keeping it within image bounds
    
    Args:
        bbox: [x1, y1, x2, y2] format
        enlargement_factor: factor to enlarge bbox (e.g., 1.6)
        img_width, img_height: image dimensions
    
    Returns:
        enlarged square bbox [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = bbox
    
    # Calculate current width and height
    width = x2 - x1
    height = y2 - y1
    
    # Calculate center point
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    # Calculate enlarged dimensions
    new_width = width * enlargement_factor
    new_height = height * enlargement_factor
    
    # Make it square by using the maximum dimension
    square_size = max(new_width, new_height)
    
    # Calculate square bbox coordinates centered on the original center
    new_x1 = center_x - square_size / 2
    new_y1 = center_y - square_size / 2
    new_x2 = center_x + square_size / 2
    new_y2 = center_y + square_size / 2
    
    # Clamp to image bounds
    new_x1 = max(0, int(new_x1))
    new_y1 = max(0, int(new_y1))
    new_x2 = min(img_width, int(new_x2))
    new_y2 = min(img_height, int(new_y2))
    
    # After clamping, the bbox might not be perfectly square anymore
    # So we need to adjust to maintain square aspect ratio within bounds
    actual_width = new_x2 - new_x1
    actual_height = new_y2 - new_y1
    
    if actual_width != actual_height:
        # Make it square by using the smaller dimension (due to boundary constraints)
        min_size = min(actual_width, actual_height)
        
        # Recalculate centered square bbox with the constrained size
        new_x1 = max(0, int(center_x - min_size / 2))
        new_y1 = max(0, int(center_y - min_size / 2))
        new_x2 = min(img_width, new_x1 + min_size)
        new_y2 = min(img_height, new_y1 + min_size)
        
        # Final adjustment to ensure it fits within bounds
        if new_x2 > img_width:
            new_x1 = img_width - min_size
            new_x2 = img_width
        if new_y2 > img_height:
            new_y1 = img_height - min_size
            new_y2 = img_height
    
    return [new_x1, new_y1, new_x2, new_y2]


def pad_to_square(img, pad_color=(0, 0, 0)):
    """
    Pad image to make it square with centered content
    
    Args:
        img: input image
        pad_color: color for padding (default: black)
    
    Returns:
        square padded image with centered content
    """
    h, w = img.shape[:2]
    
    # If already square, return as is
    if h == w:
        return img
    
    # Calculate padding to center the content
    max_dim = max(h, w)
    
    # Calculate padding for height (vertical centering)
    total_pad_h = max_dim - h
    pad_top = total_pad_h // 2
    pad_bottom = total_pad_h - pad_top  # This ensures total equals total_pad_h
    
    # Calculate padding for width (horizontal centering)
    total_pad_w = max_dim - w
    pad_left = total_pad_w // 2
    pad_right = total_pad_w - pad_left  # This ensures total equals total_pad_w
    
    # Apply padding with perfect centering
    padded_img = cv2.copyMakeBorder(
        img,
        pad_top, pad_bottom,    # top, bottom
        pad_left, pad_right,    # left, right
        cv2.BORDER_CONSTANT,
        value=pad_color
    )
    
    return padded_img


def crop_video_frames(video_id, json_dir, video_dir, output_dir, enlargement_factor, max_size):
    """
    Crop all frames from a video using bbox information from JSON file
    
    Args:
        video_id: video identifier
        json_dir: directory containing detection JSON files
        video_dir: directory containing video frames
        output_dir: directory to save cropped frames
        enlargement_factor: factor to enlarge bbox
    """
    # Read JSON file
    json_path = Path(json_dir) / f"{video_id}.json"
    if not json_path.exists():
        print(f"JSON file not found: {json_path}")
        return
    
    with open(json_path, 'r') as f:
        detections = json.load(f)
    
    if not detections:
        print(f"No detections found for video: {video_id}")
        return
    
    # Get bbox from first detection (assuming one face per video)
    bbox = detections[0]['bbox']
    
    # Get all frame paths for this video
    video_frames_dir = Path(video_dir) / video_id
    if not video_frames_dir.exists():
        print(f"Video frames directory not found: {video_frames_dir}")
        return
    
    frame_paths = sorted(glob.glob(str(video_frames_dir / "*.jpg")))
    if not frame_paths:
        print(f"No frames found in: {video_frames_dir}")
        return
    
    # Create output directory for this video
    output_video_dir = ensure_dir(Path(output_dir) / video_id)
    
    # Process each frame
    for frame_path in tqdm(frame_paths, desc=f"Cropping {video_id}", leave=False):
        img = cv2.imread(frame_path)
        if img is None:
            print(f"Failed to read frame: {frame_path}")
            continue
        
        img_height, img_width = img.shape[:2]
        
        # Enlarge bbox to square
        enlarged_bbox = enlarge_bbox(bbox, enlargement_factor, img_width, img_height)
        x1, y1, x2, y2 = enlarged_bbox
        
        # Crop the frame
        cropped_frame = img[y1:y2, x1:x2]
        
        # Pad to square if needed (in case bbox wasn't perfectly square due to boundaries)
        square_frame = pad_to_square(cropped_frame)
        
        # Resize to 512x512 if larger, otherwise keep original size to save disk space
        h, w = square_frame.shape[:2]
        if h > max_size or w > max_size:
            square_frame = cv2.resize(square_frame, (max_size, max_size), interpolation=cv2.INTER_AREA)
            print(f"Resized {frame_path} to {max_size}x{max_size}")
        
        # Save cropped frame
        frame_name = Path(frame_path).name
        output_path = output_video_dir / frame_name
        cv2.imwrite(str(output_path), square_frame)


def worker(gpu_id, video_ids, json_dir, video_dir, output_dir, enlargement_factor, max_size=512):
    """Worker function for parallel processing"""
    for video_id in tqdm(video_ids, desc=f"Worker {gpu_id}", position=gpu_id):
        crop_video_frames(video_id, json_dir, video_dir, output_dir, enlargement_factor, max_size)


def main():
    parser = argparse.ArgumentParser(description="Crop video frames using bbox information from detection JSON files")
    parser.add_argument("--json_dir", type=str, default="detections_json",
                        help="Directory containing detection JSON files")
    parser.add_argument("--video_dir", type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/frames",
                        help="Directory containing video folders where each folder contains extracted frames")
    parser.add_argument("--output_dir", type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/cropped_frames",
                        help="Directory to save cropped frames while preserving the folder structure")
    parser.add_argument("--enlargement_factor", type=float, default=1.6,
                        help="Factor to enlarge bounding box (e.g., 1.6)")
    parser.add_argument("--video_list", type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/video_files.txt",
                        help="File containing video IDs to process (one per line)")
    parser.add_argument("--num_workers", type=int, default=32,
                        help="Number of parallel workers")
    parser.add_argument("--max_size", type=int, default=512,
                        help="Maximum size of cropped frames (e.g., 512)")
    
    args = parser.parse_args()
    
    # Get list of video IDs to process
    with open(args.video_list, 'r') as f:
        video_ids = [line.strip() for line in f.readlines()]
    
    print(f"Processing {len(video_ids)} videos with enlargement factor {args.enlargement_factor}")
    print(f"Output directory: {args.output_dir}")
    
    # Create output directory
    ensure_dir(Path(args.output_dir))
    
    # Split work across workers
    if args.num_workers > 1:
        splits = [video_ids[i::args.num_workers] for i in range(args.num_workers)]
        
        set_start_method("spawn", force=True)
        procs = [Process(target=worker, args=(i, split, args.json_dir, args.video_dir, args.output_dir, args.enlargement_factor, args.max_size))
                 for i, split in enumerate(splits)]
        
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    else:
        # Single worker mode
        worker(0, video_ids, args.json_dir, args.video_dir, args.output_dir, args.enlargement_factor, args.max_size)
    
    print("Cropping completed!")


if __name__ == "__main__":
    main() 