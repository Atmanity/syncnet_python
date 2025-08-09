#!/usr/bin/env python
"""
crop_video.py - Crop videos using bbox information from detection JSON files

This script processes videos in parallel using multiprocessing to crop faces based on
bounding box coordinates from detection JSON files.

INPUT FORMAT:
- Detection JSON files: Array format with required fields:
  * "path": "/full/path/to/video.mp4"
  * "bbox": [x1, y1, x2, y2] (face bounding box coordinates)
- Video files: Original videos referenced in the JSON detection files

COMMAND USAGE:
# HDTF
PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_HDTF_new/ \
                     --data_root /mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/HDTF/clipped_segments \
                     --output_dir /mnt/disk/video_data/HDTF/clipped_segments_cropped_highres \
                     --enlargement_factor 1.6 \
                     --max_size 512 \
                     --num_workers 12 \
                     --lazy_json_loading
# RAVDESS
PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_HDTF_new/ \
                     --data_root /mnt/wwn-0x5002538f34a0a7de/data/RAVDESS \
                     --output_dir  /mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/cropped_highres_new \
                     --enlargement_factor 1.6 \
                     --max_size 512 \
                     --num_workers 12 \
                     --lazy_json_loading

# TheSkinDeep
PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_TheSkinDeep/ \
                     --data_root /mnt/wd1/data/youtube/the_skin_deep \
                     --output_dir  /data/TheSkinDeep/cropped_highres \
                     --enlargement_factor 1.6 \
                     --max_size 512 \
                     --num_workers 12 \
                     --lazy_json_loading

# PsychologyIs
PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_PsychologyIs/ \
                     --data_root /mnt/wd1/data/youtube/psychology_is \
                     --output_dir  /data/PsychologyIs/cropped_highres \
                     --enlargement_factor 1.6 \
                     --max_size 512 \
                     --num_workers 12 \
                     --lazy_json_loading

# AmplifyMeHub
PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_AmplifyMeHub/ \
                     --data_root /mnt/wd1/data/youtube/amplify_me_hub \
                     --output_dir  /data/AmplifyMeHub/cropped_highres \
                     --enlargement_factor 1.6 \
                     --max_size 512 \
                     --num_workers 12 \
                     --lazy_json_loading

# TheWellnessTheory
PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_TheWellnessTheory/ \
                     --data_root /mnt/wd1/data/youtube/the_wellness_theory \
                     --output_dir  /data/TheWellnessTheory/cropped_highres \
                     --enlargement_factor 1.6 \
                     --max_size 512 \
                     --num_workers 12 \
                     --lazy_json_loading

# Hallo3
PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_Hallo3/ \
                     --data_root /mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/videos/ \
                     --output_dir  /mnt/disk/video_data/Hallo3/cropped_highres \
                     --enlargement_factor 1.6 \
                     --max_size 512 \
                     --num_workers 12 \
                     --lazy_json_loading

# RealTalk
PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_RealTalk/ \
                     --data_root /mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped_highres_2.5/ \
                     --output_dir /mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped_highres_2.5_cropagain \
                     --enlargement_factor 1.6 \
                     --max_size 512 \
                     --num_workers 12 \
                     --lazy_json_loading

OUTPUT:
- Cropped videos with face regions enlarged by specified factor
- Square aspect ratio maintained with specified max_size
- High-quality H.264 encoding (CRF 0, veryslow preset)
- Preserves original directory structure in output

ARGUMENTS:
- --json_dir: Directory containing detection JSON files
- --data_root: Root directory to preserve relative paths in output structure
- --output_dir: Directory to save cropped videos
- --enlargement_factor: Factor to enlarge bounding box (default: 1.6)
- --max_size: Target size for cropped videos in pixels (default: 512)
- --num_workers: Number of parallel processing workers (default: 8)
- --lazy_json_loading: Load JSON files on-demand (for large datasets)
"""
import os
import cv2
import json
import argparse
import signal
import sys
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Process, Manager, set_start_method
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

# Global flag for graceful termination
TERMINATE_FLAG = False

def signal_handler(signum, frame):
    """Handle termination signals gracefully"""
    global TERMINATE_FLAG
    print(f"\n🛑 Received signal {signum}. Initiating graceful shutdown...")
    print("💾 Current video processing will complete, then program will exit.")
    print("🔄 You can resume later using the same command.")
    TERMINATE_FLAG = True

def setup_signal_handlers():
    """Setup signal handlers for graceful termination"""
    signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # Kill signal

def ensure_dir(path: Path):
    """Create directory if it doesn't exist"""
    path.mkdir(parents=True, exist_ok=True)
    return path

def batch_load_json_files(json_dir, video_ids):
    """
    Load all JSON files at once for better performance

    Args:
        json_dir: directory containing JSON files
        video_ids: list of video identifiers

    Returns:
        dict: video_id -> detection data
    """
    json_data = {}
    json_dir_path = Path(json_dir)

    print("📋 Loading detection JSON files...")

    def load_single_json(video_id):
        json_path = json_dir_path / f"{video_id}.json"
        if json_path.exists():
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                return video_id, data
            except Exception as e:
                print(f"Error loading {json_path}: {e}")
                return video_id, None
        return video_id, None

    # Load JSONs in parallel
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(load_single_json, video_id) for video_id in video_ids]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Loading JSON files"):
            video_id, data = future.result()
            json_data[video_id] = data

    loaded_count = sum(1 for data in json_data.values() if data is not None)
    print(f"📋 Loaded {loaded_count}/{len(video_ids)} JSON files")

    return json_data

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

def load_single_json_lazy(json_dir, video_id):
    """
    Load a single JSON file on demand (memory-efficient for large datasets)

    Args:
        json_dir: directory containing JSON files
        video_id: video identifier

    Returns:
        detection data or None
    """
    json_path = Path(json_dir) / f"{video_id}.json"
    if not json_path.exists():
        return None

    try:
        with open(json_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {json_path}: {e}")
        return None

def crop_video(
    video_id,
    json_data_or_dir,
    data_root,
    output_dir,
    enlargement_factor,
    max_size,
    lazy_loading=False):

    # Get detection data (either from cache or load on demand)
    if lazy_loading:
        detections = load_single_json_lazy(json_data_or_dir, video_id)
        if detections is None:
            print(f"No detection data found for video: {video_id}")
            return False
    else:
        # Use pre-loaded cache
        if video_id not in json_data_or_dir or json_data_or_dir[video_id] is None:
            print(f"No detection data found for video: {video_id}")
            return False
        detections = json_data_or_dir[video_id]

    if not detections:
        print(f"No detections found for video: {video_id}")
        return False

    # Get the video path
    video_path = detections[0]['path']
    video_path_obj = Path(video_path)

    # Calculate relative path from data_root to preserve directory structure
    try:
        # Try to find relative path from data_root
        data_root_path = Path(data_root).resolve()
        video_path_resolved = video_path_obj.resolve()
        relative_path = video_path_resolved.relative_to(data_root_path)
        output_video_path = Path(output_dir) / relative_path
    except ValueError:
        # If video path is not under data_root, use just the filename
        print(f"Warning: Video path {video_path} is not under data_root {data_root}")
        output_video_path = Path(output_dir) / video_path_obj.name

    # Get bbox from first detection (assuming one face per video)
    bbox = detections[0]['bbox']
    # Get the video height and width
    vid = cv2.VideoCapture(video_path)
    vid_height, vid_width = vid.get(cv2.CAP_PROP_FRAME_HEIGHT), vid.get(cv2.CAP_PROP_FRAME_WIDTH)

    # Calculate enlarged bbox once for all frames
    enlarged_bbox = enlarge_bbox(bbox, enlargement_factor, vid_width, vid_height)
    output_video_dir = ensure_dir(output_video_path.parent)

    # Using FFMPEG to crop the video
    success = True
    try:
        crop_w = int(enlarged_bbox[2] - enlarged_bbox[0])
        crop_h = int(enlarged_bbox[3] - enlarged_bbox[1])
        # Determine if scaling is needed
        scale_filter = ""
        # Use max_size as the target size if provided
        if max_size is not None and (crop_w != max_size or crop_h != max_size):
            # If either dimension is larger, it's downscaling; else upscaling
            if crop_w > max_size or crop_h > max_size:
                interp_flag = 'lanczos'  # Downscaling
            else:
                interp_flag = 'bicubic'  # Upscaling
            scale_filter = f",scale={max_size}:{max_size}:flags={interp_flag}"
        # Always set output fps to 25
        vf_str = f"crop={crop_w}:{crop_h}:{enlarged_bbox[0]}:{enlarged_bbox[1]}{scale_filter}"
        # Use high quality settings: CRF 1 (near-lossless), veryslow preset for better compression  
        cmd = f"ffmpeg -i \"{video_path}\" -vf \"{vf_str}\" -r 25 -c:v libx264 -crf 1 -preset veryslow -tune film -pix_fmt yuv420p -ac 1 -ar 16000 -b:a 64k  \"{output_video_path}\""

        result = subprocess.run(cmd,
                       shell=True,
                       input="y\n",  # If the output file already exists, ffmpeg will ask for confirmation to overwrite it
                       text=True,
                       capture_output=True)
        
        if result.returncode != 0:
            print(f"FFmpeg failed for {video_path_obj.stem}:")
            print(f"Command: {cmd}")
            print(f"Error: {result.stderr}")
            success = False
    except Exception as e:
        success = False
        print(f"Exception during ffmpeg cropping for {video_path_obj.stem}: {e}")
        raise RuntimeError(f"Error occurred during ffmpeg cropping: {e}")

    return success

def worker_optimized(
    worker_id,
    video_ids,
    json_data_or_dir,
    data_root,
    output_dir,
    enlargement_factor,
    max_size=512,
    shared_stats=None,
    lazy_loading=False):

    """Optimized worker function for video processing"""
    local_stats = {
        'processed': 0,
        'failed': 0,
        'terminated': 0
    }

    for i, video_id in enumerate(tqdm(video_ids, desc=f"Worker {worker_id}", position=worker_id)):
        if TERMINATE_FLAG:
            print(f"🛑 Worker {worker_id} terminating")
            local_stats['terminated'] += len(video_ids) - i
            break

        success = crop_video(video_id, json_data_or_dir, data_root, output_dir, enlargement_factor, max_size, lazy_loading)

        if success:
            local_stats['processed'] += 1
        else:
            local_stats['failed'] += 1
            print(f"❌ Failed to process video: {video_id}")

    # Update shared statistics if provided
    if shared_stats is not None:
        for key, value in local_stats.items():
            shared_stats[key] += value

    return local_stats

def main():
    # Setup signal handlers for graceful termination
    setup_signal_handlers()

    parser = argparse.ArgumentParser(description="Crop videos using bbox information from detection JSON files")
    parser.add_argument("--json_dir",
                        type=str,
                        default="detections_json_wellness",
                        help="Directory containing detection JSON files")
    parser.add_argument("--data_root",
                        type=str,
                        default='/mnt/wd1/data/youtube/the_wellness_theory',
                        help="Directory containing video folders where each folder contains videos. This directory is the 'right before the batch folders' one. For example, if the data is in /mnt/wd1/data/youtube/the_wellness_theory/batch_000/xxxx/segment/listening/xxxx.mp4, then the data_root is /mnt/wd1/data/youtube/the_wellness_theory")
    parser.add_argument("--output_dir",
                        type=str,
                        default='/home/zliao/Data',
                        help="Directory to save cropped videos while preserving the folder structure")
    parser.add_argument("--enlargement_factor",
                        type=float,
                        default=1.6,
                        help="Factor to enlarge bounding box (e.g., 1.6)")
    parser.add_argument("--num_workers",
                        type=int,
                        default=8,
                        help="Number of parallel workers for video processing")
    parser.add_argument("--max_size",
                        type=int,
                        default=512,
                        help="Maximum size of cropped videos (e.g., 512)")
    parser.add_argument("--force_square",
                        action="store_true",
                        help="Force output to exactly 512x512 pixels (overrides max_size)")
    parser.add_argument("--lazy_json_loading",
                        action="store_true",
                        help="Load JSON files on demand (lower memory usage for large datasets)")

    args = parser.parse_args()

    # Get list of video IDs to process
    video_ids = [x.stem for x in Path(args.json_dir).glob('*.json')]

    print(f"🎬 Processing {len(video_ids)} videos with enlargement factor {args.enlargement_factor}")
    print(f"⚡ Using {args.num_workers} video workers")
    print(f"📁 Output directory: {args.output_dir}")

    # Create output directory
    ensure_dir(Path(args.output_dir))

    # Handle JSON loading strategy based on dataset size and user preference
    if args.lazy_json_loading:
        print("💾 Using lazy JSON loading (low memory usage)")
        json_data_or_dir = args.json_dir
        lazy_loading = True
    else:
        # Estimate memory usage
        estimated_memory_mb = len(video_ids) * 2 / 1000  # ~2KB per JSON file
        if estimated_memory_mb > 500:  # > 500MB
            print(f"⚠️  Large dataset detected: ~{estimated_memory_mb:.0f}MB estimated memory usage")
            print("💡 Consider using --lazy_json_loading for lower memory usage")

        # Batch load all JSON files for better performance
        json_data_or_dir = batch_load_json_files(args.json_dir, video_ids)
        lazy_loading = False

    # Initialize statistics tracking
    manager = Manager()
    shared_stats = manager.dict({
        'processed': 0,
        'failed': 0,
        'terminated': 0
    })

    # Split work across workers
    if args.num_workers > 1:
        splits = [video_ids[i::args.num_workers] for i in range(args.num_workers)]

        set_start_method("spawn", force=True)
        procs = [Process(target=worker_optimized, args=(
            i,
            split,
            json_data_or_dir,
            args.data_root,
            args.output_dir,
            args.enlargement_factor,
            args.max_size,
            shared_stats,
            lazy_loading))
        for i, split in enumerate(splits)]

        for p in procs:
            p.start()

        try:
            for p in procs:
                p.join()
        except KeyboardInterrupt:
            print("\n🛑 Graceful shutdown requested...")
            for p in procs:
                p.terminate()
            for p in procs:
                p.join()
    else:
        # Single worker mode
        local_stats = worker_optimized(
            0,
            video_ids,
            json_data_or_dir,
            args.data_root,
            args.output_dir,
            args.enlargement_factor,
            args.max_size,
            shared_stats,
            lazy_loading
        )

    # Display final statistics
    print("\n" + "="*60)
    print("📊 FINAL PROCESSING STATISTICS")
    print("="*60)
    print(f"📁 Total videos in dataset: {len(video_ids)}")
    print(f"✅ Successfully processed: {shared_stats['processed']} videos")
    print(f"❌ Failed: {shared_stats['failed']} videos")
    if shared_stats['terminated'] > 0:
        print(f"🛑 Terminated early: {shared_stats['terminated']} videos")

    # Calculate success rate
    total_attempted = shared_stats['processed'] + shared_stats['failed']
    if total_attempted > 0:
        success_rate = (shared_stats['processed'] / total_attempted) * 100
        print(f"📊 Success rate: {success_rate:.1f}%")

    print("="*60)

    if TERMINATE_FLAG:
        print("🛑 Process terminated gracefully. You can resume by running the same command again.")
    else:
        if shared_stats['failed'] > 0:
            print(f"⚠️  Video cropping completed with {shared_stats['failed']} failures. Check logs above for details.")
        else:
            print("🎉 Video cropping completed successfully!")

if __name__ == "__main__":
    main()
