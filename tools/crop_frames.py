#!/usr/bin/env python
"""
crop_frames.py - Crop video frames using bbox information from detection JSON files
"""
import os
import cv2
import json
import argparse
import glob
import signal
import sys
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Process, Pool, Manager, set_start_method
from itertools import islice
import numpy as np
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

def chunked(it, size):
    """Split iterable into chunks of given size"""
    it = iter(it)
    while (chunk := list(islice(it, size))):
        yield chunk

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

def fast_get_frame_paths(video_dir, video_id):
    """
    Fast way to get frame paths using os.scandir instead of glob
    
    Args:
        video_dir: directory containing video folders
        video_id: video identifier
        
    Returns:
        list: sorted frame paths
    """
    video_frames_dir = Path(video_dir) / video_id
    if not video_frames_dir.exists():
        return []
    
    try:
        # Use os.scandir for faster directory traversal
        with os.scandir(video_frames_dir) as entries:
            frame_paths = [
                str(video_frames_dir / entry.name) 
                for entry in entries 
                if entry.is_file() and entry.name.lower().endswith('.jpg')
            ]
        return sorted(frame_paths)
    except Exception:
        return []

def validate_image(image_path, quick_check=True):
    """
    Validate if an image file is valid and not corrupted
    
    Args:
        image_path: path to image file
        quick_check: if True, only check file size and existence (much faster)
        
    Returns:
        bool: True if valid, False otherwise
    """
    try:
        # Quick validation - just check file existence and size
        if quick_check:
            if not os.path.exists(image_path):
                return False
            file_size = os.path.getsize(image_path)
            # Check if file size is reasonable (> 1KB and < 10MB)
            return 1024 < file_size < 10485760
        
        # Full validation - read the image (slower but more thorough)
        img = cv2.imread(str(image_path))
        if img is None:
            return False
        
        # Check if image has valid dimensions
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            return False
            
        # Check file size (should be > 0)
        if os.path.getsize(image_path) <= 0:
            return False
            
        return True
    except Exception:
        return False

def check_video_completion_fast(video_id, video_dir, output_dir):
    """
    Fast video completion check using optimized file operations
    
    Args:
        video_id: video identifier
        video_dir: directory containing video frames
        output_dir: directory containing cropped frames
        
    Returns:
        tuple: (is_complete, processed_frames, total_frames, resume_from_frame)
    """
    # Get input frames using fast method
    input_frames = fast_get_frame_paths(video_dir, video_id)
    total_frames = len(input_frames)
    
    if total_frames == 0:
        return False, 0, 0, 0
    
    # Check output directory
    output_video_dir = Path(output_dir) / video_id
    if not output_video_dir.exists():
        return False, 0, total_frames, 0
    
    # Fast validation using os.scandir
    valid_frames = 0
    last_valid_frame_idx = -1
    
    # Create mapping of frame names to indices
    input_frame_names = [Path(f).name for f in input_frames]
    
    # Check files in batches for better I/O performance
    for i, frame_name in enumerate(input_frame_names):
        output_frame_path = output_video_dir / frame_name
        
        if output_frame_path.exists() and validate_image(output_frame_path, quick_check=True):
            valid_frames += 1
            last_valid_frame_idx = i
        else:
            # Found first missing/invalid frame
            break
    
    is_complete = valid_frames == total_frames
    resume_from_frame = last_valid_frame_idx + 1 if last_valid_frame_idx >= 0 else 0
    
    return is_complete, valid_frames, total_frames, resume_from_frame

def check_video_completion_wrapper(args):
    """Wrapper for parallel processing of video completion check"""
    video_id, video_dir, output_dir = args
    return video_id, check_video_completion_fast(video_id, video_dir, output_dir)

def get_resume_status(video_ids, video_dir, output_dir):
    """
    Get resume status for all videos (parallelized for speed)
    
    Args:
        video_ids: list of video identifiers
        video_dir: directory containing video frames
        output_dir: directory containing cropped frames
        
    Returns:
        dict: video_id -> (is_complete, processed_frames, total_frames, resume_from_frame)
    """
    resume_status = {}
    completed_videos = []
    partial_videos = []
    new_videos = []
    
    print("🔍 Checking existing output files for resume...")
    
    # Use parallel processing for faster resume checking
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    # Prepare arguments for parallel processing
    check_args = [(video_id, video_dir, output_dir) for video_id in video_ids]
    
    # Process in parallel with progress bar
    with ThreadPoolExecutor(max_workers=min(24, len(video_ids))) as executor:
        futures = [executor.submit(check_video_completion_wrapper, args) for args in check_args]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Checking completion status"):
            video_id, (is_complete, processed, total, resume_from) = future.result()
            resume_status[video_id] = (is_complete, processed, total, resume_from)
            
            if is_complete:
                completed_videos.append(video_id)
            elif processed > 0:
                partial_videos.append(video_id)
            else:
                new_videos.append(video_id)
    
    print(f"\n📊 Resume Status Summary:")
    print(f"✅ Completed videos: {len(completed_videos)}")
    print(f"🔄 Partially processed videos: {len(partial_videos)}")
    print(f"🆕 New videos: {len(new_videos)}")
    
    if partial_videos:
        print(f"\n🔄 Partially processed videos will be resumed:")
        for video_id in partial_videos[:5]:  # Show first 5
            _, processed, total, resume_from = resume_status[video_id]
            print(f"  {video_id}: {processed}/{total} frames, resuming from frame {resume_from}")
        if len(partial_videos) > 5:
            print(f"  ... and {len(partial_videos) - 5} more")
    
    return resume_status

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

def pad_to_square_optimized(img, pad_color=(0, 0, 0)):
    """
    Optimized pad to square function using numpy operations
    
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
    pad_bottom = total_pad_h - pad_top
    
    # Calculate padding for width (horizontal centering)
    total_pad_w = max_dim - w
    pad_left = total_pad_w // 2
    pad_right = total_pad_w - pad_left
    
    # Use numpy pad for better performance while maintaining data type
    if len(img.shape) == 3:  # Color image
        padded_img = np.pad(img, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), 
                           mode='constant', constant_values=pad_color[0])
    else:  # Grayscale image
        padded_img = np.pad(img, ((pad_top, pad_bottom), (pad_left, pad_right)), 
                           mode='constant', constant_values=pad_color[0])
    
    # Ensure the output maintains the same data type as input
    return padded_img.astype(img.dtype)

def process_frame_optimized(frame_info):
    """
    Optimized frame processing with memory reuse and faster operations
    
    Args:
        frame_info: tuple of (frame_path, enlarged_bbox, output_path, max_size)
    
    Returns:
        tuple of (success, frame_path, output_path)
    """
    frame_path, enlarged_bbox, output_path, max_size = frame_info
    
    # Check for termination flag
    if TERMINATE_FLAG:
        return (False, frame_path, output_path)
    
    try:
        # Skip if output already exists and is valid (quick check for performance)
        if output_path.exists() and validate_image(output_path, quick_check=True):
            return (True, frame_path, output_path)
        
        # Read image with error handling
        img = cv2.imread(frame_path)
        if img is None:
            return (False, frame_path, output_path)
        
        # Extract bbox coordinates
        x1, y1, x2, y2 = enlarged_bbox
        
        # Crop the frame (numpy slicing is very fast)
        cropped_frame = img[y1:y2, x1:x2]
        
        # Fast check for empty crop
        if cropped_frame.size == 0:
            return (False, frame_path, output_path)
        
        # Pad to square if needed using optimized function
        square_frame = pad_to_square_optimized(cropped_frame)
        
        # Resize to max_size if larger using optimized parameters
        h, w = square_frame.shape[:2]
        if h > max_size or w > max_size:
            # Use INTER_AREA for downsampling (faster and better quality)
            square_frame = cv2.resize(square_frame, (max_size, max_size), interpolation=cv2.INTER_AREA)
        
        # Save with high quality (no quality compromise)
        success = cv2.imwrite(str(output_path), square_frame)
        return (success, frame_path, output_path)
        
    except Exception as e:
        print(f"Error processing frame {frame_path}: {e}")
        return (False, frame_path, output_path)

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

def crop_video_frames_optimized(video_id, json_data_or_dir, video_dir, output_dir, enlargement_factor, max_size, frame_workers=4, resume_from_frame=0, lazy_loading=False):
    """
    Optimized video frame cropping with batch operations and caching
    
    Args:
        video_id: video identifier
        json_data_or_dir: pre-loaded detection data (dict) or JSON directory (str) for lazy loading
        video_dir: directory containing video frames
        output_dir: directory to save cropped frames
        enlargement_factor: factor to enlarge bbox
        max_size: maximum size for resizing
        frame_workers: number of parallel workers for frame processing
        resume_from_frame: frame index to resume from (0 = start from beginning)
        lazy_loading: if True, load JSON files on demand instead of using pre-loaded cache
    """
    # Check for termination flag
    if TERMINATE_FLAG:
        return False
    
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
    
    # Get bbox from first detection (assuming one face per video)
    bbox = detections[0]['bbox']
    
    # Get frame paths using fast method
    frame_paths = fast_get_frame_paths(video_dir, video_id)
    if not frame_paths:
        print(f"No frames found for video: {video_id}")
        return False
    
    # Create output directory for this video
    output_video_dir = ensure_dir(Path(output_dir) / video_id)
    
    # Get image dimensions from first frame to calculate enlarged bbox once
    first_frame = cv2.imread(frame_paths[0])
    if first_frame is None:
        print(f"Failed to read first frame: {frame_paths[0]}")
        return False
    
    img_height, img_width = first_frame.shape[:2]
    
    # Calculate enlarged bbox once for all frames
    enlarged_bbox = enlarge_bbox(bbox, enlargement_factor, img_width, img_height)
    
    # Resume from specified frame index
    if resume_from_frame > 0:
        frame_paths = frame_paths[resume_from_frame:]
        print(f"🔄 Resuming {video_id} from frame {resume_from_frame}")
    
    # Prepare frame processing info
    frame_infos = []
    for frame_path in frame_paths:
        frame_name = Path(frame_path).name
        output_path = output_video_dir / frame_name
        frame_infos.append((frame_path, enlarged_bbox, output_path, max_size))
    
    # Process frames in parallel using optimized function
    success_count = 0
    total_frames = len(frame_infos)
    
    if total_frames == 0:
        print(f"✅ {video_id} already completed")
        return True
    
    # Use optimized thread pool settings
    with ThreadPoolExecutor(max_workers=frame_workers) as executor:
        # Submit all frame processing tasks
        future_to_frame = {executor.submit(process_frame_optimized, frame_info): frame_info for frame_info in frame_infos}
        
        # Process completed tasks with progress bar
        for future in tqdm(as_completed(future_to_frame), total=total_frames, desc=f"Processing {video_id}", leave=False):
            if TERMINATE_FLAG:
                print(f"🛑 Terminating processing for {video_id}")
                break
                
            success, frame_path, output_path = future.result()
            if success:
                success_count += 1
            else:
                print(f"Failed to process frame: {frame_path}")
    
    if not TERMINATE_FLAG:
        print(f"Successfully processed {success_count}/{total_frames} frames for video {video_id}")
    
    return success_count == total_frames

def worker_optimized(worker_id, video_ids, json_data_or_dir, video_dir, output_dir, enlargement_factor, max_size=512, frame_workers=4, resume_status=None, shared_stats=None, lazy_loading=False):
    """Optimized worker function with batch operations"""
    local_stats = {
        'processed': 0,
        'skipped': 0,
        'failed': 0,
        'terminated': 0
    }
    
    for i, video_id in enumerate(tqdm(video_ids, desc=f"Worker {worker_id}", position=worker_id)):
        if TERMINATE_FLAG:
            print(f"🛑 Worker {worker_id} terminating")
            local_stats['terminated'] += len(video_ids) - i
            break
        
        # Check if video is already complete
        if resume_status and video_id in resume_status:
            is_complete, processed, total, resume_from = resume_status[video_id]
            if is_complete:
                print(f"✅ Skipping {video_id} (already complete: {processed}/{total})")
                local_stats['skipped'] += 1
                continue
        else:
            resume_from = 0
        
        success = crop_video_frames_optimized(video_id, json_data_or_dir, video_dir, output_dir, enlargement_factor, max_size, frame_workers, resume_from, lazy_loading)
        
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
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of parallel workers for video processing")
    parser.add_argument("--frame_workers", type=int, default=4,
                        help="Number of parallel workers for frame processing within each video")
    parser.add_argument("--max_size", type=int, default=512,
                        help="Maximum size of cropped frames (e.g., 512)")
    parser.add_argument("--no_resume", action="store_true",
                        help="Disable resume functionality and start from scratch")
    parser.add_argument("--skip_resume_check", action="store_true",
                        help="Skip resume status checking (faster startup, but no resume info)")
    parser.add_argument("--lazy_json_loading", action="store_true",
                        help="Load JSON files on demand (lower memory usage for large datasets)")
    
    args = parser.parse_args()
    
    # Get list of video IDs to process
    with open(args.video_list, 'r') as f:
        video_ids = [line.strip() for line in f.readlines()]
    
    print(f"🎬 Processing {len(video_ids)} videos with enlargement factor {args.enlargement_factor}")
    print(f"⚡ Using {args.num_workers} video workers and {args.frame_workers} frame workers per video")
    print(f"📁 Output directory: {args.output_dir}")
    
    if args.skip_resume_check:
        print("🔄 Resume functionality: Enabled (status checking skipped for faster startup)")
    else:
        print(f"🔄 Resume functionality: {'Disabled' if args.no_resume else 'Enabled'}")
    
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
    
    # Check resume status
    resume_status = None
    total_videos_in_dataset = len(video_ids)
    previously_completed = 0
    
    if not args.no_resume and not args.skip_resume_check:
        resume_status = get_resume_status(video_ids, args.video_dir, args.output_dir)
        
        # Count previously completed videos
        previously_completed = sum(1 for vid in video_ids if resume_status.get(vid, (False, 0, 0, 0))[0])
        
        # Filter out completed videos
        remaining_videos = [vid for vid in video_ids if not resume_status.get(vid, (False, 0, 0, 0))[0]]
        print(f"📋 Remaining videos to process: {len(remaining_videos)}")
        video_ids = remaining_videos
        
        if len(video_ids) == 0:
            print("🎉 All videos are already completed!")
            return
    elif args.skip_resume_check and not args.no_resume:
        print("⚠️  Resume status checking skipped - individual frame skipping still enabled")
        resume_status = {}
    
    # Initialize statistics tracking
    manager = Manager()
    shared_stats = manager.dict({
        'processed': 0,
        'skipped': 0,
        'failed': 0,
        'terminated': 0
    })
    
    # Split work across workers
    if args.num_workers > 1:
        splits = [video_ids[i::args.num_workers] for i in range(args.num_workers)]
        
        set_start_method("spawn", force=True)
        procs = [Process(target=worker_optimized, args=(i, split, json_data_or_dir, args.video_dir, args.output_dir, args.enlargement_factor, args.max_size, args.frame_workers, resume_status, shared_stats, lazy_loading))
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
        local_stats = worker_optimized(0, video_ids, json_data_or_dir, args.video_dir, args.output_dir, args.enlargement_factor, args.max_size, args.frame_workers, resume_status, shared_stats, lazy_loading)
    
    # Display final statistics
    print("\n" + "="*60)
    print("📊 FINAL PROCESSING STATISTICS")
    print("="*60)
    print(f"📁 Total videos in dataset: {total_videos_in_dataset}")
    print(f"✅ Successfully processed (this run): {shared_stats['processed']} videos")
    print(f"🔄 Previously completed (resumed): {previously_completed} videos")
    print(f"⏭️  Skipped (already complete): {shared_stats['skipped']} videos")
    print(f"❌ Failed: {shared_stats['failed']} videos")
    if shared_stats['terminated'] > 0:
        print(f"🛑 Terminated early: {shared_stats['terminated']} videos")
    
    # Calculate overall completion status
    total_completed = shared_stats['processed'] + previously_completed
    total_attempted_this_run = shared_stats['processed'] + shared_stats['failed']
    
    print(f"📈 Overall completion: {total_completed}/{total_videos_in_dataset} videos ({(total_completed/total_videos_in_dataset)*100:.1f}%)")
    
    if total_attempted_this_run > 0:
        success_rate_this_run = (shared_stats['processed'] / total_attempted_this_run) * 100
        print(f"📊 Success rate (this run): {success_rate_this_run:.1f}%")
    
    print("="*60)
    
    if TERMINATE_FLAG:
        print("🛑 Process terminated gracefully. You can resume by running the same command again.")
    else:
        if shared_stats['failed'] > 0:
            print(f"⚠️  Cropping completed with {shared_stats['failed']} failures. Check logs above for details.")
        else:
            print("🎉 Cropping completed successfully!")

if __name__ == "__main__":
    main() 