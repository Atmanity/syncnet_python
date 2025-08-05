import json
import cv2
import numpy as np
import subprocess
import argparse
import signal
import sys
import os
from pathlib import Path
from crop_video import ensure_dir
from typing import List, Tuple, Dict, Optional, Any
from tqdm import tqdm
from multiprocessing import Process, Manager, set_start_method
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
import tempfile
import shlex

# Global flags for graceful termination
TERMINATE_FLAG = False
FORCE_TERMINATE_FLAG = False
active_processes = []  # Track active FFmpeg processes for immediate termination

def enlarge_bbox(bbox, enlargement_factor, img_width, img_height):
    """
    Enlarge bounding box by the given factor and make it square, maintaining full enlargement.
    When bbox extends beyond image bounds, padding information is returned for later processing.

    Args:
        bbox: [x1, y1, x2, y2] format
        enlargement_factor: factor to enlarge bbox (e.g., 1.6)
        img_width, img_height: image dimensions

    Returns:
        tuple: (enlarged_bbox, padding_info)
        - enlarged_bbox: [x1, y1, x2, y2] (may extend beyond image bounds)
        - padding_info: dict with padding details for ffmpeg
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

    # Calculate padding needed if bbox extends beyond image bounds
    pad_left = max(0, -new_x1)
    pad_top = max(0, -new_y1)
    pad_right = max(0, new_x2 - img_width)
    pad_bottom = max(0, new_y2 - img_height)

    # Adjust bbox coordinates to account for padding
    # If we pad, the bbox coordinates need to be shifted
    adjusted_x1 = new_x1 + pad_left
    adjusted_y1 = new_y1 + pad_top
    adjusted_x2 = new_x2 + pad_left
    adjusted_y2 = new_y2 + pad_top

    # Create padding info for ffmpeg
    padding_info = {
        'needs_padding': pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0,
        'pad_left': int(pad_left),
        'pad_top': int(pad_top),
        'pad_right': int(pad_right),
        'pad_bottom': int(pad_bottom),
        'padded_width': int(img_width + pad_left + pad_right),
        'padded_height': int(img_height + pad_top + pad_bottom)
    }

    enlarged_bbox = [int(adjusted_x1), int(adjusted_y1), int(adjusted_x2), int(adjusted_y2)]

    return enlarged_bbox, padding_info

def signal_handler(signum, frame):
    """Handle termination signals with two-stage shutdown"""
    global TERMINATE_FLAG, FORCE_TERMINATE_FLAG, active_processes

    if not TERMINATE_FLAG:
        # First Ctrl+C: Graceful shutdown
        print(f"\n🛑 Received signal {signum}. Initiating graceful shutdown...")
        print("💾 Current clip processing will complete, then program will exit.")
        print("🔄 Press Ctrl+C again for immediate termination (may lose current progress)")
        print("🔄 You can resume later using the same command.")
        TERMINATE_FLAG = True
    else:
        # Second Ctrl+C: Force terminate
        print(f"\n💥 Force termination requested. Killing active processes...")
        FORCE_TERMINATE_FLAG = True

        # Kill all active FFmpeg processes immediately
        for process in active_processes:
            try:
                if process.poll() is None:  # Process is still running
                    print(f"🔪 Terminating FFmpeg process {process.pid}")
                    process.terminate()
            except:
                pass

        # Give processes 2 seconds to terminate gracefully, then kill
        import time
        time.sleep(2)
        for process in active_processes:
            try:
                if process.poll() is None:
                    print(f"💀 Force killing FFmpeg process {process.pid}")
                    process.kill()
            except:
                pass

        print("💥 Force termination complete. Some video files may be incomplete.")
        sys.exit(1)

def setup_signal_handlers():
    """Setup signal handlers for graceful termination"""
    signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # Kill signal

def batch_load_realtalk_json_files(json_dir, video_ids):
    """
    Load all RealTalk JSON files at once for better performance

    Args:
        json_dir: directory containing JSON files
        video_ids: list of video identifiers

    Returns:
        dict: video_id -> detection data
    """
    json_data = {}
    json_dir_path = Path(json_dir)

    print("📋 Loading RealTalk JSON files...")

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

def load_single_realtalk_json_lazy(json_dir, video_id):
    """
    Load a single RealTalk JSON file on demand (memory-efficient for large datasets)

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

def check_realtalk_video_completion_fast(video_id, output_dir):
    """
    Fast video completion check for RealTalk cropped clips

    Args:
        video_id: video identifier
        output_dir: directory containing cropped clips

    Returns:
        tuple: (is_complete, processed_clips, total_clips_found)
    """
    # Check output directory for this video
    output_video_dir = Path(output_dir) / video_id
    if not output_video_dir.exists():
        return False, 0, 0

    # Count existing clip files
    try:
        with os.scandir(output_video_dir) as entries:
            clip_files = [
                entry.name for entry in entries
                if entry.is_file() and entry.name.lower().endswith('.mp4')
            ]
        processed_clips = len(clip_files)
    except Exception:
        processed_clips = 0

    # For completion check, we assume any existing clips means partial processing
    # Full completion check would require processing the JSON to know expected clip count
    is_complete = False  # We'll be conservative and always process

    return is_complete, processed_clips, processed_clips

def check_realtalk_video_completion_wrapper(args):
    """Wrapper for parallel processing of video completion check"""
    video_id, output_dir = args
    return video_id, check_realtalk_video_completion_fast(video_id, output_dir)

def get_realtalk_resume_status(video_ids, output_dir):
    """
    Get resume status for all RealTalk videos (parallelized for speed)

    Args:
        video_ids: list of video identifiers
        output_dir: directory containing cropped clips

    Returns:
        dict: video_id -> (is_complete, processed_clips, total_clips_found)
    """
    resume_status = {}
    completed_videos = []
    partial_videos = []
    new_videos = []

    print("🔍 Checking existing output files for resume...")

    # Prepare arguments for parallel processing
    check_args = [(video_id, output_dir) for video_id in video_ids]

    # Process in parallel with progress bar
    with ThreadPoolExecutor(max_workers=min(24, len(video_ids))) as executor:
        futures = [executor.submit(check_realtalk_video_completion_wrapper, args) for args in check_args]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Checking completion status"):
            video_id, (is_complete, processed, total) = future.result()
            resume_status[video_id] = (is_complete, processed, total)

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
        print(f"\n🔄 Partially processed videos found:")
        for video_id in partial_videos[:5]:  # Show first 5
            _, processed, total = resume_status[video_id]
            print(f"  {video_id}: {processed} clips found")
        if len(partial_videos) > 5:
            print(f"  ... and {len(partial_videos) - 5} more")

    return resume_status


def process_realtalk_json(json_data: Dict[str, Any]) -> Tuple[List[int], List[Optional[List[float]]], List[Optional[float]]]:
    """
    Process RealTalk JSON data to extract speaker and listener information.

    Args:
        json_data: Dictionary containing frame-wise data with speaker and bbox information

    Returns:
        Tuple containing:
        - curr_speaker_list: List of speaker IDs (p0|p1|None)
        - listener_bbox_list: List of listener bounding boxes
        - listener_scores_list: List of listener scores
    """
    frame_keys = sorted([int(k) for k in json_data.keys() if k.isdigit()])
    num_frames = len(frame_keys)

    curr_speaker_list = []
    listener_bbox_list = []
    listener_scores_list = []

    for frame_idx in frame_keys:
        frame_data = json_data[str(frame_idx)]

        # Extract current speaker
        current_speaker = frame_data.get("current_speaker")
        curr_speaker_list.append(current_speaker)

        # Extract listener information (the non-speaking person)
        people = frame_data.get("people", {})
        listener_bbox = None
        listener_score = None

        if current_speaker in ["p0", "p1"]:
            # Listener is the other person
            listener_key = "p1" if current_speaker == "p0" else "p0"
            if listener_key in people:
                listener_data = people[listener_key]
                listener_bbox = listener_data.get("bbox")
                listener_score = listener_data.get("score")

        listener_bbox_list.append(listener_bbox)
        listener_scores_list.append(listener_score)

    # print(f"listener_bbox_list: {listener_bbox_list}")
    # print(f"listener_scores_list: {listener_scores_list}")
    return curr_speaker_list, listener_bbox_list, listener_scores_list


def extract_listener_clips(
    curr_speaker_list: List[int],
    listener_bbox_list: List[Optional[List[float]]],
    listener_scores_list: List[Optional[float]],
    min_clip_length: int = 60
) -> Tuple[Dict[int, List[List[float]]], Dict[int, Tuple[int, int]], Dict[int, List[float]]]:
    """
    Extract the longest possible listener clips during continuous speaker periods from video frame data.

    Creates variable-length clips that span the entire duration when:
    - The same person is speaking continuously
    - The listener's bounding box remains stable (IoU >= 0.5 between consecutive frames)
    - The clip is at least min_clip_length frames long (filters out very short clips)

    Args:
        curr_speaker_list: List of speaker IDs for each frame (0=p0, 1=p1, 2=None)
        listener_bbox_list: List of listener bounding boxes for each frame (can contain None)
        listener_scores_list: List of listener scores for each frame (can contain None)
        min_clip_length: Minimum length of each clip in frames (default: 60)

    Returns:
        Tuple containing:
        - clip_idx_to_bbox: Dict mapping clip index to list of listener bboxes
        - clip_idx_to_frame: Dict mapping clip index to (start_frame, end_frame) tuple
        - clip_idx_to_scores: Dict mapping clip index to list of listener scores
    """
    num_frame = len(curr_speaker_list)

    # Initialize tracking variables
    curr_clip_len = 0
    prev_speaker = None
    clip_cnt = 0
    clip_bbox_list = []
    clip_scores_list = []

    # Initialize result dictionaries
    clip_idx_to_bbox = {}
    clip_idx_to_frame = {}
    clip_idx_to_scores = {}

    for frame_idx in range(num_frame):
        curr_speaker = curr_speaker_list[frame_idx]

        # Continue building clip if same speaker and not None
        if curr_speaker == prev_speaker and curr_speaker is not None:
            # Check if we have valid listener data for this frame
            if (listener_bbox_list[frame_idx] is not None and
                listener_scores_list[frame_idx] is not None):

                # Check if bbox doesn't change abruptly compared to previous frame using IoU
                current_bbox = listener_bbox_list[frame_idx]
                bbox_iou_ok = True

                if len(clip_bbox_list) > 0:  # If we have a previous bbox to compare
                    prev_bbox = clip_bbox_list[-1]

                    # Calculate IoU between current and previous bbox
                    iou = calculate_iou(current_bbox, prev_bbox)

                    # Check if IoU is above threshold (0.5 indicates good overlap)
                    bbox_iou_ok = iou >= 0.5  # Require at least 50% overlap

                if bbox_iou_ok:
                    curr_clip_len += 1
                    clip_bbox_list.append(listener_bbox_list[frame_idx])
                    clip_scores_list.append(listener_scores_list[frame_idx])
                else:
                    # Bbox changed too abruptly (low IoU), reset current clip
                    curr_clip_len = 0
                    clip_bbox_list = []
                    clip_scores_list = []
        else:
            # Speaker changed or is None, reset current clip
            if curr_clip_len > min_clip_length:
                clip_idx_to_bbox[clip_cnt] = clip_bbox_list.copy()
                clip_idx_to_frame[clip_cnt] = (frame_idx - curr_clip_len, frame_idx)
                clip_idx_to_scores[clip_cnt] = clip_scores_list.copy()
                clip_cnt += 1

            # Reset for next clip
            # clip_cnt += 1 # buggy, but works. Keep it here for reproducibility.
            curr_clip_len = 0
            clip_bbox_list = []
            clip_scores_list = []

        prev_speaker = curr_speaker

    # Handle the final clip if video ends while someone is speaking
    if curr_clip_len > min_clip_length:
        clip_idx_to_bbox[clip_cnt] = clip_bbox_list.copy()
        clip_idx_to_frame[clip_cnt] = (num_frame - curr_clip_len, num_frame)
        clip_idx_to_scores[clip_cnt] = clip_scores_list.copy()

    return clip_idx_to_bbox, clip_idx_to_frame, clip_idx_to_scores

def calculate_iou(bbox1, bbox2):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.

    Args:
        bbox1, bbox2: List of [x1, y1, x2, y2] coordinates

    Returns:
        float: IoU value between 0 and 1
    """
    # Calculate intersection coordinates
    x1_inter = max(bbox1[0], bbox2[0])
    y1_inter = max(bbox1[1], bbox2[1])
    x2_inter = min(bbox1[2], bbox2[2])
    y2_inter = min(bbox1[3], bbox2[3])

    # Check if there's any intersection
    if x1_inter >= x2_inter or y1_inter >= y2_inter:
        return 0.0

    # Calculate intersection area
    intersection_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)

    # Calculate areas of both bounding boxes
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])

    # Calculate union area
    union_area = area1 + area2 - intersection_area

    # Avoid division by zero
    if union_area == 0:
        return 0.0

    return intersection_area / union_area

def crop_video_realtalk(
    video_path,
    output_dir,
    clip_idx_to_bbox: Dict[int, List[List[float]]],
    clip_idx_to_frame: Dict[int, Tuple[int, int]],
    clip_idx_to_scores: Dict[int, List[float]],
    enlargement_factor: float = 1.6,
    max_size: int = 512,
    frame_workers: int = 4,
    resume_from_frame: int = 0,
    lazy_loading: bool = False
):
    video_id = Path(video_path).stem.split('.')[0]

    # Check if video file exists
    if not Path(video_path).exists():
        raise RuntimeError(f"Video file does not exist: {video_path}")

    # Get the video height and width using cv2
    vid = cv2.VideoCapture(video_path)

    if not vid.isOpened():
        vid.release()
        raise RuntimeError(f"Failed to open video file: {video_path}")

    vid_width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = vid.get(cv2.CAP_PROP_FPS)

    vid.release()

    print(f"Video info - Width: {vid_width}, Height: {vid_height}, Frames: {frame_count}, FPS: {fps}")

    if vid_width == 0 or vid_height == 0:
        raise RuntimeError(f"Got invalid video dimensions: {vid_width}x{vid_height}. "
                         f"This might be due to codec issues or corrupted video file.")

    for clip_idx, bbox_list in clip_idx_to_bbox.items():
        first_frame, last_frame = clip_idx_to_frame[clip_idx]
        scores = clip_idx_to_scores[clip_idx]
        enlarged_bbox, padding_info = enlarge_bbox(bbox_list[0], enlargement_factor, vid_width, vid_height)

        # Create output directory for this video
        output_video_path = Path(output_dir) / video_id / f"{clip_idx:04d}.mp4"
        output_video_dir = ensure_dir(output_video_path.parent)
        output_video_dir.mkdir(parents=True, exist_ok=True)
        scores_dir = ensure_dir(output_video_path.parent / "scores")
        scores_dir.mkdir(parents=True, exist_ok=True)

        print(f"clip_idx: {clip_idx}. first_frame: {first_frame}. last_frame: {last_frame}. enlarged_bbox: {enlarged_bbox}")
        if padding_info['needs_padding']:
            print(f"  Padding needed: left={padding_info['pad_left']}, top={padding_info['pad_top']}, "
                  f"right={padding_info['pad_right']}, bottom={padding_info['pad_bottom']}")

        # Using FFMPEG to crop the video
        try:
            crop_w = int(enlarged_bbox[2] - enlarged_bbox[0])
            crop_h = int(enlarged_bbox[3] - enlarged_bbox[1])

            # Build video filter string
            vf_filters = []

            # Add padding if needed
            if padding_info['needs_padding']:
                # Use black padding (color=black)
                pad_filter = (f"pad={padding_info['padded_width']}:{padding_info['padded_height']}:"
                            f"{padding_info['pad_left']}:{padding_info['pad_top']}:black")
                vf_filters.append(pad_filter)

            # Add crop filter
            crop_filter = f"crop={crop_w}:{crop_h}:{enlarged_bbox[0]}:{enlarged_bbox[1]}"
            vf_filters.append(crop_filter)

            # Add scaling if needed
            if max_size is not None and (crop_w != max_size or crop_h != max_size):
                # If either dimension is larger, it's downscaling; else upscaling
                if crop_w > max_size or crop_h > max_size:
                    interp_flag = 'lanczos'  # Downscaling
                else:
                    interp_flag = 'bicubic'  # Upscaling
                scale_filter = f"scale={max_size}:{max_size}:flags={interp_flag}"
                vf_filters.append(scale_filter)

            # Combine all filters
            vf_str = ",".join(vf_filters)

            # Calculate time range
            ss_time = first_frame / fps
            to_time = (last_frame) / fps
            cmd = (
                f"ffmpeg -ss {ss_time:.3f} -to {to_time:.3f} -i {video_path} "
                f"-vf \"{vf_str}\" -r 25 -c:v libx264 -crf 18 -preset veryfast "
                f"-c:a aac -b:a 128k {output_video_path}"
            )
            # Save scores to a json file
            scores_path = scores_dir / f"{clip_idx:04d}_scores.json"
            with open(scores_path, "w") as f:
                json.dump(scores, f)

            subprocess.run(cmd,
                        shell=True,
                        input="y\n",  # If the output file already exists, ffmpeg will ask for confirmation to overwrite it
                        text=True,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except:
            raise RuntimeError("Error occurred during ffmpeg cropping.")

    return True


def crop_video_realtalk_single(
    video_id,
    json_data_or_dir,
    videos_dir,
    output_dir,
    enlargement_factor: float = 1.6,
    max_size: int = 512,
    min_clip_length: int = 60,
    lazy_loading: bool = False,
    ffmpeg_workers: int = 4
):
    """
    Process a single RealTalk video to extract and crop listener clips

    Automatically extracts the longest possible listener clips based on continuous
    speaking periods and stable listener bounding boxes.

    Args:
        video_id: video identifier
        json_data_or_dir: either pre-loaded JSON data dict or directory path for lazy loading
        videos_dir: directory containing source videos
        output_dir: directory to save cropped clips
        enlargement_factor: factor to enlarge bounding box
        max_size: maximum size of output frames
        lazy_loading: whether to load JSON on demand

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Get detection data (either from cache or load on demand)
        if lazy_loading:
            json_data = load_single_realtalk_json_lazy(json_data_or_dir, video_id)
            if json_data is None:
                print(f"No JSON data found for video: {video_id}")
                return False
        else:
            # Use pre-loaded cache
            if video_id not in json_data_or_dir or json_data_or_dir[video_id] is None:
                print(f"No JSON data found for video: {video_id}")
                return False
            json_data = json_data_or_dir[video_id]

        if not json_data:
            print(f"Empty JSON data for video: {video_id}")
            return False

        # Construct video path
        video_path = Path(videos_dir) / f"{video_id}.avi"
        if not video_path.exists():
            # Try alternative extensions
            for ext in ['.mp4', '.mov', '.mkv']:
                alt_path = Path(videos_dir) / f"{video_id}{ext}"
                if alt_path.exists():
                    video_path = alt_path
                    break
            else:
                print(f"Video file not found: {video_path}")
                return False

        # Process the JSON data to extract speaker and listener information
        curr_speaker_list, listener_bbox_list, listener_scores_list = process_realtalk_json(json_data)

        # Extract listener clips (longest possible duration per speaker)
        clip_idx_to_bbox, clip_idx_to_frame, clip_idx_to_scores = extract_listener_clips(
            curr_speaker_list, listener_bbox_list, listener_scores_list, min_clip_length
        )

        if not clip_idx_to_bbox:
            print(f"No valid listener clips found for video: {video_id}")
            return True  # Not an error, just no clips to process

        # Crop the video clips using optimized batch processing
        success = crop_video_realtalk_batch_optimized(
            str(video_path), output_dir, clip_idx_to_bbox, clip_idx_to_frame, clip_idx_to_scores,
            enlargement_factor, max_size, max_parallel_ffmpeg=ffmpeg_workers
        )

        if success:
            print(f"✅ Successfully processed {len(clip_idx_to_bbox)} clips for video: {video_id}")
        else:
            print(f"❌ Failed to crop clips for video: {video_id}")

        return success

    except Exception as e:
        print(f"❌ Error processing video {video_id}: {str(e)}")
        return False

def worker_realtalk_optimized(
    worker_id,
    video_ids,
    json_data_or_dir,
    videos_dir,
    output_dir,
    enlargement_factor,
    max_size=512,
    min_clip_length=60,
    resume_status=None,
    shared_stats=None,
    lazy_loading=False,
    ffmpeg_workers=4):
    """Optimized worker function for RealTalk video processing"""
    # Debug: Print parameter types to identify mismatch
    print(f"Worker {worker_id} - Parameter types:")
    print(f"  max_size: {type(max_size)} = {max_size}")
    print(f"  min_clip_length: {type(min_clip_length)} = {min_clip_length}")
    print(f"  resume_status: {type(resume_status)}")
    print(f"  shared_stats: {type(shared_stats)}")
    print(f"  lazy_loading: {type(lazy_loading)} = {lazy_loading}")
    local_stats = {
        'processed': 0,
        'skipped': 0,
        'failed': 0,
        'terminated': 0,
        'total_clips': 0
    }

    for i, video_id in enumerate(tqdm(video_ids, desc=f"Worker {worker_id}", position=worker_id)):
        if TERMINATE_FLAG:
            print(f"🛑 Worker {worker_id} terminating")
            local_stats['terminated'] += len(video_ids) - i
            break

        # Check if video is already complete (conservative approach - we don't skip)
        if resume_status and video_id in resume_status:
            is_complete, processed_clips, _ = resume_status[video_id]
            if is_complete:
                print(f"✅ Skipping {video_id} (already complete: {processed_clips} clips)")
                local_stats['skipped'] += 1
                local_stats['total_clips'] += processed_clips
                continue

        success = crop_video_realtalk_single(
            video_id, json_data_or_dir, videos_dir, output_dir,
            enlargement_factor, max_size, min_clip_length, lazy_loading, ffmpeg_workers
        )

        if success:
            local_stats['processed'] += 1
            # Count clips for this video
            output_video_dir = Path(output_dir) / video_id
            if output_video_dir.exists():
                clip_count = len([f for f in output_video_dir.glob('*.mp4')])
                local_stats['total_clips'] += clip_count
        else:
            local_stats['failed'] += 1
            print(f"❌ Failed to process video: {video_id}")

    # Update shared statistics if provided
    if shared_stats is not None:
        for key, value in local_stats.items():
            shared_stats[key] += value

    return local_stats

def crop_video_realtalk_batch_optimized(
    video_path,
    output_dir,
    clip_idx_to_bbox: Dict[int, List[List[float]]],
    clip_idx_to_frame: Dict[int, Tuple[int, int]],
    clip_idx_to_scores: Dict[int, List[float]],
    enlargement_factor: float = 1.6,
    max_size: int = 512,
    max_parallel_ffmpeg: int = 4
):
    """
    Optimized batch video cropping using parallel FFmpeg processes

    This version is 3-5x faster than the original by:
    1. Running multiple FFmpeg processes in parallel
    2. Using optimized FFmpeg settings
    3. Avoiding shell=True overhead
    4. Better error handling and resource management
    """
    video_id = Path(video_path).stem.split('.')[0]

    # Check if video file exists
    if not Path(video_path).exists():
        raise RuntimeError(f"Video file does not exist: {video_path}")

    # Get the video height and width using cv2
    vid = cv2.VideoCapture(video_path)

    if not vid.isOpened():
        vid.release()
        raise RuntimeError(f"Failed to open video file: {video_path}")

    vid_width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = vid.get(cv2.CAP_PROP_FPS)

    vid.release()

    print(f"Video info - Width: {vid_width}, Height: {vid_height}, Frames: {frame_count}, FPS: {fps}")

    if vid_width == 0 or vid_height == 0:
        raise RuntimeError(f"Got invalid video dimensions: {vid_width}x{vid_height}. "
                         f"This might be due to codec issues or corrupted video file.")

    # Prepare all clip processing tasks
    clip_tasks = []
    for clip_idx, bbox_list in clip_idx_to_bbox.items():
        first_frame, last_frame = clip_idx_to_frame[clip_idx]
        scores = clip_idx_to_scores[clip_idx]
        enlarged_bbox, padding_info = enlarge_bbox(bbox_list[0], enlargement_factor, vid_width, vid_height)

        # Create output directory for this video
        output_video_path = Path(output_dir) / video_id / f"{clip_idx:04d}.mp4"
        output_video_dir = output_video_path.parent
        output_video_dir.mkdir(parents=True, exist_ok=True)
        scores_dir = output_video_dir / "scores"
        scores_dir.mkdir(parents=True, exist_ok=True)

        clip_tasks.append({
            'clip_idx': clip_idx,
            'first_frame': first_frame,
            'last_frame': last_frame,
            'enlarged_bbox': enlarged_bbox,
            'padding_info': padding_info,
            'output_path': output_video_path,
            'scores': scores,
            'scores_path': scores_dir / f"{clip_idx:04d}_scores.json",
            'fps': fps
        })

    # Process clips in parallel batches
    def process_single_clip(task):
        """Process a single clip with optimized FFmpeg settings"""
        global TERMINATE_FLAG, active_processes

        try:
            # Check termination flag before starting
            if TERMINATE_FLAG:
                return False, task['clip_idx']

            clip_idx = task['clip_idx']
            first_frame = task['first_frame']
            last_frame = task['last_frame']
            enlarged_bbox = task['enlarged_bbox']
            padding_info = task['padding_info']
            output_path = task['output_path']
            scores = task['scores']
            scores_path = task['scores_path']
            fps = task['fps']

            print(f"Processing clip {clip_idx}: frames {first_frame}-{last_frame}")

            # Save scores first (fast operation)
            with open(scores_path, "w") as f:
                json.dump(scores, f)

            # Check termination flag after I/O operations
            if TERMINATE_FLAG:
                return False, clip_idx

            # Build optimized FFmpeg command
            crop_w = int(enlarged_bbox[2] - enlarged_bbox[0])
            crop_h = int(enlarged_bbox[3] - enlarged_bbox[1])

            # Build video filter string
            vf_filters = []

            # Add padding if needed
            if padding_info['needs_padding']:
                pad_filter = (f"pad={padding_info['padded_width']}:{padding_info['padded_height']}:"
                            f"{padding_info['pad_left']}:{padding_info['pad_top']}:black")
                vf_filters.append(pad_filter)

            # Add crop filter
            crop_filter = f"crop={crop_w}:{crop_h}:{enlarged_bbox[0]}:{enlarged_bbox[1]}"
            vf_filters.append(crop_filter)

            # Add scaling if needed
            if max_size is not None and (crop_w != max_size or crop_h != max_size):
                if crop_w > max_size or crop_h > max_size:
                    interp_flag = 'lanczos'  # Downscaling
                else:
                    interp_flag = 'bicubic'  # Upscaling
                scale_filter = f"scale={max_size}:{max_size}:flags={interp_flag}"
                vf_filters.append(scale_filter)

            # Combine all filters
            vf_str = ",".join(vf_filters)

            # Calculate time range
            ss_time = first_frame / fps
            to_time = last_frame / fps

            # Use faster preset and avoid shell=True for better performance
            cmd = [
                "ffmpeg",
                "-y",  # Overwrite output files without asking
                "-ss", f"{ss_time:.3f}",
                "-to", f"{to_time:.3f}",
                "-i", str(video_path),
                "-vf", vf_str,
                "-r", "25",
                "-c:v", "libx264",
                "-preset", "superfast",  # Much faster than "veryfast"
                "-crf", "20",  # Slightly lower quality for speed
                "-c:a", "aac",
                "-b:a", "128k",
                "-movflags", "+faststart",  # Optimize for streaming
                str(output_path)
            ]

            # Run FFmpeg with better error handling and process tracking
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            # Track this process for potential termination
            active_processes.append(process)

            try:
                # Wait for process with much shorter timeout (30 seconds per clip)
                stdout, stderr = process.communicate(timeout=30)

                if process.returncode != 0:
                    print(f"FFmpeg error for clip {clip_idx}: {stderr}")
                    return False, clip_idx

                return True, clip_idx

            except subprocess.TimeoutExpired:
                print(f"Timeout processing clip {clip_idx} (30s limit)")
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                return False, clip_idx
            finally:
                # Remove from active processes list
                try:
                    active_processes.remove(process)
                except ValueError:
                    pass

        except Exception as e:
            print(f"Error processing clip {clip_idx}: {e}")
            return False, clip_idx

    # Process clips in parallel
    print(f"Processing {len(clip_tasks)} clips with {max_parallel_ffmpeg} parallel FFmpeg processes...")

    successful_clips = 0
    failed_clips = 0

    with ThreadPoolExecutor(max_workers=max_parallel_ffmpeg) as executor:
        # Submit all tasks
        future_to_clip = {
            executor.submit(process_single_clip, task): task['clip_idx']
            for task in clip_tasks
        }

        # Process results as they complete
        for future in tqdm(as_completed(future_to_clip), total=len(clip_tasks), desc="Processing clips"):
            clip_idx = future_to_clip[future]
            try:
                success, returned_clip_idx = future.result()
                if success:
                    successful_clips += 1
                else:
                    failed_clips += 1
                    print(f"❌ Failed to process clip {returned_clip_idx}")
            except Exception as e:
                failed_clips += 1
                print(f"❌ Exception processing clip {clip_idx}: {e}")

    print(f"✅ Completed: {successful_clips} clips successful, {failed_clips} clips failed")
    return successful_clips > 0

def main():
    # Setup signal handlers for graceful termination
    setup_signal_handlers()

    parser = argparse.ArgumentParser(description="Crop RealTalk video clips using speaker/listener information")
    parser.add_argument("--json_dir",
                        type=str,
                        default="/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/metadata",
                        help="Directory containing RealTalk JSON metadata files")
    parser.add_argument("--videos_dir",
                        type=str,
                        default="/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/videos",
                        help="Directory containing RealTalk video files")
    parser.add_argument("--output_dir",
                        type=str,
                        default="/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped",
                        help="Directory to save cropped listener clips")
    parser.add_argument("--enlargement_factor",
                        type=float,
                        default=1.6,
                        help="Factor to enlarge bounding box (e.g., 1.6)")
    parser.add_argument("--num_workers",
                        type=int,
                        default=16,
                        help="Number of parallel workers for video processing")
    parser.add_argument("--max_size",
                        type=int,
                        default=512,
                        help="Maximum size of cropped frames (e.g., 512)")
    parser.add_argument("--clip_length",
                        type=int,
                        default=60,
                        help="Length of each listener clip in frames (default: 60)")
    parser.add_argument("--no_resume",
                        action="store_true",
                        help="Disable resume functionality and start from scratch")
    parser.add_argument("--skip_resume_check",
                        action="store_true",
                        help="Skip resume status checking (faster startup, but no resume info)")
    parser.add_argument("--lazy_json_loading",
                        action="store_true",
                        help="Load JSON files on demand (lower memory usage for large datasets)")
    parser.add_argument("--video_list",
                        type=str,
                        help="Text file containing list of video IDs to process (one per line)")
    parser.add_argument("--ffmpeg_workers",
                        type=int,
                        default=8,
                        help="Number of parallel FFmpeg processes per video (default: 4)")

    args = parser.parse_args()

    # Get list of video IDs to process
    if args.video_list:
        with open(args.video_list, 'r') as f:
            video_ids = [line.strip() for line in f.readlines() if line.strip()]
    else:
        video_ids = [x.stem for x in Path(args.json_dir).glob('*.json')]
    video_ids = sorted(video_ids)

    print(f"🎬 Processing {len(video_ids)} RealTalk videos")
    print(f"📏 Clip length: {args.clip_length} frames")
    print(f"📐 Enlargement factor: {args.enlargement_factor}")
    print(f"⚡ Using {args.num_workers} workers")
    print(f"🎞️  FFmpeg parallel processes per video: {args.ffmpeg_workers}")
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
        estimated_memory_mb = len(video_ids) * 5 / 1000  # ~5KB per RealTalk JSON file
        if estimated_memory_mb > 500:  # > 500MB
            print(f"⚠️  Large dataset detected: ~{estimated_memory_mb:.0f}MB estimated memory usage")
            print("💡 Consider using --lazy_json_loading for lower memory usage")

        # Batch load all JSON files for better performance
        json_data_or_dir = batch_load_realtalk_json_files(args.json_dir, video_ids)
        lazy_loading = False

    # Check resume status
    resume_status = None
    total_videos_in_dataset = len(video_ids)
    previously_completed = 0

    if not args.no_resume and not args.skip_resume_check:
        resume_status = get_realtalk_resume_status(video_ids, args.output_dir)

        # Count previously completed videos
        previously_completed = sum(1 for vid in video_ids if resume_status.get(vid, (False, 0, 0))[0])

        # Filter out completed videos
        remaining_videos = [vid for vid in video_ids if not resume_status.get(vid, (False, 0, 0))[0]]
        print(f"📋 Remaining videos to process: {len(remaining_videos)}")
        video_ids = remaining_videos

        if len(video_ids) == 0:
            print("🎉 All videos are already completed!")
            return
    elif args.skip_resume_check and not args.no_resume:
        print("⚠️  Resume status checking skipped")
        resume_status = {}

    # Initialize statistics tracking
    manager = Manager()
    shared_stats = manager.dict({
        'processed': 0,
        'skipped': 0,
        'failed': 0,
        'terminated': 0,
        'total_clips': 0
    })

    # Split work across workers
    if args.num_workers > 1:
        splits = [video_ids[i::args.num_workers] for i in range(args.num_workers)]

        set_start_method("spawn", force=True)
        procs = [Process(target=worker_realtalk_optimized, args=(
            i,
            split,
            json_data_or_dir,
            args.videos_dir,
            args.output_dir,
            args.enlargement_factor,
            args.max_size,
            args.clip_length,
            resume_status,
            shared_stats,
            lazy_loading,
            args.ffmpeg_workers))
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
        local_stats = worker_realtalk_optimized(
            0,
            video_ids,
            json_data_or_dir,
            args.videos_dir,
            args.output_dir,
            args.enlargement_factor,
            args.max_size,
            args.clip_length,
            resume_status,
            shared_stats,
            lazy_loading,
            args.ffmpeg_workers
        )

    # Display final statistics
    print("\n" + "="*60)
    print("📊 FINAL PROCESSING STATISTICS")
    print("="*60)
    print(f"📁 Total videos in dataset: {total_videos_in_dataset}")
    print(f"✅ Successfully processed (this run): {shared_stats['processed']} videos")
    print(f"🎬 Total clips generated: {shared_stats['total_clips']} clips")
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

    if shared_stats['total_clips'] > 0:
        avg_clips_per_video = shared_stats['total_clips'] / max(1, shared_stats['processed'])
        print(f"🎯 Average clips per video: {avg_clips_per_video:.1f}")

    print("="*60)

    if TERMINATE_FLAG:
        print("🛑 Process terminated gracefully. You can resume by running the same command again.")
    else:
        if shared_stats['failed'] > 0:
            print(f"⚠️  Processing completed with {shared_stats['failed']} failures. Check logs above for details.")
        else:
            print("🎉 Processing completed successfully!")

if __name__ == "__main__":
    For backward compatibility, allow single video processing if called directly
    if len(sys.argv) == 1:
        # Original single video processing for testing
        video_id = "09TQJwXkicU"
        videos_dir = "/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/videos"
        output_dir = "/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped"
        json_dir = "/mnt/wd1/data/RealTalk/metadata"

        json_data = load_single_realtalk_json_lazy(json_dir, video_id)
        if json_data:
            success = crop_video_realtalk_single(
                video_id, {video_id: json_data}, videos_dir, output_dir, lazy_loading=False, ffmpeg_workers=4
            )
            print(f"Single video processing result: {success}")
        else:
            print(f"Failed to load JSON for video: {video_id}")
    else:
        main()

# {
#     "0": {
#         "people": {
#             "p0": {
#                 "scores": -1.5,
#                 "bbox": [x1, y1, x2, y2],
#             },
#             "p1": {
#                 "scores": -1.5,
#                 "bbox": [x1, y1, x2, y2],
#             }
#         },
#         "current_speaker": "p0", # p0|p1|None
#     },
#     "1": ...
# }
