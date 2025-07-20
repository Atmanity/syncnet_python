#!/usr/bin/env python
"""
detect_landmarks_for_filtering_video.py  –  InsightFace "buffalo_l" on all GPUs
                       • JSON per input frame
                       • aligned face crops
                       • Supports reading from extracted frames or directly from MP4 files
"""
import os, cv2, glob, json, torch, argparse, h5py, statistics
import numpy as np
from itertools import islice
from multiprocessing import Process, set_start_method
from pathlib import Path
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from tqdm import tqdm

# ---------------- helpers -----------------------------------------------------
def chunked(it, size):
    it = iter(it)
    while (chunk := list(islice(it, size))):
        yield chunk

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path

def read_frames_from_video(video_path, n_frame_per_video):
    """Read multiple specific frames from an MP4 file efficiently."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frame_per_video = min(n_frame_per_video, total_frames)
    frame_indices = np.linspace(0, total_frames - 1, n_frame_per_video).astype(int)
    frames = []
    for frame_idx in frame_indices:
        # Set the frame position (0-indexed)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if ret:
            frames.append(frame)
        else:
            frames.append(None)
    
    cap.release()
    return frames

# ---------------- worker ------------------------------------------------------
def worker(gpu_id: int, rel_video_paths, output_dir, n_frame_per_video, video_dir=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    app = FaceAnalysis(name="buffalo_l",
                       providers=["CUDAExecutionProvider"],
                       batch_size=1)
    app.prepare(ctx_id=0, det_size=(640, 640))

    json_dir = ensure_dir(Path(output_dir))

    for rel_video_path in tqdm(rel_video_paths, desc=f"GPU{gpu_id}", position=gpu_id):
        records = []
        video_path = os.path.join(video_dir, rel_video_path)
            
        if os.path.exists(video_path):
            # Read all frames at once
            frames = read_frames_from_video(video_path, n_frame_per_video)
            
            if len(frames) != n_frame_per_video:
                print(f"[GPU{gpu_id}] {video_path} has {len(frames)} frames (expected {n_frame_per_video})")
                continue
            
            for i, img in enumerate(frames):
                if img is None:
                    print(f"[GPU{gpu_id}] Failed to read frame {i} from {video_path}")
                    continue
                
                # Process the frame
                faces = app.get(img, max_num=0)
                if faces:
                    best_face = get_best_face(faces, img)
                    if best_face:
                        records.append({
                            "bbox":        best_face.bbox.tolist(),
                            "landmark_68": best_face.landmark_3d_68[:, :2].tolist()
                        })

            video_id = rel_video_path.split("/")[0] + "/" + rel_video_path.split("/")[-1].split(".")[0]
            json_path = json_dir / f"{video_id}.json"
            os.makedirs(json_path.parent, exist_ok=True)
            json_path.write_text(
                json.dumps(records, ensure_ascii=False, indent=2)
            )
            print(f"[GPU{gpu_id}] Saved {len(records)} landmarks for {video_id} to {json_path}")
        else:
            print(f"[GPU{gpu_id}] Video file not found: {video_path}")

def get_best_face(faces, img):
    """Find the face with the best combination of size and confidence."""
    best_face = None
    best_score = 0

    for f in faces:
        # Calculate bounding box area (size)
        bbox_area = (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        # Combine confidence score and size (normalize area by image size)
        img_area = img.shape[0] * img.shape[1]
        size_ratio = bbox_area / img_area
        # Score combines detection confidence and relative size
        combined_score = f.det_score * (1 + size_ratio)

        if combined_score > best_score:
            best_score = combined_score
            best_face = f

    return best_face

# ---------------- main --------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Face detection using InsightFace on multiple GPUs")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0],
                        help="GPU IDs to use (default: [0]). Example: --gpu_ids 0 1 2 3")
    parser.add_argument("--video_dir", type=str, 
                        default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/{video-dataset}",
                        help="Directory containing video folders (frames mode) or MP4 files (mp4 mode)")
    parser.add_argument("--video_list", type=str, 
                        default=None,
                        help="File containing video IDs without the .mp4 extension")
    parser.add_argument("--output_dir", type=str, default="./detections_json_{video-dataset}_for_filtering",
                        help="Directory to save detection JSON files")
    parser.add_argument("--n_frame_per_video", type=int, default=5,
                        help="Number of frames per video_id")
    args = parser.parse_args()

    with open(args.video_list, "r") as f:
         rel_video_paths = [line.strip() for line in f.readlines()]
    print(f"Found {len(rel_video_paths)} video_ids")

    gpu_ids = args.gpu_ids
    print(f"Using GPU IDs: {gpu_ids}")

    # Verify GPUs are available
    n_gpu_available = torch.cuda.device_count()
    if n_gpu_available == 0:
        raise SystemExit("No CUDA-visible GPU found.")

    # Check if specified GPUs exist
    for gpu_id in gpu_ids:
        if gpu_id >= n_gpu_available:
            raise SystemExit(f"GPU {gpu_id} not available. Only {n_gpu_available} GPUs found.")

    # round-robin split across specified GPUs
    splits = [rel_video_paths[i::len(gpu_ids)] for i in range(len(gpu_ids))]

    set_start_method("spawn", force=True)        # safe with CUDA
    procs = [Process(target=worker, args=(gpu_id, split, args.output_dir, args.n_frame_per_video, args.video_dir))
             for gpu_id, split in zip(gpu_ids, splits)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()

if __name__ == "__main__":
    main()