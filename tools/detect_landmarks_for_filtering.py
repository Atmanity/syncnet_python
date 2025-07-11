#!/usr/bin/env python
"""
detect_landmarks_for_filtering.py  –  InsightFace "buffalo_l" on all GPUs
                       • JSON per input frame
                       • aligned face crops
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

# ---------------- worker ------------------------------------------------------
def worker(gpu_id: int, n_frame_paths_per_video_id, output_dir, n_frames):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    app = FaceAnalysis(name="buffalo_l",
                       providers=["CUDAExecutionProvider"],
                       batch_size=1)
    app.prepare(ctx_id=0, det_size=(640, 640))

    json_dir = ensure_dir(Path(output_dir))

    for n_frame_paths in tqdm(n_frame_paths_per_video_id, desc=f"GPU{gpu_id}", position=gpu_id):
        records = []
        for frame_path in n_frame_paths:
            img = cv2.imread(frame_path)
            if img is None:
                print(f"[GPU{gpu_id}] unreadable file: {frame_path}")
                continue

            faces = app.get(img, max_num=0)

            if faces:
                # Find the face with the best combination of size and confidence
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

                # Process only the best face
                if best_face:
                    f = best_face

                    # ---------- JSON record ----------------------------------
                    records.append({
                        "bbox":        f.bbox.tolist(),
                        "landmark_68": f.landmark_3d_68[:, :2].tolist()
                    })

        if len(records) == n_frames:
            (json_dir / f"{Path(n_frame_paths[0]).parent.name}.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=2)
            )
        else:
            print(f"[GPU{gpu_id}] {Path(n_frame_paths[0]).parent.name} has {len(records)} frames")

# ---------------- main --------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Face detection using InsightFace on multiple GPUs")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0],
                        help="GPU IDs to use (default: [0]). Example: --gpu_ids 0 1 2 3")
    parser.add_argument("--video_dir", type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/frames",
                        help="Directory containing video folders where each folder contains extracted frames")
    parser.add_argument("--video_list", type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/video_files.txt",
                        help="File containing video IDs without the .mp4 extension")
    parser.add_argument("--output_dir", type=str, default="./detections_json_hallo3_for_filtering",
                        help="Directory to save detection JSON files")
    parser.add_argument("--n_frames", type=int, default=5,
                        help="Number of frames per video_id")
    parser.add_argument("--filtered_h5_file", type=str, default="./data/hallo3_preprocessed.h5",
                        help="Filtered h5 file")
    args = parser.parse_args()

    # Get video_ids from filtered h5 file which contains only samples over 60 frames
    with h5py.File(args.filtered_h5_file, "r") as f:
        video_ids = list(f["r_s"].keys())
        num_frames_per_video_id = [int(f["r_s"][video_id].shape[0]) for video_id in video_ids]
        print(f"Found {len(video_ids)} video_ids")
        print(f"Found {len(num_frames_per_video_id)} num_frames")
        print(f"Min num_frames: {min(num_frames_per_video_id)}")
        print(f"Max num_frames: {max(num_frames_per_video_id)}")
        print(f"Average num_frames: {sum(num_frames_per_video_id) / len(num_frames_per_video_id)}")
        print(f"Median num_frames: {statistics.median(num_frames_per_video_id)}")
    video_ids, num_frames_per_video_id = zip(*sorted(zip(video_ids, num_frames_per_video_id), key=lambda x: x[0]))
    print(f"Found {len(video_ids)} video_ids")

    # Get n frames per video_id uniformly distributed
    # nested list of n frames per video_id
    # example for n = 5: [[frame1, frame2, frame3, frame4, frame5], [frame1, frame2, frame3, frame4, frame5], ...]
    n_frame_paths_per_video_id = []
    for video_id, num_frame in zip(video_ids, num_frames_per_video_id):
        frame_indices = np.linspace(0, num_frame - 1, args.n_frames).astype(int)
        # Add 1 to frame indices since frame files start from 1, not 0
        frame_indices = frame_indices + 1
        frame_paths = [os.path.join(args.video_dir, video_id, f"{frame_idx:05d}.jpg") for frame_idx in frame_indices]
        n_frame_paths_per_video_id.append(frame_paths)

    # Use GPU IDs from command line arguments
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
    splits = [n_frame_paths_per_video_id[i::len(gpu_ids)] for i in range(len(gpu_ids))]


    set_start_method("spawn", force=True)        # safe with CUDA
    procs = [Process(target=worker, args=(gpu_id, split, args.output_dir, args.n_frames))
             for gpu_id, split in zip(gpu_ids, splits)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()

if __name__ == "__main__":
    main()