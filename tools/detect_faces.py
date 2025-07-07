#!/usr/bin/env python
"""
multi_gpu_faces.py  –  InsightFace "buffalo_l" on all GPUs
                       • JSON per input frame
                       • aligned face crops
"""
import os, cv2, glob, json, torch, argparse
from itertools import islice
from multiprocessing import Process, set_start_method
from pathlib import Path
from tqdm import tqdm
from insightface.app import FaceAnalysis
from insightface.utils import face_align

# ---------------- helpers -----------------------------------------------------
def chunked(it, size):
    it = iter(it)
    while (chunk := list(islice(it, size))):
        yield chunk

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path

# ---------------- worker ------------------------------------------------------
def worker(gpu_id: int, first_frame_paths, batch: int = 32,
           json_dir="detections_json", crop_dir="crops"):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    app = FaceAnalysis(name="buffalo_l",
                       providers=["CUDAExecutionProvider"],
                       batch_size=1)
    app.prepare(ctx_id=0, det_size=(640, 640))

    json_dir = ensure_dir(Path(json_dir))
    crop_dir = ensure_dir(Path(crop_dir))

    for chunk in tqdm(chunked(first_frame_paths, batch), desc=f"GPU{gpu_id}", position=gpu_id):
        for first_frame_path in chunk:
            img = cv2.imread(first_frame_path)
            if img is None:
                print(f"[GPU{gpu_id}] unreadable file: {first_frame_path}")
                continue

            faces = app.get(img, max_num=0)
            records = []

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

                    # ---------- aligned crop (use 5-pt landmarks) -------------
                    # crop_name_path = f"{Path(first_frame_path).parent.name}.jpg"
                    # crop = face_align.norm_crop(img, landmark=f.kps)  # <- fixed
                    # cv2.imwrite(str(crop_dir / crop_name_path), crop)

                    # ---------- JSON record ----------------------------------
                    records.append({
                        "bbox":        f.bbox.tolist(),
                        "landmark_68": f.landmark_3d_68[:, :2].tolist(),
                        "gender":      f.sex,
                        "age":         int(f.age),
                        # "crop_file":   crop_name_path
                    })

            (json_dir / f"{Path(first_frame_path).parent.name}.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=2)
            )

# ---------------- main --------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Face detection using InsightFace on multiple GPUs")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0],
                        help="GPU IDs to use (default: [0]). Example: --gpu_ids 0 1 2 3")
    parser.add_argument("--video_dir", type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/frames",
                        help="Directory containing video folders where each folder contains extracted frames")
    parser.add_argument("--video_list", type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/video_files.txt",
                        help="File containing video IDs without the .mp4 extension")
    args = parser.parse_args()

    with open(args.video_list, "r") as f:
        video_ids = [line.rstrip() for line in f.readlines()]
    first_frame_paths = sorted([os.path.join(args.video_dir, video_id, "00001.jpg") for video_id in video_ids])
    if not first_frame_paths:
        raise SystemExit(f"No videos match {args.video_dir}")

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
    splits = [first_frame_paths[i::len(gpu_ids)] for i in range(len(gpu_ids))]

    set_start_method("spawn", force=True)        # safe with CUDA
    procs = [Process(target=worker, args=(gpu_id, split))
             for gpu_id, split in zip(gpu_ids, splits)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()

if __name__ == "__main__":
    main()
