#!/usr/bin/env python
"""
detect_faces_video.py - Face detection using InsightFace "buffalo_l" model on multiple GPUs

DESCRIPTION:
    Detects faces in video files using InsightFace and extracts facial landmarks,
    age, and gender information. Processes videos in parallel across multiple GPUs
    and selects the best face based on detection confidence and relative size.

USAGE:
    python detect_faces_video.py [OPTIONS]

    Options:
        --gpu_ids GPU_IDS [GPU_IDS ...]
                        GPU IDs to use (default: [0,1]). Example: --gpu_ids 0 1 2 3
        --video_dir VIDEO_DIR
                        Root directory of the videos (default: /mnt/wd1/data/youtube/the_wellness_theory/)
        --video_list VIDEO_LIST
                        File containing relative video paths with respect to the video_dir
        --output_dir OUTPUT_DIR
                        Directory to save detection JSON files (default: ./detections_json_wellness)

EXAMPLES:
    # Use specific GPUs and custom directories
    python detect_faces_video.py --gpu_ids 0 1 2 3 --video_dir /path/to/videos --output_dir ./output

    # Use video list file
    python detect_faces_video.py --gpu_ids 0 1 2 3 --video_list video_paths.txt --video_dir /base/path --output_dir ./output

    # HDTF
    PYTHONPATH=./ python tools/detect_faces_video.py  --gpu_ids 0 1 4 --video_list HDTF_talking_video_paths.txt --video_dir /mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/HDTF/clipped_segments --output_dir ./detections_json_HDTF_new/
    # RAVDESS
    PYTHONPATH=./ python tools/detect_faces_video.py  --gpu_ids 1 2 3 --video_list RAVDESS_talking_video_paths.txt --video_dir /mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/ --output_dir ./detections_json_RAVDESS_new/
    # TheSkinDeep
    PYTHONPATH=./ python tools/detect_faces_video.py  --gpu_ids 1 2 3 --video_list TheSkinDeep_listening_video_paths.txt --video_dir /mnt/wd1/data/youtube/the_skin_deep/ --output_dir ./detections_json_TheSkinDeep/
    # PsychologyIs
    PYTHONPATH=./ python tools/detect_faces_video.py  --gpu_ids 1 2 3 --video_list PsychologyIs_listening_video_paths.txt --video_dir /mnt/wd1/data/youtube/psychology_is/ --output_dir ./detections_json_PsychologyIs/
    # AmplifyMeHub
    PYTHONPATH=./ python tools/detect_faces_video.py  --gpu_ids 1 2 3 --video_list AmplifyMeHub_listening_video_paths.txt --video_dir /mnt/wd1/data/youtube/amplify_me_hub/ --output_dir ./detections_json_AmplifyMeHub/
    # TheWellnessTheory
    PYTHONPATH=./ python tools/detect_faces_video.py  --gpu_ids 1 2 3 --video_list TheWellnessTheory_listening_video_paths.txt --video_dir /mnt/wd1/data/youtube/the_wellness_theory/ --output_dir ./detections_json_TheWellnessTheory/
    # Hallo3
    PYTHONPATH=./ python tools/detect_faces_video.py  --gpu_ids 1 2 3 --video_list Hallo3_talking_video_paths.txt --video_dir /mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/videos/ --output_dir ./detections_json_Hallo3/
    # RealTalkListening
    PYTHONPATH=./ python tools/detect_faces_video.py  --gpu_ids 1 2 3 --video_list RealTalk_listening_video_paths.txt --video_dir /mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped_highres_2.5 --output_dir ./detections_json_RealTalk/

INPUT FORMAT:
    Videos: MP4 files organized in directory structure:
        - With batch subfolders: video_dir/batch_*/video_*/segment/listening|talking/*.mp4
        - Or from video list: text file with one video path per line (relative to video_dir)

OUTPUT FORMAT:
    Individual JSON files (one per video):
        {
          "path": "/path/to/video.mp4",
          "bbox": [x1, y1, x2, y2],
          "landmark_68": [[x, y], ...],  // 68 facial landmarks
          "gender": 0|1,                 // 0=female, 1=male
          "age": integer
        }

    Aggregated results:
        - all_json.json: Combined results from all processed videos

RESULTS:
    - Detects the single best face per video based on detection confidence and relative size
    - Extracts 68 facial landmarks in 2D coordinates
    - Provides age and gender predictions
    - Processes videos in parallel across specified GPUs for faster execution
    - Skips unreadable video files and reports them
"""
import os, cv2, json, torch, argparse
from glob import glob
from itertools import islice
from multiprocessing import Process, set_start_method
from pathlib import Path
from tqdm import tqdm
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from float.utils import read_txt

# ---------------- helpers -----------------------------------------------------
def chunked(it, size):
    it = iter(it)
    while (chunk := list(islice(it, size))):
        yield chunk

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path

# ---------------- worker ------------------------------------------------------
def worker(gpu_id: int, video_paths, output_dir, batch: int = 128):  # 32
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    app = FaceAnalysis(name="buffalo_l",
                       providers=["CUDAExecutionProvider"],
                       batch_size=1)
    app.prepare(ctx_id=0, det_size=(640, 640))

    json_dir = ensure_dir(Path(output_dir))

    for chunk in tqdm(chunked(video_paths, batch), desc=f"GPU{gpu_id}", position=gpu_id):
        for video_path in chunk:
            # img = cv2.imread(video_path)
            vid = cv2.VideoCapture(video_path)
            img = vid.read()[1]
            if img is None:
                print(f"[GPU{gpu_id}] unreadable file: {video_path}")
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

                    # ---------- JSON record ----------------------------------
                    records.append({
                        "path":        video_path,
                        "bbox":        f.bbox.tolist(),
                        "landmark_68": f.landmark_3d_68[:, :2].tolist(),
                        "gender":      f.sex,
                        "age":         int(f.age),
                    })

            (json_dir / f"{Path(video_path).stem}.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=2)
            )
            # (json_dir / f"{Path(video_path).parent.name}_{Path(video_path).stem}.json").write_text(
            #     json.dumps(records, ensure_ascii=False, indent=2)
            # ) # for RealTalk

# ---------------- main --------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Face detection using InsightFace on multiple GPUs")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0,1],
                        help="GPU IDs to use (default: [0]). Example: --gpu_ids 0 1 2 3")
    parser.add_argument("--video_dir", type=str, default="/mnt/wd1/data/youtube/the_wellness_theory/",
                        help="Root directory of the videos")
    parser.add_argument("--video_list", type=str, default=None,
                        help="File containing relative video paths with respect to the video_dir")
    parser.add_argument("--output_dir", type=str, default="./detections_json_wellness",
                        help="Directory to save detection JSON files")
    args = parser.parse_args()

    # Get all listening and speaking videos
    if args.video_list:
        all_segments = read_txt(args.video_list)
        all_segments = [os.path.join(args.video_dir, segment) for segment in all_segments]
    else:
        ### with batch subfolder
        batch_dirs = [x for x in glob(os.path.join(args.video_dir, '*')) if os.path.isdir(x)]
        video_dirs = [x for batch_dir in batch_dirs for x in glob(os.path.join(batch_dir, '*')) if os.path.isdir(x)]
        ### without batch subfolder
        # video_dirs = [x for x in glob(os.path.join(args.video_dir, '*')) if os.path.isdir(x)]
        segments = [x for video_dir in video_dirs for x in glob(os.path.join(video_dir, 'segment'))  if os.path.isdir(x)]
        listening_segments = [x for segment in segments for x in glob(os.path.join(segment, 'listening', '*.mp4')) if os.path.isfile(x)]
        speaking_segments = [x for segment in segments for x in glob(os.path.join(segment, 'talking', '*.mp4')) if os.path.isfile(x)]
        all_segments = sorted(listening_segments + speaking_segments)
    print(f"🚀🚀🚀 Found {len(all_segments)} segments")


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
    # splits = [first_frame_paths[i::len(gpu_ids)] for i in range(len(gpu_ids))]
    splits = [all_segments[i::len(gpu_ids)] for i in range(len(gpu_ids))]

    set_start_method("spawn", force=True)        # safe with CUDA
    procs = [Process(target=worker, args=(gpu_id, split, args.output_dir))
             for gpu_id, split in zip(gpu_ids, splits)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


    all_json_files = glob(os.path.join(args.output_dir, '*.json'))
    total_json = []
    for json_file in all_json_files:
        with open(json_file, 'r') as f:
            total_json.extend(json.load(f))

    # save to json
    with open(os.path.join(args.output_dir, 'all_json.json'), 'w') as f:
        json.dump(total_json, f, ensure_ascii=False, indent=2)

    # for json_file in all_json_files:
    #     os.remove(json_file)


if __name__ == "__main__":
    main()
