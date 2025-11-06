import os
import cv2
import pandas as pd
import onnxruntime as ort
import insightface
import re
from pathlib import Path
from tqdm import tqdm

from tools.behavior.common_paths import video_root_dir as VIDEO_ROOT_DIR
from tools.behavior.common_paths import video_list_file as VIDEO_LIST_FILE
from tools.behavior.common_paths import all_video_csv as ALL_FRAMES_POSE_CSV

def get_video_list(root_dir: str):
    video_list = []
    with open(VIDEO_LIST_FILE, "r") as f:
        for line in f:
            video_path = line.strip()
            video_list.append(str(root_dir / video_path))
    return video_list

# ===========================================================
# Set provider for InsightFace
# ===========================================================
providers = ort.get_available_providers()
print(f"Available providers: {providers}")

if "CUDAExecutionProvider" in providers:
    selected_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    print("✅ Using CUDA provider.")
else:
    selected_providers = ["CPUExecutionProvider"]
    print("⚠️ Using CPU provider.")

# ===========================================================
# Initialize InsightFace
# ===========================================================
app = insightface.app.FaceAnalysis(providers=selected_providers)
try:
    app.prepare(ctx_id=0)
except Exception:
    print("⚠️ GPU init failed, switching to CPU.")
    app.prepare(ctx_id=-1)

# ===========================================================
# Extract participant ID
# ===========================================================
def get_participant_id(video_filename: str, is_seamless: bool = False) -> str:
    if is_seamless:
        m = re.search(r"P\d+", video_filename)
        return m.group() if m else None
    else:
        return Path(video_filename).stem

def create_master_csv(is_seamless: bool = False):
    video_list = get_video_list(root_dir=VIDEO_ROOT_DIR)
    participant_id_list = [get_participant_id(video_path, is_seamless=is_seamless) for video_path in video_list]
    print(video_list)

    # Extract pose information from the video
    video_path_list = []
    participant_id_per_frame_list = []
    frame_idx_list = []
    yaw_list = []
    pitch_list = []
    roll_list = []
    
    for video_idx, video_path in enumerate(tqdm(video_list, desc="Extracting pose information")):
        participant_id = participant_id_list[video_idx]
        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % 5 != 0:
                frame_idx += 1
                continue

            faces = app.get(frame)
            if len(faces) == 0:
                frame_idx += 1
                continue

            face = faces[0]
            yaw, pitch, roll = face["pose"]
            yaw_list.append(yaw)
            pitch_list.append(pitch)
            roll_list.append(roll)
            video_path_list.append(video_path)
            participant_id_per_frame_list.append(participant_id)
            frame_idx_list.append(frame_idx)
            frame_idx += 1
        cap.release()

    # Create the pose CSV
    print(f"\nTotal frames processed: {len(yaw_list)}")
    pose_csv = pd.DataFrame({
        "video_path": video_path_list,
        "participant_id": participant_id_per_frame_list,
        "frame_index": frame_idx_list,
        "yaw": yaw_list,
        "pitch": pitch_list,
        "roll": roll_list,
    })
    pose_csv.to_csv(ALL_FRAMES_POSE_CSV, index=False)
    print(f"✅ Pose CSV saved to: {ALL_FRAMES_POSE_CSV}")

if __name__ == "__main__":
    os.makedirs(ALL_FRAMES_POSE_CSV.parent, exist_ok=True)
    create_master_csv(is_seamless=True)