"""
02. Neutral pose & expression frame selection.

- Input:   video list (e.g. Seamless_v2_self_reconstruction_over_30dB.txt)
- Output:  neutral_pose_per_participant.csv + extracted images
"""

import os
import re
import cv2
import csv
import numpy as np
import insightface
import onnxruntime as ort
from collections import defaultdict
from tqdm import tqdm
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import shutil
from tools.behavior.common_paths import (
    video_root_dir as VIDEO_ROOT_DIR,
    video_list_file as VIDEO_LIST_FILE,
    neutral_pose_csv as NEUTRAL_POSE_CSV,
    neutral_pose_frames_dir as NEUTRAL_POSE_FRAMES_DIR,
)

# ===========================================================
# provider 설정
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
# InsightFace 초기화
# ===========================================================
app = insightface.app.FaceAnalysis(providers=selected_providers)
try:
    app.prepare(ctx_id=0)
except Exception:
    print("⚠️ GPU init failed, switching to CPU.")
    app.prepare(ctx_id=-1)


# ===========================================================
# participant ID 추출
# ===========================================================
def extract_participant_id(video_filename: str):
    m = re.search(r"P\d+", video_filename)
    return m.group() if m else None


# ===========================================================
# 표정 neutralness 계산 (EAR/MAR 기반)
# ===========================================================
def compute_expression_score(landmarks: np.ndarray):
    """landmarks: numpy array shape (106, 2)"""
    def aspect_ratio(points):
        vert = np.linalg.norm(points[1] - points[5]) + np.linalg.norm(points[2] - points[4])
        horiz = np.linalg.norm(points[0] - points[3])
        return vert / (2.0 * horiz + 1e-6)

    left_eye = landmarks[33:39]
    right_eye = landmarks[39:45]
    mouth = landmarks[52:60]

    ear = (aspect_ratio(left_eye) + aspect_ratio(right_eye)) / 2.0
    mar = aspect_ratio(mouth)
    return abs(ear - 0.25) + abs(mar - 0.30)


# ===========================================================
# 메인 로직
# ===========================================================
def main():
    best_per_participant = {}

    # 출력 디렉토리 생성
    NEUTRAL_POSE_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✅ Created output directory: {NEUTRAL_POSE_FRAMES_DIR}")

    # 비디오 리스트 읽기
    with open(VIDEO_LIST_FILE, "r") as f:
        video_rel_paths = [line.strip() for line in f if line.strip()]

    for rel_path in tqdm(video_rel_paths):
        video_path = Path(rel_path)
        if not video_path.is_absolute():
            video_path = VIDEO_ROOT_DIR / rel_path
        if not video_path.exists():
            print(f"⚠️ Not found: {video_path}")
            continue

        filename = video_path.name
        participant_id = extract_participant_id(filename)
        if participant_id is None:
            print(f"⚠️ No participant ID found in {filename}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        best_score = float("inf")
        best_frame = None
        best_pose = (0, 0, 0)
        best_expr = 0
        best_idx = -1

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
            pose_score = abs(yaw) + abs(pitch) + abs(roll)

            expr_score = compute_expression_score(face["landmark_2d_106"]) if "landmark_2d_106" in face else 0.3
            total_score = pose_score + 3 * expr_score

            if total_score < best_score:
                best_score = total_score
                best_frame = frame.copy()
                best_pose = (yaw, pitch, roll)
                best_expr = expr_score
                best_idx = frame_idx

            frame_idx += 1

        cap.release()

        if best_frame is not None:
            prev = best_per_participant.get(participant_id)
            if prev is None or best_score < prev["score"]:
                img_name = f"{participant_id}.png"
                img_path = NEUTRAL_POSE_FRAMES_DIR / img_name
                
                # 이미지 저장 시도
                success = cv2.imwrite(str(img_path), best_frame)
                if success:
                    best_per_participant[participant_id] = {
                        "video_path": str(video_path),
                        "frame_index": best_idx,
                        "yaw": best_pose[0],
                        "pitch": best_pose[1],
                        "roll": best_pose[2],
                        "expr_score": best_expr,
                        "score": best_score,
                        "image_path": str(img_path),
                    }
                    print(f"✅ {participant_id}: best frame {best_idx} ({best_score:.4f}) → {img_path}")
                else:
                    print(f"❌ {participant_id}: Failed to save image to {img_path}")
            else:
                print(f"⏭️  {participant_id}: skipped (existing score {prev['score']:.4f} is better)")
        else:
            print(f"⚠️ {participant_id}: No valid frame found")

    # CSV 저장
    with open(NEUTRAL_POSE_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "participant_id",
                "video_path",
                "frame_index",
                "yaw",
                "pitch",
                "roll",
                "expr_score",
                "score",
                "image_path",
            ],
        )
        writer.writeheader()
        for pid, info in sorted(best_per_participant.items()):
            writer.writerow({"participant_id": pid, **info})

    print(f"\n🎯 Done. {len(best_per_participant)} participants saved to {NEUTRAL_POSE_CSV}")

def save_neutral_pose_frames():
    df = pd.read_csv(NEUTRAL_POSE_CSV)
    # participant_id,video_path,frame_index,yaw,pitch,roll,expr_score,score,image_path
    for _, row in tqdm(df.iterrows(), total=len(df)):
        os.makedirs(NEUTRAL_POSE_FRAMES_DIR, exist_ok=True)
        # read video and extract the frame at frame_index
        video_path = row["video_path"]
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, row["frame_index"])
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print(f"❌ Failed to read video {video_path} at frame {row['frame_index']}")
            continue
        save_path = NEUTRAL_POSE_FRAMES_DIR / f"{row['participant_id']}.png"
        cv2.imwrite(str(save_path.as_posix()), frame)
        print(f"✅ Saved {row['participant_id']} to {save_path}")


if __name__ == "__main__":
    main()