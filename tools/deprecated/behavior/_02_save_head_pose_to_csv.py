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
from tools.deprecated.behavior.common_paths import (
    video_root_dir as VIDEO_ROOT_DIR,
    video_list_file as VIDEO_LIST_FILE,
    neutral_pose_csv as NEUTRAL_POSE_CSV,
    neutral_pose_frames_dir as NEUTRAL_POSE_FRAMES_DIR,
    all_frames_pose_csv as ALL_FRAMES_POSE_CSV,
)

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
def extract_participant_id(video_filename: str, is_seamless: bool = False) -> str:
    if is_seamless:
        m = re.search(r"P\d+", video_filename)
        return m.group() if m else None
    else:
        return Path(video_filename).stem


# ===========================================================
# Compute expression score (based on EAR/MAR)
# ===========================================================
def compute_expression_score(landmarks: np.ndarray):
    """landmarks: numpy array shape (106, 2)
    
    Detect true neutral expression (excluding smile)
    - EAR: Eye aspect ratio (0.25 is normal)
    - MAR: Mouth aspect ratio (0.30 is normal)
    - Smile Detection: Mouth corner height (detect smile)
    """
    def aspect_ratio(points):
        vert = np.linalg.norm(points[1] - points[5]) + np.linalg.norm(points[2] - points[4])
        horiz = np.linalg.norm(points[0] - points[3])
        return vert / (2.0 * horiz + 1e-6)

    left_eye = landmarks[33:39]
    right_eye = landmarks[39:45]
    mouth = landmarks[52:60]
    
    # Basic EAR/MAR calculation
    ear = (aspect_ratio(left_eye) + aspect_ratio(right_eye)) / 2.0
    mar = aspect_ratio(mouth)
    
    # Smile detection: Mouth corner height change
    # mouth landmarks (FAN 106-point model):
    # 52=left top, 53=top, 54=right top, 55=right bottom, 56=bottom, 57=left bottom, 58=top center, 59=bottom center
    mouth_left_corner = landmarks[52]    # left mouth corner
    mouth_right_corner = landmarks[55]   # right mouth corner
    mouth_top_center = landmarks[53]     # top center of mouth
    mouth_bottom_center = landmarks[56]  # bottom center of mouth
    
    # Average y-coordinate of mouth corner (goes up when smiling)
    mouth_corner_y = (mouth_left_corner[1] + mouth_right_corner[1]) / 2.0
    mouth_top_y = mouth_top_center[1]
    
    # Distance between mouth corner and top center of mouth
    # This distance gets smaller when smiling (mouth corner goes up)
    mouth_corner_uplift = mouth_top_y - mouth_corner_y
    
    # Basic expression score
    expression_score = abs(ear - 0.25) + abs(mar - 0.30)
    
    # Smile penalty: If mouth corner goes up too much (smiling)
    # Normal neutral expression: mouth_corner_uplift ≈ 0~5 pixels
    # Smile: mouth_corner_uplift < -5 pixels (negative = corner goes up)
    if mouth_corner_uplift < -5:  # If mouth corner goes up
        smile_strength = min(abs(mouth_corner_uplift) / 10.0, 5.0)  # Maximum 5.0 penalty
        expression_score += smile_strength
    
    return expression_score


# ===========================================================
# Compute smile strength (Smile Strength - mouth corner goes up)
# ===========================================================
def compute_smile_strength(landmarks: np.ndarray):
    """Compute smile strength based on how much mouth corners go up compared to the bottom center of the mouth
    
    When smiling, mouth corners go up and the mouth shape becomes a U-shape
    Measure the amount of uplift of mouth corners compared to the bottom center of the mouth
    Normalize by the height of the mouth to get a consistent result regardless of face size
    
    - Return value: 0 = neutral, stronger smile (0 ~ 1 range)
    """
    mouth_left_corner = landmarks[52]      # left mouth corner
    mouth_right_corner = landmarks[55]     # right mouth corner
    mouth_top_center = landmarks[53]       # top center of mouth
    mouth_bottom_center = landmarks[56]    # bottom center of mouth (reference point)
    
    # Height of the mouth (normalization reference)
    mouth_height = np.linalg.norm(mouth_bottom_center - mouth_top_center)
    
    if mouth_height < 1e-6:
        return 0.0
    
    # Distance between each corner and the bottom center of the mouth (positive = goes up)
    left_corner_uplift = mouth_bottom_center[1] - mouth_left_corner[1]
    right_corner_uplift = mouth_bottom_center[1] - mouth_right_corner[1]
    
    # Average uplift of both corners
    avg_uplift = (left_corner_uplift + right_corner_uplift) / 2.0
    
    # Normalize by the height of the mouth (0 ~ 1 range)
    # smile_strength = uplift / mouth height
    smile_strength = avg_uplift / mouth_height
    
    # Negative values are not smiling, so set to 0
    return max(0, smile_strength)


# ===========================================================
# Compute gaze direction (Gaze Direction)
# ===========================================================
def compute_gaze_direction(frame, landmarks: np.ndarray):
    """Use frame and landmarks to detect pupil position
    
    Extract eye region and detect pupil (darkest part) using HSV/binarization
    - Return value: 0 = straight ahead, 1 = looking sideways
    """
    try:
        left_eye = landmarks[33:39]
        right_eye = landmarks[39:45]
        
        # Compute gaze offset for both eyes
        left_gaze = _compute_single_eye_gaze(frame, left_eye)
        right_gaze = _compute_single_eye_gaze(frame, right_eye)
        
        # Average value
        avg_gaze_offset = (left_gaze + right_gaze) / 2
        return min(avg_gaze_offset, 1.0)  # Normalize to 0~1 range
        
    except Exception as e:
        print(f"⚠️ Gaze detection failed: {e}")
        return 1.0  # Worst value if failed


def _compute_single_eye_gaze(frame, eye_landmarks: np.ndarray):
    """Compute gaze offset for one eye
    
    Extract eye region and detect pupil (darkest area)
    - Improvement: Filter pupil size, check circularity, Canny edge detection
    """
    # Bounding box of the eye region
    eye_x_min = max(0, int(np.min(eye_landmarks[:, 0])) - 5)
    eye_y_min = max(0, int(np.min(eye_landmarks[:, 1])) - 5)
    eye_x_max = min(frame.shape[1], int(np.max(eye_landmarks[:, 0])) + 5)
    eye_y_max = min(frame.shape[0], int(np.max(eye_landmarks[:, 1])) + 5)
    
    # Check if the region is valid
    if eye_x_max - eye_x_min < 10 or eye_y_max - eye_y_min < 10:
        return 1.0
    
    # Extract the eye region
    eye_region = frame[eye_y_min:eye_y_max, eye_x_min:eye_x_max]
    
    # Convert BGR to grayscale
    gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
    
    # Histogram equalization (improve lighting variation)
    gray = cv2.equalizeHist(gray)
    
    # Find edges using Canny edge detection
    edges = cv2.Canny(gray, 50, 150)
    
    # Erosion operation to remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.erode(edges, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        # Fallback if Canny fails: Otsu threshold
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return 1.0  # Failed to find pupil
    
    # Filter contours by size and shape
    eye_width = eye_region.shape[1]
    eye_height = eye_region.shape[0]
    pupil_area_min = (eye_width * eye_height) * 0.01  # 1% of the total area
    pupil_area_max = (eye_width * eye_height) * 0.35  # 35% of the total area
    
    best_contour = None
    best_circularity = -1
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by size
        if area < pupil_area_min or area > pupil_area_max:
            continue
        
        # Calculate circularity (circularity = 4π * area / perimeter²)
        perimeter = cv2.arcLength(contour, True)
        if perimeter < 5:
            continue
        
        circularity = (4 * np.pi * area) / (perimeter ** 2)
        
        # The closer to a circle, the better (0.7 or higher is a candidate for pupil)
        if circularity > 0.6 and circularity > best_circularity:
            best_circularity = circularity
            best_contour = contour
    
    # Fallback if no appropriate pupil is found
    if best_contour is None:
        if contours:
            best_contour = max(contours, key=cv2.contourArea)
        else:
            return 1.0
    
    # Calculate the center of the pupil
    M = cv2.moments(best_contour)
    if M["m00"] == 0:
        return 1.0
    
    pupil_x = int(M["m10"] / M["m00"])
    pupil_y = int(M["m01"] / M["m00"])
    
    # Eye center (reference point)
    eye_center_x = eye_width / 2
    eye_center_y = eye_height / 2
    
    # Deviation ratio from the center (-1 ~ 1 range)
    gaze_offset_x = (pupil_x - eye_center_x) / (eye_width / 2 + 1e-6)
    gaze_offset_y = (pupil_y - eye_center_y) / (eye_height / 2 + 1e-6)
    
    # Magnitude of horizontal and vertical deviation
    gaze_magnitude = np.sqrt(gaze_offset_x**2 + gaze_offset_y**2)
    
    return min(gaze_magnitude, 1.0)  # Normalize to 0~1 range


# ===========================================================
# Main logic
# ===========================================================
def main(test_mode=False, test_video_limit=5, is_seamless=False):
    best_per_participant = {}
    all_frames_data = []  # 모든 프레임의 pose 정보 저장

    # 출력 디렉토리 생성
    NEUTRAL_POSE_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✅ Created output directory: {NEUTRAL_POSE_FRAMES_DIR}")

    # 비디오 리스트 읽기
    with open(VIDEO_LIST_FILE, "r") as f:
        video_rel_paths = [line.strip() for line in f if line.strip()]
    
    # 테스트 모드
    if test_mode:
        video_rel_paths = video_rel_paths[:test_video_limit]
        print(f"🧪 TEST MODE: Processing {len(video_rel_paths)} videos")

    for rel_path in tqdm(video_rel_paths):
        video_path = Path(rel_path)
        if not video_path.is_absolute():
            video_path = VIDEO_ROOT_DIR / rel_path
        if not video_path.exists():
            print(f"⚠️ Not found: {video_path}")
            continue

        filename = video_path.name
        participant_id = extract_participant_id(filename, is_seamless=is_seamless)
        if participant_id is None:
            print(f"⚠️ No participant ID found in {filename}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        best_expr_score = float("inf")
        best_frame = None
        best_pose = (0, 0, 0)
        best_expr = 0
        best_gaze = 1.0
        best_smile = 0.0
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
            expr_score = compute_expression_score(face["landmark_2d_106"]) if "landmark_2d_106" in face else 0.3
            gaze_angle = compute_gaze_direction(frame, face["landmark_2d_106"]) if "landmark_2d_106" in face else 1.0
            smile_strength = compute_smile_strength(face["landmark_2d_106"]) if "landmark_2d_106" in face else 0.0
            
            # Save all frame information
            all_frames_data.append({
                "participant_id": participant_id,
                "video_path": str(video_path),
                "frame_index": frame_idx,
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
                "expr_score": expr_score,
                "gaze_angle": gaze_angle,
                "smile_strength": smile_strength,
            })
            
            # Hard constraint check:
            # - Head pose: |yaw| < 10, |pitch| < 10, |roll| < 5, pose_sum < 15
            # - Gaze direction: gaze_angle < 0.4 (looking straight ahead)
            # - Smile strength: smile_strength < 7 (excluding extreme smiles)
            pose_sum = abs(yaw) + abs(pitch) + abs(roll)
            satisfies_constraint = (
                abs(yaw) < 10 and abs(pitch) < 10 and abs(roll) < 5 and pose_sum < 15
                and gaze_angle < 0.40  # Gaze is within 40% of straight ahead
                and smile_strength <= 0.8  # Exclude weak smiles
            )
            
            # Soft optimization: select the frame with the lowest expr_score that satisfies the constraint
            if satisfies_constraint and expr_score < best_expr_score:
                best_expr_score = expr_score
                best_frame = frame.copy()
                best_pose = (yaw, pitch, roll)
                best_expr = expr_score
                best_gaze = gaze_angle
                best_smile = smile_strength
                best_idx = frame_idx

            frame_idx += 1

        cap.release()

        if best_frame is not None:
            prev = best_per_participant.get(participant_id)
            if prev is None or best_expr_score < prev["expr_score"]:
                img_name = f"{participant_id}.png"
                img_path = NEUTRAL_POSE_FRAMES_DIR / img_name
                
                # Try to save the image
                success = cv2.imwrite(str(img_path), best_frame)
                if success:
                    best_per_participant[participant_id] = {
                        "video_path": str(video_path),
                        "frame_index": best_idx,
                        "yaw": best_pose[0],
                        "pitch": best_pose[1],
                        "roll": best_pose[2],
                        "expr_score": best_expr,
                        "gaze_angle": best_gaze,
                        "smile_strength": best_smile,
                        "image_path": str(img_path),
                    }
                    pose_sum = abs(best_pose[0]) + abs(best_pose[1]) + abs(best_pose[2])
                    print(f"✅ {participant_id}: best frame {best_idx} (expr:{best_expr:.4f}, gaze:{best_gaze:.4f}, smile:{best_smile:.4f}, pose_sum:{pose_sum:.2f}) → {img_path}")
                else:
                    print(f"❌ {participant_id}: Failed to save image to {img_path}")
            else:
                print(f"⏭️  {participant_id}: skipped (existing expr_score {prev['expr_score']:.4f} is better)")
        else:
            print(f"⚠️ {participant_id}: No valid frame found within hard constraints")

    # Save all frame pose information to CSV
    if all_frames_data:
        with open(ALL_FRAMES_POSE_CSV, "w", newline="") as f:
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
                    "gaze_angle",
                    "smile_strength",
                ],
            )
            writer.writeheader()
            writer.writerows(all_frames_data)
        print(f"\n💾 Saved {len(all_frames_data)} frames pose data to {ALL_FRAMES_POSE_CSV}")

    # Save best neutral pose CSV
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
                "gaze_angle",
                "smile_strength",
                "image_path",
            ],
        )
        writer.writeheader()
        for pid, info in sorted(best_per_participant.items()):
            writer.writerow({"participant_id": pid, **info})

    print(f"\n🎯 Done. {len(best_per_participant)} participants saved to {NEUTRAL_POSE_CSV}")

def save_neutral_pose_frames():
    df = pd.read_csv(NEUTRAL_POSE_CSV)
    # participant_id,video_path,frame_index,yaw,pitch,roll,expr_score,gaze_angle,smile_strength,image_path
    for _, row in tqdm(df.iterrows(), total=len(df)):
        os.makedirs(NEUTRAL_POSE_FRAMES_DIR, exist_ok=True)
        # Read video and extract the frame at frame_index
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

def save_neutral_pose_frames_from_all_frames_pose_csv():
    """
    Save neutral pose frames CSV from all frames pose CSV
    INPUT: ALL_FRAMES_POSE_CSV
    OUTPUT: NEUTRAL_POSE_CSV
    """
    df = pd.read_csv(ALL_FRAMES_POSE_CSV)
    
    def get_best_neutral_frame(group):
        # STEP 1: Apply hard constraint on head pose (yaw, pitch, roll < 20 degrees)
        valid_frames = group[
            (group['yaw'].abs() < 20) & 
            (group['pitch'].abs() < 10) & 
            (group['roll'].abs())
        ]
        
        # If no frames satisfy the hard constraint, fallback to all frames
        if len(valid_frames) == 0:
            print(f"⚠️ No frames satisfy hard constraint for participant {group['participant_id'].iloc[0]}, using all frames")
            valid_frames = group
        
        # STEP 2: Among valid frames, select based on expression, gaze, and smile
        # Normalize metrics to 0~1 range
        expr_max = max(valid_frames['expr_score'].max(), 1.0)  # Avoid division by zero
        valid_frames = valid_frames.copy()
        valid_frames['expr_norm'] = valid_frames['expr_score'] / expr_max
        
        # Apply weights to expression, gaze, and smile only
        weights = {
            'expression': 1.0,  # Expression neutrality
        }
        
        valid_frames['neutral_pose_score'] = (
            weights['expression'] * valid_frames['expr_norm']
        )
        
        # Return the frame with the lowest neutral pose score
        return valid_frames.loc[valid_frames['neutral_pose_score'].idxmin()]
    
    neutral_pose_info = df.groupby('participant_id').apply(get_best_neutral_frame).reset_index(drop=True)
    neutral_pose_info.to_csv(NEUTRAL_POSE_CSV, index=False)
    print(f"✅ Saved {len(neutral_pose_info)} neutral pose info to {NEUTRAL_POSE_CSV}")

if __name__ == "__main__":
    import sys
    
    # Process command line arguments
    test_mode = "--test" in sys.argv
    test_video_limit = 5
    
    # --test-limit N format handling
    for i, arg in enumerate(sys.argv):
        if arg == "--test-limit" and i + 1 < len(sys.argv):
            try:
                test_video_limit = int(sys.argv[i + 1])
            except ValueError:
                pass
    
    main(test_mode=test_mode, test_video_limit=test_video_limit)