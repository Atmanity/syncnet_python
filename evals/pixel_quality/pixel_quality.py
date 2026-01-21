import os
import cv2
import numpy as np

# -------------------------
# Load frames (grayscale)
# -------------------------
def load_video_frames(video_path, max_frames=None, stride=1):
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
            if max_frames is not None and len(frames) >= max_frames:
                break
        idx += 1

    cap.release()
    return frames

def load_image_or_video_frames(input_path, max_frames=None, stride=1):
    """
    Load frames from either an image or video file.

    Args:
        input_path: Path to image or video file
        max_frames: Maximum number of frames to load (for videos)
        stride: Frame stride (for videos)

    Returns:
        List of grayscale frames
    """
    # Check if it's likely an image file
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    ext = os.path.splitext(input_path)[1].lower()

    if ext in image_extensions:
        # Load as image
        img = cv2.imread(input_path)
        if img is None:
            raise ValueError(f"Could not load image: {input_path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return [gray]
    else:
        # Try to load as video
        return load_video_frames(input_path, max_frames, stride)

def iter_video_gray_frames(video_path, max_frames=None, stride=1):
    cap = cv2.VideoCapture(video_path)
    idx = 0
    yielded = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if idx % stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            yield gray
            yielded += 1
            if max_frames is not None and yielded >= max_frames:
                break

        idx += 1

    cap.release()

# -------------------------
# BRISQUE
# -------------------------
def create_brisque(model_path, range_path):
    q = cv2.quality
    if hasattr(q, "QualityBRISQUE_create"):
        return q.QualityBRISQUE_create(model_path, range_path)
    if hasattr(q, "QualityBRISQUE"):
        cls = q.QualityBRISQUE
        if hasattr(cls, "create"):
            return cls.create(model_path, range_path)
    raise RuntimeError(
        "BRISQUE is not available in this OpenCV build. "
        "Make sure opencv-contrib-python is installed."
    )

def compute_brisque(video_path,
                    model_path="pixel_quality/brisque_model_live.yml",
                    range_path="pixel_quality/brisque_range_live.yml"):

    brisque = create_brisque(model_path, range_path)
    cap = cv2.VideoCapture(video_path)
    scores = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        val = brisque.compute(gray)  # (score, scale, sharpness, contrast)
        if isinstance(val, (tuple, list)):
            score = float(val[0])
        elif isinstance(val, (float, int)):
            score = float(val)
        else:
            score = float(val[0][0])
        scores.append(score)

    cap.release()

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "frames": len(scores),
        "per_frame": scores
    }

def compute_brisque_from_frames(
    frames,
    model_path="pixel_quality/brisque_model_live.yml",
    range_path="pixel_quality/brisque_range_live.yml",
):
    brisque = create_brisque(model_path, range_path)
    scores = []

    for gray in frames:
        val = brisque.compute(gray)
        if isinstance(val, (tuple, list)):
            score = float(val[0])
        elif isinstance(val, (float, int)):
            score = float(val)
        else:
            score = float(val[0][0])
        scores.append(score)
    
    min_idx_val = np.argmin(scores), scores[np.argmin(scores)]
    max_idx_val = np.argmax(scores), scores[np.argmax(scores)]

    return {
        "mean": float(np.mean(scores)) if scores else 0.0,
        "std": float(np.std(scores)) if scores else 0.0,
        "frames": len(scores),
        "per_frame": scores,
        "min_idx_val": min_idx_val,
        "max_idx_val": max_idx_val,
    }

# -------------------------
# Sharpness (Laplacian variance)
# -------------------------
def compute_sharpness(input_path):
    # frames = load_video_frames(video_path)
    frames = load_image_or_video_frames(input_path)
    scores = [cv2.Laplacian(f, cv2.CV_64F).var() for f in frames]
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "frames": len(scores),
        "per_frame": scores
    }

def compute_sharpness_from_frames(frames):
    scores = [
        cv2.Laplacian(f, cv2.CV_64F).var()
        for f in frames
    ]

    min_idx_val = np.argmin(scores), scores[np.argmin(scores)]
    max_idx_val = np.argmax(scores), scores[np.argmax(scores)]

    return {
        "mean": float(np.mean(scores)) if scores else 0.0,
        "std": float(np.std(scores)) if scores else 0.0,
        "frames": len(scores),
        "per_frame": scores,
        "min_idx_val": min_idx_val,
        "max_idx_val": max_idx_val,
    }


def compute_sharpness_from_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")

    score = cv2.Laplacian(img, cv2.CV_64F).var()

    return {
        "mean": float(score),
        "std": 0.0,
        "frames": 1,
        "per_frame": [float(score)],
    }

# -------------------------
# Temporal flicker
# -------------------------
def compute_temporal_flicker(video_path):
    frames = load_video_frames(video_path)
    diffs = [np.mean(np.abs(frames[i].astype(np.float32) - frames[i-1].astype(np.float32)))
             for i in range(1, len(frames))]
    return {
        "mean": float(np.mean(diffs)),
        "std": float(np.std(diffs)),
        "frames": len(diffs),
        "per_frame": diffs
    }

def compute_flicker_from_frames(frames):
    if not frames:
        return {
            "mean": 0.0,
            "std": 0.0,
            "frames": 0,
            "per_frame": [],
        }

    diffs = [0.0]  # first frame has no previous

    for i in range(1, len(frames)):
        diff = np.mean(
            np.abs(
                frames[i].astype(np.float32)
                - frames[i - 1].astype(np.float32)
            )
        )
        diffs.append(float(diff))

    # Exclude first dummy frame from stats (same as typical flicker impl)
    valid_diffs = diffs[1:] if len(diffs) > 1 else [0.0]

    return {
        "mean": float(np.mean(valid_diffs)),
        "std": float(np.std(valid_diffs)),
        "frames": len(diffs),
        "per_frame": diffs,
    }

# -------------------------
# Pixel quality (summary)
# -------------------------
def compute_pixel_quality(video_path, gt_video_path=None, gt_image_path=None):
    brisque_results = compute_brisque(video_path)
    sharpness_results = compute_sharpness(video_path)
    flicker_results = compute_temporal_flicker(video_path)

    results = {
        "brisque_mean": brisque_results["mean"],
        "brisque_std": brisque_results["std"],
        "sharpness_mean": sharpness_results["mean"],
        "sharpness_std": sharpness_results["std"],
        "flicker_mean": flicker_results["mean"],
        "flicker_std": flicker_results["std"],
        "frames": brisque_results["frames"]
    }

    # gt
    if gt_video_path is not None:
        gt_vid_sharpness_results = compute_sharpness(gt_video_path)
        results["ref_vid_sharpness_mean"] = gt_vid_sharpness_results["mean"]
    if gt_image_path is not None:
        gt_img_sharpness_results = compute_sharpness(gt_image_path)
        results["ref_img_sharpness_mean"] = gt_img_sharpness_results["mean"]

    per_frame_scores = {
        "brisque": brisque_results["per_frame"],
        "sharpness": sharpness_results["per_frame"],
        "flicker": [0.0] + flicker_results["per_frame"]  # add 0 for first frame
    }

    return results, per_frame_scores

def compute_pixel_quality_frame(video_path, gt_video_path=None, gt_image_path=None, max_frames=None, stride=1):
    frames = list(
        iter_video_gray_frames(video_path, max_frames, stride)
    )

    brisque_results = compute_brisque_from_frames(frames)
    sharpness_results = compute_sharpness_from_frames(frames)
    flicker_results = compute_flicker_from_frames(frames)

    results = {
        "brisque_mean": brisque_results["mean"],
        "brisque_std": brisque_results["std"],
        "brisque_min_idx_val": brisque_results["min_idx_val"],
        "brisque_max_idx_val": brisque_results["max_idx_val"],
        "sharpness_mean": sharpness_results["mean"],
        "sharpness_std": sharpness_results["std"],
        "sharpness_min_idx_val": sharpness_results["min_idx_val"],
        "sharpness_max_idx_val": sharpness_results["max_idx_val"],
        "flicker_mean": flicker_results["mean"],
        "flicker_std": flicker_results["std"],
        "frames": len(frames),
    }

    # gt
    if gt_video_path is not None:
        gt_vid_sharpness_results = compute_sharpness(gt_video_path)
        results["ref_vid_sharpness_mean"] = gt_vid_sharpness_results["mean"]
    if gt_image_path is not None:
        gt_img_sharpness_results = compute_sharpness_from_image(gt_image_path)
        results["ref_img_sharpness_mean"] = gt_img_sharpness_results["mean"]

    per_frame_scores = {
        "brisque": brisque_results["per_frame"],
        "sharpness": sharpness_results["per_frame"],
        "flicker": [0.0] + flicker_results["per_frame"]  # add 0 for first frame
    }

    return results, per_frame_scores

# -------------------------
# Annotate video with scores
# -------------------------
def annotate_video_with_scores(video_path, per_frame_scores, output_path):
    """
    Overlay per-frame BRISQUE, Sharpness, Flicker scores on the top-right corner
    of the video and save it.
    Returns the annotated video path.
    """
    cap = cv2.VideoCapture(video_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    color = (255, 0, 0)
    thickness = 2

    mb = np.mean(per_frame_scores["brisque"])
    ms = np.mean(per_frame_scores["sharpness"])
    mf = np.mean(per_frame_scores["flicker"])

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Get per-frame scores
        b = per_frame_scores["brisque"][frame_idx]
        s = per_frame_scores["sharpness"][frame_idx]
        f = per_frame_scores["flicker"][frame_idx]

        text = f"B: {b:.2f} | S: {s:.2f} | F: {f:.2f} | {mb:.2f}/{ms:.2f}/{mf:.2f}"
        text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
        text_x = width - text_size[0] - 10
        text_y = 30
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, color, thickness)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Annotated video saved to: {output_path}")
    return output_path
