import cv2
import numpy as np

def compute_optical_flow_motion(video_path, max_frames=300, stride=1, scale=0.5):
    """
    Compute optical flow motion using Farneback.
    
    Args:
        video_path: Path to video
        max_frames: Maximum frames to process
        stride: Process every `stride` frames
        scale: Resize factor for width/height (0.5 = half size)
    
    Returns:
        Average motion magnitude per frame
    """
    cap = cv2.VideoCapture(video_path)
    prev_gray = None
    motions = []
    count = 0
    idx = 0

    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % stride == 0:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Downsize for faster optical flow
            if scale != 1.0:
                new_w = int(gray.shape[1] * scale)
                new_h = int(gray.shape[0] * scale)
                gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # Compute flow
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0
                )
                mag = np.linalg.norm(flow, axis=2)
                motions.append(np.mean(mag))

            prev_gray = gray
            count += 1

        idx += 1

    cap.release()
    return float(np.mean(motions)) if motions else 0.0


def compute_sparse_flow_motion(frames, max_corners=200):
    prev = frames[0]
    prev_pts = cv2.goodFeaturesToTrack(
        prev,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=7
    )

    motions = []

    for gray in frames[1:]:
        pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev, gray, prev_pts, None
        )

        good_prev = prev_pts[status == 1]
        good_curr = pts[status == 1]

        if len(good_prev) > 0:
            mag = np.linalg.norm(good_curr - good_prev, axis=1)
            motions.append(float(np.mean(mag)))

        prev, prev_pts = gray, good_curr.reshape(-1, 1, 2)

    return float(np.mean(motions)) if motions else 0.0
