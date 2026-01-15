import cv2
import numpy as np

def compute_optical_flow_motion(video_path, max_frames=300):
    cap = cv2.VideoCapture(video_path)
    prev_gray = None
    motions = []

    count = 0
    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray,
                None,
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

    cap.release()
    return float(np.mean(motions)) if motions else 0.0
