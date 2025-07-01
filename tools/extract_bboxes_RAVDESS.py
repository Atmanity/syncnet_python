import torch
import numpy as np
import cv2
import face_alignment
from pathlib import Path
from tqdm import tqdm
import json
import os
from collections import defaultdict
from typing import Tuple
from tqdm import tqdm
import argparse

# Constants
INPUT_SIZE = 512  # Standard size for face crops

def main(args):
    root_dir = Path(args.root_dir)
    output_file = args.output_file
    cropped_faces_dir = Path(args.cropped_faces_dir)  # Directory for cropped faces

    # Initialize face alignment with GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                    flip_input=False,
                                    device=device)

    @torch.no_grad()
    def process_img(img: np.ndarray, mult: int) -> Tuple[int, int, int, int, float]:
        resized_img = cv2.resize(img, dsize=(0, 0), fx = mult, fy = mult, interpolation=cv2.INTER_AREA if mult < 1. else cv2.INTER_CUBIC)
        bboxes = fa.face_detector.detect_from_image(resized_img)
        bboxes = [(int(x1 / mult), int(y1 / mult), int(x2 / mult), int(y2 / mult), score) for (x1, y1, x2, y2, score) in bboxes if score > 0.95]
        if not bboxes:
            return None
        return bboxes[0]  # Just use first bbox

    # Process videos
    all_results = []

    for actor_dir in sorted(root_dir.glob("Actor_*")):
        print(actor_dir)
        for video_dir in sorted(actor_dir.iterdir()):
            if video_dir.is_dir():
                frames = sorted(video_dir.glob("*.jpg"))
                if not frames:
                    continue

            # Process first frame
            first_frame = frames[0]
            img = cv2.imread(str(first_frame))
            if img is None:
                print(f"Failed to read image: {first_frame}")
                continue

            mult = 360. / img.shape[0]
            bbox = process_img(img, mult)

            if bbox is None:
                print(f"No face detected in first frame: {first_frame}")
                continue

            # Calculate crop parameters
            bsy = int((bbox[3] - bbox[1]) / 2)
            bsx = int((bbox[2] - bbox[0]) / 2)
            my = int((bbox[1] + bbox[3]) / 2)
            mx = int((bbox[0] + bbox[2]) / 2)
            bs = int(max(bsy, bsx) * 1.6)

            # Process all frames
            for frame in frames:
                frame_img = cv2.imread(str(frame))
                if frame_img is None:
                    print(f"Failed to read image: {frame}")
                    continue

                # Add padding
                frame_img = cv2.copyMakeBorder(frame_img, bs, bs, bs, bs, cv2.BORDER_CONSTANT, value=(255, 255, 255))

                # Adjust center coordinates after padding
                my_padded = my + bs
                mx_padded = mx + bs

                # Ensure crop coordinates are within image bounds
                h, w = frame_img.shape[:2]
                crop_y1 = max(0, my_padded - bs)
                crop_y2 = min(h, my_padded + bs)
                crop_x1 = max(0, mx_padded - bs)
                crop_x2 = min(w, mx_padded + bs)

                # Crop and resize
                crop_img = frame_img[crop_y1:crop_y2, crop_x1:crop_x2]
                if crop_img.size == 0:
                    print(f"Invalid crop for frame: {frame}")
                    continue

                crop_img = cv2.resize(crop_img, dsize=(INPUT_SIZE, INPUT_SIZE),
                                    interpolation=cv2.INTER_AREA if mult < 1. else cv2.INTER_CUBIC)

                # Create output path maintaining directory structure
                rel_path = frame.relative_to(root_dir)
                output_path = cropped_faces_dir / rel_path.with_suffix(".jpg")
                output_path.parent.mkdir(parents=True, exist_ok=True)

                # Save cropped face
                cv2.imwrite(str(output_path), crop_img)
                all_results.append((str(frame), bbox))

    # Save results
    bbox_dict = {path: bbox for path, bbox in all_results}
    with open(output_file, 'w') as f:
        json.dump(bbox_dict, f, indent=2)

    print(f"Processed {len(all_results)} images. Results saved to {output_file}")
    print(f"Cropped faces saved to {cropped_faces_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS")
    parser.add_argument("--output_file", type=str, default="ravdess_bboxes_highres.json")
    parser.add_argument("--cropped_faces_dir", type=str, default="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/cropped_highres")
    args = parser.parse_args()

    main(args)