#!/usr/bin/env python3
"""
Add emotion predictions to the pose CSV.

This script:
1. Reads the pose CSV created by _02_1_create_master_csv.py
2. Extracts emotions for each frame using MTCNN + EmotiEffLib
3. Saves the result to a new CSV with emotion column added

Optimizations:
- MTCNN initialized once and reused
- PyTorch DataLoader for efficient prefetching
- GPU acceleration
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from facenet_pytorch import MTCNN
from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from tools.behavior.common_paths import all_video_csv as CSV_PATH


class FrameDataset(Dataset):
    """Dataset for efficient frame loading from pose CSV."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_path = row['video_path']
        frame_index = int(row['frame_index'])
        
        try:
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()
            cap.release()
            
            if ret and frame is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return idx, frame_rgb
            else:
                return idx, None
        except Exception:
            return idx, None


def add_emotion_to_csv(
    csv_path: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> None:
    """
    Add emotion predictions to pose CSV (updates the same file).
    
    Args:
        csv_path: Path to pose CSV (will be updated in-place)
        device: 'cuda' or 'cpu'
    """
    print(f"Loading CSV from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Total frames: {len(df)}")
    
    # Initialize emotion recognition models
    print(f"Initializing emotion recognition on device: {device}")
    
    # Initialize MTCNN for face detection
    mtcnn = MTCNN(
        keep_all=False,
        post_process=False,
        min_face_size=40,
        device=device
    )
    
    # Initialize EmotiEffLib for emotion recognition
    model_name = get_model_list()[0]
    fer = EmotiEffLibRecognizer(
        engine="onnx",
        model_name=model_name,
        device=device
    )
    
    # Create DataLoader for efficient prefetching
    dataset = FrameDataset(df)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=4,
        pin_memory=True if device == "cuda" else False,
        shuffle=False
    )
    
    # Process frames with GPU while workers load next frames
    emotion_list = []
    for batch_idx, (indices, frames) in enumerate(tqdm(dataloader, desc="Extracting emotions")):
        frame = frames[0] if frames[0] is not None else None
        
        if frame is not None:
            try:
                frame_np = frame.numpy().astype(np.uint8)
                bounding_boxes, probs = mtcnn.detect(frame_np, landmarks=False)
                
                if bounding_boxes is not None and len(bounding_boxes) > 0 and probs[0] > 0.9:
                    bbox = bounding_boxes[0].astype(int)
                    x1, y1, x2, y2 = bbox[0:4]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame_np.shape[1], x2), min(frame_np.shape[0], y2)
                    
                    if x2 > x1 and y2 > y1:
                        face_img = frame_np[y1:y2, x1:x2, :]
                        emotion, _ = fer.predict_emotions(face_img, logits=True)
                        emotion_list.append(emotion[0])
                    else:
                        emotion_list.append(None)
                else:
                    emotion_list.append(None)
            except:
                emotion_list.append(None)
        else:
            emotion_list.append(None)
    
    # Add emotion column
    df['emotion'] = emotion_list
    
    # Save result (overwrite the same file)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Done! Emotion column added to: {csv_path}")
    
    # Print statistics
    emotion_counts = df['emotion'].value_counts()
    print(f"\n📊 Emotion distribution:")
    print(emotion_counts)
    print(f"Null emotions: {df['emotion'].isna().sum()}")


if __name__ == "__main__":
    add_emotion_to_csv(CSV_PATH)

