#!/usr/bin/env python3
"""
Optimized script to add emotion predictions to the Seamless dataset pose CSV.

Optimizations:
1. MTCNN initialized once and reused
2. Videos grouped by path to reuse VideoCapture objects
3. Checkpoint saving for resumable processing
4. PyTorch DataLoader for efficient prefetching
"""

import os
import cv2
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from facenet_pytorch import MTCNN
from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
import gc
import multiprocessing as mp
import argparse
import tempfile
from tools.deprecated.behavior.common_paths import all_frames_pose_csv as INPUT_CSV, all_frames_pose_csv_with_emotion as OUTPUT_CSV

# Try to import psutil for CPU affinity control
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class FrameDataset(Dataset):
    """PyTorch Dataset for efficient frame loading and face detection."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_path = row['video_path']
        frame_index = int(row['frame_index'])
        
        try:
            # Each worker independently loads the frame
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()
            cap.release()
            
            if ret and frame is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return idx, frame_rgb
            else:
                return idx, None
        except Exception as e:
            return idx, None


class EmotionPredictor:
    """Efficient emotion prediction with caching and video reuse."""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        print(f"Initializing EmotionPredictor on device: {device}")
        
        # Initialize MTCNN once
        self.mtcnn = MTCNN(
            keep_all=False, 
            post_process=False, 
            min_face_size=40, 
            device=device
        )
        
        # Initialize emotion recognizer
        model_name = get_model_list()[0]
        self.fer = EmotiEffLibRecognizer(
            engine="onnx", 
            model_name=model_name, 
            device=device
        )
        
        # Cache for video capture objects
        self.video_cache = {}
        self.emotion_cache = {}
    
    def get_video_capture(self, video_path: str) -> Optional[cv2.VideoCapture]:
        """Reuse VideoCapture object for the same video."""
        if video_path not in self.video_cache:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Warning: Could not open video {video_path}")
                return None
            self.video_cache[video_path] = cap
        return self.video_cache[video_path]
    
    def extract_frame(self, video_path: str, frame_index: int) -> Optional[np.ndarray]:
        """Extract frame from video."""
        cap = self.get_video_capture(video_path)
        if cap is None:
            return None
        
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()
            if not ret or frame is None:
                return None
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error extracting frame from {video_path} at index {frame_index}: {e}")
            return None
    
    def recognize_faces(self, frame: np.ndarray) -> List[np.ndarray]:
        """Detect faces using MTCNN."""
        try:
            bounding_boxes, probs = self.mtcnn.detect(frame, landmarks=False)
            
            if bounding_boxes is None or len(bounding_boxes) == 0:
                return []
            
            facial_images = []
            for i, bbox in enumerate(bounding_boxes):
                if probs[i] > 0.9:  # High confidence threshold
                    box = bbox.astype(int)
                    x1, y1, x2, y2 = box[0:4]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2 = min(frame.shape[1], x2)
                    y2 = min(frame.shape[0], y2)
                    if x2 > x1 and y2 > y1:
                        facial_images.append(frame[y1:y2, x1:x2, :])
            
            return facial_images
        except Exception as e:
            print(f"Error in face recognition: {e}")
            return []
    
    def predict_emotion(self, video_path: str, frame_index: int) -> Optional[str]:
        """Predict emotion for a frame with caching."""
        cache_key = (video_path, frame_index)
        
        if cache_key in self.emotion_cache:
            return self.emotion_cache[cache_key]
        
        try:
            frame = self.extract_frame(video_path, frame_index)
            if frame is None:
                self.emotion_cache[cache_key] = None
                return None
            
            facial_images = self.recognize_faces(frame)
            if len(facial_images) == 0:
                self.emotion_cache[cache_key] = None
                return None
            
            emotion, _ = self.fer.predict_emotions(facial_images[0], logits=True)
            result = emotion[0]
            self.emotion_cache[cache_key] = result
            return result
        
        except Exception as e:
            print(f"Error predicting emotion for {video_path} at frame {frame_index}: {e}")
            self.emotion_cache[cache_key] = None
            return None
    
    def cleanup(self):
        """Release video capture objects."""
        for cap in self.video_cache.values():
            cap.release()
        self.video_cache.clear()
        self.emotion_cache.clear()
        gc.collect()


def process_batch_with_gpu(args):
    """Process a batch of rows on a specific GPU."""
    gpu_id, chunk_df, device_type = args
    device = f"{device_type}:{gpu_id}" if device_type == "cuda" else device_type
    
    predictor = EmotionPredictor(device=device)
    emotions = []
    
    try:
        for idx, row in chunk_df.iterrows():
            video_path = row['video_path']
            frame_index = int(row['frame_index'])
            emotion = predictor.predict_emotion(video_path, frame_index)
            emotions.append(emotion)
    finally:
        predictor.cleanup()
    
    return emotions


def process_csv_with_emotions(
    csv_path: str,
    output_csv_path: str,
    checkpoint_path: Optional[str] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    start_row: int = 0,
    end_row: Optional[int] = None,
    num_cpus: int = 1,
    gpu_id: int = 0
) -> None:
    """
    Single GPU processing (for backward compatibility).
    
    Args:
        csv_path: Path to input CSV
        output_csv_path: Path to save output CSV
        checkpoint_path: Path to save/load checkpoint for resumable processing
        device: 'cuda' or 'cpu'
        start_row: Start row index (for parallel processing across multiple instances)
        end_row: End row index (for parallel processing across multiple instances)
        num_cpus: Number of CPU cores to limit this process to
        gpu_id: GPU ID (for automatic CPU affinity distribution)
    """
    # Limit CPU threads at process level
    cv2.setNumThreads(num_cpus)
    torch.set_num_threads(num_cpus)
    np.seterr(all='ignore')  # Suppress NumPy threading warnings
    
    # Set CPU affinity if psutil is available
    if HAS_PSUTIL:
        try:
            process = psutil.Process(os.getpid())
            cpu_count = psutil.cpu_count()
            
            # Distribute CPU cores based on GPU ID
            # GPU 0 -> CPU 0-7, GPU 1 -> CPU 8-15, etc.
            start_cpu = gpu_id * num_cpus
            end_cpu = start_cpu + num_cpus
            
            # Make sure we don't go out of bounds
            if end_cpu > cpu_count:
                print(f"Warning: Not enough CPUs. Total CPUs: {cpu_count}, requested: {end_cpu}")
                end_cpu = cpu_count
                start_cpu = max(0, end_cpu - num_cpus)
            
            selected_cpus = list(range(start_cpu, end_cpu))
            process.cpu_affinity(selected_cpus)
            print(f"CPU affinity set to cores: {selected_cpus} (GPU {gpu_id})")
        except Exception as e:
            print(f"Warning: Could not set CPU affinity: {e}")

    print(f"Loading CSV from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Slice dataframe by row range
    if end_row is None:
        end_row = len(df)
    
    df = df.iloc[start_row:end_row].reset_index(drop=True)
    print(f"Processing rows {start_row} to {end_row-1} (total: {len(df)} rows)")
    
    # Initialize checkpoint path if not provided
    if checkpoint_path is None:
        checkpoint_path = str(output_csv_path).replace('.csv', f'_checkpoint_{start_row}_{end_row}.csv')
    
    # Check if we can resume from checkpoint
    start_idx = 0
    if os.path.exists(checkpoint_path):
        print(f"Found checkpoint, resuming...")
        checkpoint_df = pd.read_csv(checkpoint_path)
        if len(checkpoint_df) > 0 and 'emotion' in checkpoint_df.columns:
            start_idx = len(checkpoint_df)
            print(f"Resuming from row {start_row + start_idx}/{end_row}")
            df_processed = checkpoint_df.copy()
        else:
            print("Checkpoint invalid, starting from beginning...")
            df_processed = None
    else:
        df_processed = None
    
    # Initialize predictor
    predictor = EmotionPredictor(device=device)
    
    try:
        print(f"Processing {len(df)} rows...\n")
        total_rows = len(df)
        
        if df_processed is None:
            emotions = []
        else:
            emotions = df_processed['emotion'].tolist()
        
        # Determine part output file
        part_output = str(output_csv_path).replace('.csv', f'_part_{start_row}_{end_row}.csv')
        
        # Create PyTorch Dataset and DataLoader for efficient prefetching
        df_to_process = df.iloc[start_idx:]
        dataset = FrameDataset(df_to_process)
        
        # num_workers=4: 4 processes load frames while GPU processes current batch
        dataloader = DataLoader(
            dataset,
            batch_size=1,  # Process one frame at a time (emotion model requires it)
            num_workers=4,  # 4 CPU workers to load frames
            pin_memory=True if device.startswith('cuda') else False,
            shuffle=False
        )
        
        # Process frames with DataLoader
        for batch_idx, (indices, frames) in enumerate(tqdm(dataloader, total=len(dataset), desc="Progress")):
            idx = start_idx + indices[0].item()
            frame = frames[0] if frames[0] is not None else None
            
            # Predict emotion (main process with GPU predictor)
            emotion_result = None
            if frame is not None:
                try:
                    frame_np = frame.numpy().astype(np.uint8)
                    # Detect faces
                    facial_images = predictor.recognize_faces(frame_np)
                    if len(facial_images) > 0:
                        emotion, _ = predictor.fer.predict_emotions(facial_images[0], logits=True)
                        emotion_result = emotion[0]
                except:
                    pass
            
            emotions.append(emotion_result)
            
            # Save checkpoint every 500 rows
            if (batch_idx + 1) % 500 == 0:
                checkpoint_data = df.iloc[:idx + 1].copy()
                checkpoint_data['emotion'] = emotions
                checkpoint_data.to_csv(checkpoint_path, index=False)

        # Add emotion column to dataframe
        df['emotion'] = emotions
        
        # Save final part file
        print(f"\nSaving part to {part_output}...")
        df.to_csv(part_output, index=False)
        
        # Clean up checkpoint
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
        
        print(f"✓ Done!")
        print(f"Part file: {os.path.basename(part_output)}")
        
    finally:
        predictor.cleanup()


def merge_emotion_parts(output_csv_path: str, num_parts: int = 4) -> None:
    """
    Merge emotion prediction parts into final CSV.
    
    Args:
        output_csv_path: Final output CSV path
        num_parts: Number of parts to merge (or can auto-detect)
    """
    print("Merging emotion prediction results...")
    
    # Find all part files
    base_path = str(output_csv_path).replace('.csv', '')
    part_files = sorted([f for f in os.listdir(os.path.dirname(str(output_csv_path)) or '.')
                        if f.startswith(os.path.basename(base_path) + '_part_')])
    
    if not part_files:
        print("No part files found!")
        return
    
    print(f"Found {len(part_files)} part files")
    
    # Read and combine all parts
    dfs = []
    for part_file in part_files:
        full_path = os.path.join(os.path.dirname(str(output_csv_path)) or '.', part_file)
        print(f"  Reading {part_file}...")
        df = pd.read_csv(full_path)
        dfs.append(df)
    
    # Concatenate
    df_final = pd.concat(dfs, ignore_index=True)
    
    # Save final
    print(f"Saving final result to {output_csv_path}...")
    df_final.to_csv(output_csv_path, index=False)
    
    # Clean up part files
    # print("Cleaning up part files...")
    # for part_file in part_files:
    #     full_path = os.path.join(os.path.dirname(output_csv_path) or '.', part_file)
    #     os.remove(full_path)
    
    print(f"✓ Merged {len(part_files)} parts into {output_csv_path}")
    
    # Print statistics
    emotion_counts = df_final['emotion'].value_counts()
    print("\n📊 Emotion distribution:")
    print(emotion_counts)
    print(f"Null emotions: {df_final['emotion'].isna().sum()}")


if __name__ == "__main__":
    # Fix CUDA + multiprocessing compatibility
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    parser = argparse.ArgumentParser(description="Add emotion predictions to pose CSV")
    parser.add_argument("--gpu-id", type=int, default=0, 
                        help="GPU ID to use (default: 0)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                        help="Device type (default: cuda)")
    parser.add_argument("--start-row", type=int, default=0,
                        help="Start row index (default: 0)")
    parser.add_argument("--end-row", type=int, default=None,
                        help="End row index (default: process all)")
    parser.add_argument("--num-cpus", type=int, default=None,
                        help="Number of CPU cores to use (default: auto-limited)")
    
    args = parser.parse_args()
    
    # Limit CPU cores to prevent bottleneck
    if args.num_cpus is None:
        # Auto-limit: if running multiple GPUs, limit CPU usage
        total_cpus = mp.cpu_count()
        # Assume up to 4 GPU instances might run in parallel
        args.num_cpus = max(1, total_cpus // 4)
    
    # Set thread limits
    os.environ['OMP_NUM_THREADS'] = str(args.num_cpus)
    os.environ['OPENBLAS_NUM_THREADS'] = str(args.num_cpus)
    os.environ['MKL_NUM_THREADS'] = str(args.num_cpus)

    print(f"input_csv: {INPUT_CSV}")
    print(f"output_csv: {OUTPUT_CSV}")
    # Construct device string with GPU ID
    if args.device == "cuda":
        device = f"cuda:{args.gpu_id}"
    else:
        device = "cpu"
    
    print(f"📊 Dataset: 827K+ rows with every 5 frames sampled\n")
    print(f"Using device: {device}")
    print(f"CPU cores limit: {args.num_cpus}")
    
    # Generate unique checkpoint path for this instance
    checkpoint_csv = str(OUTPUT_CSV).replace('.csv', f'_checkpoint_{args.start_row}_{args.end_row}.csv')
    
    process_csv_with_emotions(
        INPUT_CSV, 
        OUTPUT_CSV, 
        checkpoint_path=checkpoint_csv, 
        device=device,
        start_row=args.start_row,
        end_row=args.end_row,
        num_cpus=args.num_cpus,
        gpu_id=args.gpu_id
    )
    merge_emotion_parts(OUTPUT_CSV)