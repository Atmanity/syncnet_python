import torch
import torchaudio
import numpy as np
from pathlib import Path
from torchvision import transforms
from float.data.dataset import RAVDESSDataset
import cv2
import tempfile
import subprocess
import os
import random

def save_video_from_dataset(dataset, output_path, fps=25):
    """
    Save a video using frames and audio from a dataset sample
    
    Args:
        dataset: RAVDESSDataset instance
        output_path: Path to save the output video
        fps: Frames per second for the video
    """
    # Get the first sample from the dataset
    idx = random.randint(0, len(dataset))
    sample = dataset[idx]
    
    print(f"Sample metadata: {sample['metadata']}")
    print(f"Frames shape: {sample['frames'].shape}")
    print(f"Audio shape: {sample['audio'].shape}")
    
    # Convert frames from tensor to numpy array
    # Frames are in format [T, C, H, W] with values in [-1, 1] range
    frames = sample['frames'].cpu().numpy()
    
    # Convert from [-1, 1] range to [0, 255] range
    frames = ((frames + 1) * 127.5).astype(np.uint8)
    
    # Convert from [T, C, H, W] to [T, H, W, C] for OpenCV
    frames = np.transpose(frames, (0, 2, 3, 1))
    
    # Convert from RGB to BGR for OpenCV
    frames = frames[:, :, :, ::-1]
    
    # Get video dimensions
    height, width = frames.shape[1], frames.shape[2]
    
    # Create temporary files for video and audio
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video, \
         tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
        
        temp_video_path = temp_video.name
        temp_audio_path = temp_audio.name
    
    try:
        # Save video without audio using OpenCV
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))
        
        for frame in frames:
            video_writer.write(frame)
        
        video_writer.release()
        
        # Save audio
        audio = sample['audio'].cpu()
        torchaudio.save(temp_audio_path, audio, dataset.audio_sample_rate)
        
        # Combine video and audio using ffmpeg
        cmd = [
            'ffmpeg', '-y',  # Overwrite output file
            '-i', temp_video_path,  # Input video
            '-i', temp_audio_path,  # Input audio
            '-c:v', 'libx264',  # Video codec
            '-c:a', 'aac',  # Audio codec
            '-shortest',  # End when shortest input ends
            output_path
        ]
        
        print(f"Running command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"Successfully saved video to: {output_path}")
            print(f"Video duration: {len(frames) / fps:.2f} seconds")
            print(f"Audio duration: {audio.shape[1] / dataset.audio_sample_rate:.2f} seconds")
        else:
            print(f"Error creating video: {result.stderr}")
            
    finally:
        # Clean up temporary files
        if os.path.exists(temp_video_path):
            os.unlink(temp_video_path)
        if os.path.exists(temp_audio_path):
            os.unlink(temp_audio_path)

def main():
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Create dataset
    dataset = RAVDESSDataset(
        root_dir="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS",
        window_size=50,
        transform=transform,
        audio_transform=None,
        audio_sample_rate=16000,
        fps=25,
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Save video from first sample
    output_path = "dataset_validation_sample.mp4"
    save_video_from_dataset(dataset, output_path)
    
    print(f"Validation complete! Check {output_path} to verify the dataset is working correctly.")

if __name__ == "__main__":
    main() 