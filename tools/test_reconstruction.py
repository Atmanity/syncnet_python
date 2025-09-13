"""
Test FLOAT's motion autoencoder reconstruction capabilities.

This script evaluates the model's ability to reconstruct facial images and videos through:
1. Same-identity reconstruction: Encodes and decodes the same person's face/video
2. Cross-identity reconstruction: Applies one person's motion to another's appearance

The script processes a batch of input images or videos and generates both types of reconstructions,
using Sam Altman as the fixed cross-identity target for comparison.

Examples:
    # Image reconstruction
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./ python tools/test_reconstruction.py \
        --input_img_list_text reconstruction_test.txt \
        --save_dir reconstruction_results \
        --lia_path checkpoints/float.pth \
        --ref_path assets/sam_altman.webp

    # Video reconstruction
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./ python tools/test_reconstruction.py \
        --input_video_list_text video_reconstruction_test.txt \
        --save_dir reconstruction_results \
        --lia_path checkpoints/float.pth \
        --ref_path assets/sam_altman.webp \
        --no_crop

Arguments:
    --input_img_list_text: Text file with input image paths (one per line)
    --input_video_list_text: Text file with input video paths (one per line)
    --save_dir: Output directory for reconstructed images/videos
    --lia_path: Path to the trained FLOAT checkpoint. The code uses the LIA version of the checkpoint.
    --ref_path: Path to the reference image for cross-identity reconstruction.
    --fps: Frame rate for video output (default: 25)
    --max_frames: Maximum number of frames to process per video (default: 150)

Output:
    For each input 'file.ext':
    - Images: file.jpg (same-identity), file_cross_identity.jpg (cross-identity)  
    - Videos: file.mp4 (same-identity), file_cross_identity.mp4 (cross-identity)
"""

from generate import DataProcessor
from generate import InferenceOptions
from float.models.FLOAT import FLOAT
import torch
from torchvision.utils import save_image
import torchvision
import os
import cv2
import numpy as np
import torch.nn.functional as F
import argparse
from pathlib import Path
from float.utils import read_txt
from tqdm import tqdm
import tempfile
import subprocess
from typing import Tuple

def read_video_frames(video_path: str, max_frames: int = 150) -> np.ndarray:
    """Read frames from video file.
    
    Args:
        video_path: Path to the video file
        max_frames: Maximum number of frames to read
        
    Returns:
        numpy array of shape (num_frames, H, W, C) in RGB format
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    
    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        frame_count += 1
    
    cap.release()
    
    if not frames:
        raise ValueError(f"Could not read any frames from {video_path}")
    
    return np.array(frames)

def save_video_frames(frames: torch.Tensor, video_path: str, fps: int = 25) -> None:
    """Save tensor frames as video file.
    
    Args:
        frames: Tensor of shape (num_frames, C, H, W) with values in [-1, 1]
        video_path: Output video file path
        fps: Frame rate for output video
    """
    # Convert from (T, C, H, W) to (T, H, W, C) and normalize to [0, 255]
    frames = frames.permute(0, 2, 3, 1)
    frames = frames.detach().clamp(-1, 1).cpu()
    frames = ((frames + 1) / 2 * 255).type(torch.uint8)
    
    # Save video using torchvision
    torchvision.io.write_video(video_path, frames, fps=fps)

def process_video_reconstruction(
    video_path: str, 
    model, 
    data_processor, 
    opt,
    s_r_cross_identity,
    s_r_feats_cross_identity
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Process video frames through reconstruction pipeline.
    
    Args:
        video_path: Path to input video
        model: FLOAT model with motion autoencoder
        data_processor: DataProcessor instance
        opt: Options object
        s_r_cross_identity: Cross-identity source latent
        s_r_feats_cross_identity: Cross-identity source features
        
    Returns:
        Tuple of (same_identity_frames, cross_identity_frames)
    """
    # Read video frames
    frames = read_video_frames(video_path, opt.max_frames)
    
    reconstructed_frames = []
    cross_identity_frames = []
    
    print(f"Processing {len(frames)} frames from {video_path}")
    
    for frame in tqdm(frames, desc="Processing frames"):
        # Process frame through data processor
        processed_frame = data_processor.process_img(frame)
        frame_tensor = data_processor.transform(image=processed_frame)['image'].unsqueeze(0)
        frame_tensor = frame_tensor.to(opt.device)
        
        with torch.no_grad():
            # Encode the frame into latent
            s_r, _, s_r_feats = model.motion_autoencoder.enc(frame_tensor, input_target=None)
            r_s_lambda = model.motion_autoencoder.enc.fc(s_r)
            r_s = model.motion_autoencoder.dec.direction(r_s_lambda)
            
            # Same-identity reconstruction
            s_r_d_t = s_r + r_s
            img_recon, _ = model.motion_autoencoder.dec(s_r_d_t, alpha=None, feats=s_r_feats)
            reconstructed_frames.append(img_recon[0])
            
            # Cross-identity reconstruction
            s_r_d_t_cross = s_r_cross_identity + r_s
            img_recon_cross, _ = model.motion_autoencoder.dec(s_r_d_t_cross, alpha=None, feats=s_r_feats_cross_identity)
            cross_identity_frames.append(img_recon_cross[0])
    
    return torch.stack(reconstructed_frames), torch.stack(cross_identity_frames)

def main():

    # Create InferenceOptions and add our custom arguments
    opt_parser = InferenceOptions()
    parser = opt_parser.initialize(argparse.ArgumentParser())
    
    # Add batch processing arguments
    parser.add_argument("--input_img_list_text", type=str, help="Text file containing input images")
    parser.add_argument("--input_video_list_text", type=str, help="Text file containing input videos")
    parser.add_argument("--save_dir", type=str, default="reconstruction_results", help="Directory containing saved images/videos")
    parser.add_argument("--max_frames", type=int, default=150, help="Maximum number of frames to process per video")
    
    opt = parser.parse_args()
    opt.rank, opt.ngpus  = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if opt.ref_path is None:
        opt.ref_path = 'assets/sam_altman.webp'

    # Validate input arguments
    if not opt.input_img_list_text and not opt.input_video_list_text:
        parser.error("Either --input_img_list_text or --input_video_list_text must be provided")

    print(opt)

    os.makedirs(opt.save_dir, exist_ok=True)

    data_processor = DataProcessor(opt)

    model = FLOAT(opt)
    state_dict = torch.load(opt.lia_path)
    model.motion_autoencoder.load_state_dict({k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")})
    model.cuda()
    model.eval()

    ### For cross-identity test
    s_cross_identity = data_processor.default_img_loader(opt.ref_path)
    s_cross_identity = data_processor.process_img(s_cross_identity)
    s_cross_identity = data_processor.transform(image=s_cross_identity)['image'].unsqueeze(0)
    s_cross_identity = s_cross_identity.to(opt.device)
    s_r_cross_identity, _, s_r_feats_cross_identity = model.motion_autoencoder.enc(s_cross_identity, input_target=None)

    # Process images if provided
    if opt.input_img_list_text:
        input_img_list = read_txt(opt.input_img_list_text)
        print(f"Processing {len(input_img_list)} images...")
        
        for idx, ref_path in enumerate(tqdm(input_img_list, desc="Processing images")):
            save_img_path = os.path.join(opt.save_dir, f"{Path(ref_path).stem}.jpg")
            save_img_path_cross_identity = os.path.join(opt.save_dir, f"{Path(ref_path).stem}_cross_identity.jpg")
            Path(save_img_path).parent.mkdir(parents=True, exist_ok=True)
            
            s = data_processor.default_img_loader(ref_path)
            s = data_processor.process_img(s)
            s = data_processor.transform(image=s)['image'].unsqueeze(0)
            s = s.to(opt.device)

            with torch.no_grad():
                ### Encode the image into latent
                s_r, _, s_r_feats = model.motion_autoencoder.enc(s, input_target=None)
                r_s_lambda = model.motion_autoencoder.enc.fc(s_r)
                r_s = model.motion_autoencoder.dec.direction(r_s_lambda)
                ### Decode the latent into image
                s_r_d_t = s_r + r_s
                img_recon, _ = model.motion_autoencoder.dec(s_r_d_t, alpha=None, feats=s_r_feats)
                vid = img_recon.detach().clamp(-1, 1).cpu()[0]
                vid_normalized = (vid + 1) / 2
                save_image(vid_normalized, save_img_path)

                ### Cross-identity test
                s_r_d_t = s_r_cross_identity + r_s
                img_recon_cross_identity, _ = model.motion_autoencoder.dec(s_r_d_t, alpha=None, feats=s_r_feats_cross_identity)
                vid_cross_identity = img_recon_cross_identity.detach().clamp(-1, 1).cpu()[0]
                vid_cross_identity_normalized = (vid_cross_identity + 1) / 2
                save_image(vid_cross_identity_normalized, save_img_path_cross_identity)
    
    # Process videos if provided
    if opt.input_video_list_text:
        input_video_list = read_txt(opt.input_video_list_text)
        print(f"Processing {len(input_video_list)} videos...")
        
        for idx, video_path in enumerate(input_video_list):
            print(f"\nProcessing video {idx+1}/{len(input_video_list)}: {video_path}")
            
            save_video_path = os.path.join(opt.save_dir, f"{Path(video_path).stem}.mp4")
            save_video_path_cross_identity = os.path.join(opt.save_dir, f"{Path(video_path).stem}_cross_identity.mp4")
            Path(save_video_path).parent.mkdir(parents=True, exist_ok=True)
            
            try:
                # Process video through reconstruction pipeline
                same_identity_frames, cross_identity_frames = process_video_reconstruction(
                    video_path, model, data_processor, opt, s_r_cross_identity, s_r_feats_cross_identity
                )
                
                # Save reconstructed videos
                save_video_frames(same_identity_frames, save_video_path, opt.fps)
                save_video_frames(cross_identity_frames, save_video_path_cross_identity, opt.fps)
                
                print(f"Saved reconstructions:")
                print(f"  Same-identity: {save_video_path}")
                print(f"  Cross-identity: {save_video_path_cross_identity}")
                
            except Exception as e:
                print(f"Error processing {video_path}: {e}")
                continue

if __name__ == "__main__":
    main()