"""
Save video motion latent
Output: video_path_to_motion_latent.pth. It is a dictionary that maps video path to torch tensor of motion latent.
"""

from pathlib import Path
import torch
import cv2
import argparse

def save_video_motion_latent(
    root_dir: str,
    video_list_file: str,
    r_s_path: str,
    save_path: str,
):
    """
    Save all preprocessed data to a single HDF5 file with half precision and compression
    """
    # Load the precomputed latents
    r_s_all = torch.load(r_s_path)
    print(f"Loaded latents with shape: {r_s_all.shape}")

    # Read video paths from text file and create frame mapping
    root_path = Path(root_dir)
    video_paths = []
    with open(video_list_file, 'r') as f:
        for line in f:
            relative_path = line.strip()
            if relative_path:  # Skip empty lines
                video_path = root_path / relative_path
                if video_path.exists() and video_path.is_file():
                    video_paths.append(str(video_path.resolve()))
                else:
                    print(f"Warning: Video file not found: {video_path}")

    video_path_to_motion_latent = {}
    global_frame_idx = 0
    for video_path in video_paths:
        # Get video frame count
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            # Map each frame to its global latent index
            for frame_idx in range(frame_count):
                if frame_idx == 0:
                    video_path_to_motion_latent[video_path] = [r_s_all[global_frame_idx]]
                else:
                    video_path_to_motion_latent[video_path].append(r_s_all[global_frame_idx])
                global_frame_idx += 1
            video_path_to_motion_latent[video_path] = torch.stack(video_path_to_motion_latent[video_path]).detach().cpu()
        else:
            print(f"Warning: Could not open video: {video_path}")

    assert global_frame_idx == r_s_all.shape[0], f"Number of frames {global_frame_idx} does not match number of latents {r_s_all.shape[0]}"
    torch.save(video_path_to_motion_latent, save_path)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Save video motion latent')
    parser.add_argument('--root_dir', type=str, default="data/video-dataset",
                        help='Root directory of the dataset')
    parser.add_argument('--video_list_file', type=str, default="video_list.txt",
                        help='Text file containing relative paths to video files')
    parser.add_argument('--r_s_path', type=str, default="latents.pth",
                        help='Path to latents file')
    parser.add_argument('--save_path', type=str, default="video_path_to_motion_latent.pth",
                        help='Path to save video path to motion latent file')
    args = parser.parse_args()

    root_dir = args.root_dir # Path to videos root directory
    video_list_file = args.video_list_file # Path to video list file
    r_s_path = args.r_s_path # Path to latents file
    save_path = args.save_path # Path to save video path to motion latent file
    save_video_motion_latent(root_dir, video_list_file, r_s_path, save_path)