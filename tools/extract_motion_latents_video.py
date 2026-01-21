from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor
from PIL import Image
import h5py
from float.utils import extract_latents
import numpy as np
import os
import cv2
import csv

class VideoDatasetPreprocess(Dataset):
    def __init__(
        self,
        root_dir,
        video_list_file,
        rank=0,
        world_size=1,
        index_csv: str = None,
    ):
        """
        Args:
            root_dir (str): Root directory of the dataset
            video_list_file (str): Path to text file containing video file paths relative to root_dir (one per line)
            rank (int): Current GPU rank (0-indexed)
            world_size (int): Total number of GPUs
        """
        self.root_dir = Path(root_dir)
        self.video_list_file = Path(video_list_file)
        self.rank = rank
        self.world_size = world_size
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        # Video cache for sequential access
        self.current_video_path = None
        self.current_video_cap = None
        self.current_video_frame_idx = -1

        self.index_dataset(index_csv)

    def index_dataset(self, index_csv: str = None):
        # Read video paths from text file
        video_paths = []
        with open(self.video_list_file, 'r') as f:
            for line in f:
                relative_path = line.strip()
                if relative_path:  # Skip empty lines
                    video_path = self.root_dir / relative_path
                    if video_path.exists() and video_path.is_file():
                        video_paths.append(video_path)
                    else:
                        print(f"Warning: Video file not found: {video_path}")

        # Get all frames from all videos and collect frame indices
        all_frame_items = []  # Each item will be (video_path, frame_index, global_frame_index)
        frame_indices_list = [] # Each item will be (relative_video_path, global_start_idx, global_end_idx)
        global_frame_idx = 0

        for video_path in video_paths:
            # Get video frame count
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()

                # Add all frames from this video
                for frame_idx in range(frame_count):
                    all_frame_items.append((video_path, frame_idx, global_frame_idx))
                    global_frame_idx += 1
                # frame_indices_list.append((os.path.relpath(video_path, self.root_dir), global_frame_idx - frame_count, global_frame_idx))
                frame_indices_list.append((video_path, global_frame_idx - frame_count, global_frame_idx))
            else:
                print(f"Warning: Could not open video: {video_path}")

        # Partition the dataset based on rank and world_size
        total_samples = len(all_frame_items)
        samples_per_rank = total_samples // self.world_size
        start_idx = self.rank * samples_per_rank

        if self.rank == self.world_size - 1:  # Last rank gets any remaining samples
            end_idx = total_samples
        else:
            end_idx = start_idx + samples_per_rank

        self.frame_items = all_frame_items[start_idx:end_idx]
        # save to index csv, within each rank
        if index_csv is not None:
            index_csv = index_csv.replace(".csv", f"_rank{self.rank}.csv")
            with open(index_csv, 'w') as f:
                writer = csv.writer(f)
                writer.writerow(['VideoPath', 'StartIdx', 'EndIdx']) # header
                for relative_video_path, global_start_idx, global_end_idx in frame_indices_list:
                    writer.writerow([relative_video_path, global_start_idx, global_end_idx])

        print(f"Rank {self.rank}/{self.world_size}: Processing {len(self.frame_items)} samples from {len(video_paths)} videos (indices {start_idx}:{end_idx})")

        ### for debug
        # self.frame_items = self.frame_items[:len(self.frame_items)//10]

    def _get_frame_from_video(self, video_path, frame_idx):
        """Get a specific frame from video with caching for sequential access."""

        # Check if we need to open a new video or seek to a different position
        if (self.current_video_path != video_path or
            self.current_video_cap is None or
            not self.current_video_cap.isOpened()):

            # Close previous video if open
            if self.current_video_cap is not None:
                self.current_video_cap.release()

            # Open new video
            self.current_video_cap = cv2.VideoCapture(str(video_path))
            self.current_video_path = video_path
            self.current_video_frame_idx = -1

            if not self.current_video_cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_path}")

        # If we need a frame that's not the next sequential frame, seek to it
        if frame_idx != self.current_video_frame_idx + 1:
            self.current_video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.current_video_frame_idx = frame_idx - 1

        # Read the frame
        ret, frame = self.current_video_cap.read()
        if not ret:
            raise RuntimeError(f"Failed to read frame {frame_idx} from video: {video_path}")

        self.current_video_frame_idx = frame_idx

        # Convert BGR to RGB (OpenCV uses BGR by default)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return frame

    def __getitem__(self, idx):
        video_path, frame_idx, _ = self.frame_items[idx]

        # Get frame from video
        frame_array = self._get_frame_from_video(video_path, frame_idx)

        # Convert to PIL Image
        frame = Image.fromarray(frame_array)

        if self.transform:
            frame = self.transform(frame)
        return frame

    def __len__(self):
        return len(self.frame_items)

    def __del__(self):
        """Clean up video capture when dataset is destroyed."""
        if self.current_video_cap is not None:
            self.current_video_cap.release()

class ImageDatasetPreprocess(Dataset):
    def __init__(
        self,
        root_dir,
        image_list_file,
        rank=0,
        world_size=1,
    ):
        """
        Args:
            root_dir (str): Root directory of the dataset
            image_list_file (str): Path to text file containing image file paths relative to root_dir (one per line)
            rank (int): Current GPU rank (0-indexed)
            world_size (int): Total number of GPUs
        """
        self.root_dir = Path(root_dir)
        self.image_list_file = Path(image_list_file)
        self.rank = rank
        self.world_size = world_size
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.index_dataset()

    def index_dataset(self):
        # Read image paths from text file
        image_paths = []
        with open(self.image_list_file, 'r') as f:
            for line in f:
                relative_path = line.strip()
                if relative_path:  # Skip empty lines
                    image_path = self.root_dir / relative_path
                    if image_path.exists() and image_path.is_file():
                        image_paths.append(image_path)
                    else:
                        print(f"Warning: Image file not found: {image_path}")

        # Partition the dataset based on rank and world_size
        total_samples = len(image_paths)
        samples_per_rank = total_samples // self.world_size
        start_idx = self.rank * samples_per_rank

        if self.rank == self.world_size - 1:  # Last rank gets any remaining samples
            end_idx = total_samples
        else:
            end_idx = start_idx + samples_per_rank

        self.image_paths = image_paths[start_idx:end_idx]

        print(f"Rank {self.rank}/{self.world_size}: Processing {len(self.image_paths)} samples (indices {start_idx}:{end_idx})")

        ### for debug
        # self.image_paths = self.image_paths[:len(self.image_paths)//10]

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path)
        if self.transform:
            image = self.transform(image)
        return image

    def __len__(self):
        return len(self.image_paths)

def extract_latents_video(
        root_dir: str,
        video_list_file: str,
        output_path: str,
        index_csv: str = None,
        batch_size: int = 128,
        rank: int = 0,
        world_size: int = 1,
        lia_path: str = "checkpoints/float.pth",
        lia_version: str = "highres"
    ):
    """Wrapper function that creates TheSkinDeep dataset and calls the shared extract_latents function."""
    dataset = VideoDatasetPreprocess(root_dir, video_list_file, rank=rank, world_size=world_size, index_csv=index_csv)
    extract_latents(dataset, output_path, batch_size, rank, world_size, lia_path=lia_path, lia_version=lia_version)

def extract_latents_image(
        root_dir: str,
        image_list_file: str,
        output_path: str,
        batch_size: int = 128,
        rank: int = 0,
        world_size: int = 1,
        lia_path: str = "checkpoints/float.pth",
        lia_version: str = "highres"
    ):
    """Wrapper function that creates Image dataset and calls the shared extract_latents function."""
    dataset = ImageDatasetPreprocess(root_dir, image_list_file, rank=rank, world_size=world_size)
    extract_latents(dataset, output_path, batch_size, rank, world_size, lia_path=lia_path, lia_version=lia_version)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Extract latents from The Skin Deep dataset')
    parser.add_argument('--root_dir', type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_skin_deep",
                        help='Root directory of the dataset')
    parser.add_argument('--video_list_file', type=str, required=True,
                        help='Path to text file containing video file paths relative to root_dir (one per line)')
    parser.add_argument('--image_list_file', type=str,
                        help='Path to text file containing image file paths relative to root_dir (one per line)')
    parser.add_argument('--output_path', type=str, default="the-skin-deep_latents.pth",
                        help='Output path for latents')
    parser.add_argument('--index_csv', type=str, default=None,
                        help='Path to index CSV file')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for processing')
    parser.add_argument('--rank', type=int, default=0,
                        help='Current GPU rank (0-indexed)')
    parser.add_argument('--world_size', type=int, default=1,
                        help='Total number of GPUs')
    parser.add_argument('--lia_path', type=str, default="checkpoints/float.pth",
                        help='Path to LIA model')
    parser.add_argument('--lia_version', type=str, default="highres",
                        help='Version of LIA model')
    args = parser.parse_args()

    extract_latents_video(
        root_dir=args.root_dir,
        video_list_file=args.video_list_file,
        output_path=args.output_path,
        index_csv=args.index_csv,
        batch_size=args.batch_size,
        rank=args.rank,
        world_size=args.world_size,
        lia_path=args.lia_path,
        lia_version=args.lia_version,
    )

    # extract_latents_image(
    #     root_dir=args.root_dir,
    #     image_list_file=args.image_list_file,
    #     output_path=args.output_path,
    #     batch_size=args.batch_size,
    #     rank=args.rank,
    #     world_size=args.world_size,
    #     lia_path=args.lia_path,
    #     lia_version=args.lia_version,
    # )
