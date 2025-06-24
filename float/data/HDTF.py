from .base import BaseDataset
from pathlib import Path
import random

class HDTFDataset(BaseDataset):
    def __init__(
        self,
        root_dir,
        window_size=60,
        transform=None,
        audio_transform=None,
        audio_sample_rate=16000,
        fps=25,
        split='train',
        train_ratio=0.9,
        random_seed=42,
        return_raw_frames=False,
    ):
        """
        Args:
            root_dir (str): Root directory of the dataset
            window_size (int): Number of frames to sample in each window
            transform (callable, optional): Optional transform to be applied on video frames
            audio_transform (callable, optional): Optional transform to be applied on audio
            audio_sample_rate (int): Sample rate for audio
            fps (int): Frames per second of the video
            split (str): 'train' or 'val' to specify which split to use
            train_ratio (float): Ratio of data to use for training (default: 0.9)
            random_seed (int): Random seed for reproducible splits (default: 42)
        """
        super().__init__(
            root_dir,
            window_size,
            transform,
            audio_transform,
            audio_sample_rate,
            fps,
            split,
            train_ratio,
            random_seed,
            return_raw_frames,
        )

    def index_dataset(self):
        """
        Index the HDTF dataset by finding all video subdirectories with sufficient frames.
        HDTF dataset structure expected:
        root_dir/
        ├── RD/
        │   ├── video1_000/
        │   │   ├── 00001.jpg
        │   │   ├── 00002.jpg
        │   │   └── ...
        │   └── video2_000/
        ├── WDA/
        └── WRA/
        """
        self.num_frames = {}
        all_subdirectories = []

        # HDTF has three subsets: RD, WDA, WRA
        subsets = ["RD", "WDA", "WRA"]
        
        for subset in subsets:
            subset_dir = self.root_dir / subset
            if not subset_dir.exists():
                continue
                
            for subdir in sorted(subset_dir.iterdir()):
                if subdir.is_dir():
                    # Count number of frame files
                    num_frame = len(list(subdir.glob('*.jpg')))
                    if num_frame < self.window_size:
                        continue
                    all_subdirectories.append(subdir)
                    self.num_frames[subdir] = num_frame

        # Create reproducible train/val split
        random.seed(self.random_seed)
        random.shuffle(all_subdirectories)

        split_idx = int(len(all_subdirectories) * self.train_ratio)
        
        if self.split == 'train':
            self.subdirectories = all_subdirectories[:split_idx]
        elif self.split == 'val':
            self.subdirectories = all_subdirectories[split_idx:]
        else:
            raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

        print(f"Created {self.split} split with {len(self.subdirectories)} samples "
              f"(total samples: {len(all_subdirectories)})")
        
    def get_metadata(self, subdir):
        metadata = {
            'source': subdir.parent.name,
        }

        return metadata