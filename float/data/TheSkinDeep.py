import torch
from .base import BaseDataset
import random
from pathlib import Path
from loguru import logger
import h5py

class TheSkinDeepDataset(BaseDataset):
    def __init__(
        self,
        root_dir,
        window_size=60,
        transform=None,
        audio_transform=None,
        audio_sample_rate=16000,
        fps=25,
        split='train',  # 'train' or 'val'
        train_ratio=0.9,  # Ratio for train split
        random_seed=42,  # For reproducible splits
        wav2vec_model_path='./checkpoints/wav2vec2-base-960h',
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
            wav2vec_model_path (str): Path to the wav2vec model
        """
        self.hdf5_path = Path(root_dir) / 'the-skin-deep_preprocessed.h5'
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
            wav2vec_model_path,
        )        
        self.set_audio_length = self.window_size * self.audio_sample_rate // self.fps  # 38400


    def index_dataset(self):
        """
        Index The Skin Deep dataset by finding all video-listener chunks with sufficient frames.
        The Skin Deep dataset structure expected:
        ├── The Skin Deep (nested by video):
        │   ├── video_000/
        │   │   ├── listener_8     # Motion latents (shape: [num_frames, motion_dim])
        │   │   │   ├── chunk_000  # Motion latents (shape: [60, motion_dim])
        │   │   │   ├── chunk_001
        │   │   │   └── ...
        │   │   ├── listener_9
        │   │   └── ...
        │   └── video_001/
        │       ├── listener_1
        │       └── ...
        """
        all_subdirs = []
        all_videos = []
        video_chunk_num = {}
        with h5py.File(self.hdf5_path, 'r') as f:
            for video_id in f['r_s'].keys():
                for listener_id in f['r_s'][video_id].keys():
                    for chunk_id in f['r_s'][video_id][listener_id].keys():
                        sample_id = f"{video_id}/{listener_id}/{chunk_id}"
                        all_videos.append(video_id)
                        all_subdirs.append(sample_id)
                    if video_id not in video_chunk_num:
                        video_chunk_num[f"{video_id}/{listener_id}"] = 0
                    video_chunk_num[f"{video_id}/{listener_id}"] += 1
        all_videos = sorted(list(set(all_videos)))
        self.video_chunk_num = video_chunk_num
        print(all_subdirs[:10])

        # Create reproducible train/val split
        random.seed(self.random_seed)
        random.shuffle(all_videos)
        random.shuffle(all_subdirs)

        split_idx = int(len(all_videos) * self.train_ratio)

        if self.split == 'train':
            selected_videos = all_videos[:split_idx]
            self.subdirs = [x for x in all_subdirs if x.split('/')[0] in selected_videos]
        elif self.split == 'val':
            selected_videos = all_videos[split_idx:]
            self.subdirs = [x for x in all_subdirs if x.split('/')[0] in selected_videos]
        else:
            raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

        logger.info(f"Created {self.split} split with {len(selected_videos)} videos "
              f"(total videos: {len(all_videos)}, total chunks: {len(all_subdirs)})")
        logger.info(f"split: {self.split}, selected_videos: {selected_videos}")

    def __len__(self):
        return len(self.subdirs)

    def __getitem__(self, index):
        chunk_path = self.subdirs[index]
        video_id = chunk_path.split('/')[0]
        listener_id = chunk_path.split('/')[1]
        chunk_id = int(chunk_path.split('/')[2].split('_')[1])

        if chunk_id + 1 >= self.video_chunk_num[f"{video_id}/{listener_id}"] - 1:
            # chunk_id = 0
            with h5py.File(self.hdf5_path, 'r') as f:
                audio = f[f'audio/{chunk_path}'][:]
                audio = torch.from_numpy(audio).float().squeeze(0)
                r_s = f[f'r_s/{chunk_path}'][:]
                r_s = torch.from_numpy(r_s).float()
        else:
            next_chunk_path = f"{video_id}/{listener_id}/chunk_{chunk_id + 1:03d}"
            with h5py.File(self.hdf5_path, 'r') as f:
                # 1st chunk
                audio1 = f[f'audio/{chunk_path}'][:]
                audio1 = torch.from_numpy(audio1).float().squeeze(0)
                r_s1 = f[f'r_s/{chunk_path}'][:]
                r_s1 = torch.from_numpy(r_s1).float()

                # 2nd chunk
                audio2 = f[f'audio/{next_chunk_path}'][:]
                audio2 = torch.from_numpy(audio2).float().squeeze(0)
                r_s2 = f[f'r_s/{next_chunk_path}'][:]
                r_s2 = torch.from_numpy(r_s2).float()

                audio = torch.cat([audio1, audio2], dim=0)
                r_s = torch.cat([r_s1, r_s2], dim=0)

                start_frame = random.randint(0, r_s.shape[0] - self.window_size)
                end_frame = start_frame + self.window_size
                r_s = r_s[start_frame:end_frame, :]

                audio_start = start_frame * self.audio_sample_rate // self.fps
                audio_end = audio_start + self.window_size * self.audio_sample_rate // self.fps
                audio = audio[audio_start:audio_end]

        if self.audio_transform:
            audio = self.audio_transform(audio)

        assert audio.shape[0] == int(self.set_audio_length), f"video_id: {video_id}, listener_id: {listener_id}, chunk_name: {chunk_path}, audio.shape: {audio.shape}, sr: {self.audio_sample_rate}, window_size: {self.window_size}, fps: {self.fps}"

        item = {
            'r_s': r_s, # [T, 512]
            'audio': audio, # [T*sr/25]
            'metadata': {
                'num_frame': r_s.shape[0],
            }
        }
        return item

    def get_metadata(self, subdir):
        return {}
