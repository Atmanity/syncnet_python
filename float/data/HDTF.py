import torch
from .base import BaseDataset
from pathlib import Path
import random
import h5py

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
        self.hdf5_path = Path(root_dir) / 'hdtf_preprocessed.h5'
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
        self.index_dataset()
        self.set_audio_length = self.window_size * self.audio_sample_rate // self.fps  # 38400

    def __len__(self):
        return len(self.subdirs)

    def index_dataset(self):
        """
        Index the HDTF dataset by finding all video subdirectories with sufficient frames.
        HDTF dataset structure expected:
        root_dir/
        │   ├── video1/
        │   │   ├── chunk_001
        │   │   │   ├── audio.wav
        │   │   │   ├── 01.jpg
        │   │   │   ├── 02.jpg
        │   │   │   ├── 03.jpg
        │   │   │   ├── 04.jpg
        │   │   │   ├── 05.jpg
        │   │   │   ├── 06.jpg
        │   │   │   ├── 07.jpg
        │   │   │   ├── 08.jpg
        │   │   │   ├── ...
        │   │   ├── chunk_002
        │   │   ├── chunk_003
        │   │   ├── chunk_004
        │   │   ├── chunk_005
        │   │   ├── chunk_006
        │   │   ├── chunk_007
        │   │   ├── chunk_008
        │   │   └── ...
        │   └── video2/
        │       ├── chunk_001
        │       │   ├── audio.wav
        │       │   ├── 01.jpg
        │       │   ├── 02.jpg
        │       │   ├── 03.jpg
        │       │   ├── 04.jpg
        │       │   ├── 05.jpg
        │       │   ├── 06.jpg
        │       │   ├── 07.jpg
        │       │   ├── 08.jpg
        │       │   ├── ...
        │       ├── chunk_002
        ...
        │       └── ...
        └── ...
        """
        all_subdirs = []
        all_identities = []
        identities_chunk_num = {}
        with h5py.File(self.hdf5_path, 'r') as f:
            for actor_id in f['r_s'].keys():
                all_identities.append(actor_id)
                chunks = f[f'r_s/{actor_id}'].keys()
                identities_chunk_num[actor_id] = len(chunks)
                for i, chunk in enumerate(chunks):
                    if f[f'r_s/{actor_id}/{chunk}'][()].shape[0] != 60:
                        continue
                    all_subdirs.append(f"{actor_id}/{chunk}")
        self.identities_chunk_num = identities_chunk_num

        # Create reproducible train/val split
        random.seed(self.random_seed)
        random.shuffle(all_identities)
        random.shuffle(all_subdirs)

        split_idx = int(len(all_identities) * self.train_ratio)

        if self.split == 'train':
            selected_identities = all_identities[:split_idx]
            self.subdirs = [x for x in all_subdirs if x.split('/')[0] in selected_identities]
        elif self.split == 'val':
            selected_identities = all_identities[split_idx:]
            self.subdirs = [x for x in all_subdirs if x.split('/')[0] in selected_identities]
        else:
            raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

        print(f"Created {self.split} split with {len(selected_identities)} videos "
              f"(total videos: {len(all_identities)}, total chunks: {len(all_subdirs)})")

    def __getitem__(self, index):
        chunk_path = self.subdirs[index]
        actor_id = chunk_path.split('/')[0]
        chunk_name = chunk_path.split('/')[1]
        chunk_id = int(chunk_name.split('_')[1])

        if chunk_id + 1 >= self.identities_chunk_num[actor_id] - 1:
            # chunk_id = 0
            with h5py.File(self.hdf5_path, 'r') as f:
                audio = f[f'audio/{chunk_path}'][:]
                audio = torch.from_numpy(audio).float().squeeze(0)
                r_s = f[f'r_s/{chunk_path}'][:]
                r_s = torch.from_numpy(r_s).float()
        else:
            next_chunk_path = f"{actor_id}/chunk_{chunk_id + 1:03d}"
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

        # if audio.shape[0] != self.set_audio_length:
        #     print("Chunk path: ", chunk_path)
        #     print("Chunk num: ", self.identities_chunk_num[sample_id])
        #     print("Audio shape: ", audio.shape[0])
        #     print("s_r shape: ", r_s.shape[0])
        #     print("Hey!")

        assert audio.shape[0] == int(self.set_audio_length), f"actor_id: {actor_id}, chunk_name: {chunk_name}, audio.shape: {audio.shape}, sr: {self.audio_sample_rate}, window_size: {self.window_size}, fps: {self.fps}"

        item = {
            'r_s': r_s, # [T, 512]
            'audio': audio, # [T*sr/25]
            'metadata': {
                'num_frame': r_s.shape[0],
            }
        }
        return item

    def get_metadata(self, subdir):
        metadata = {
            'source': subdir.parent.name,
        }

        return metadata