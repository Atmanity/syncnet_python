from torch.utils.data import Dataset
from pathlib import Path
import torch
import torchaudio
import random
from PIL import Image
from typing import Dict
from transformers import Wav2Vec2FeatureExtractor

class BaseDataset(Dataset):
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
        self.root_dir = Path(root_dir)
        self.window_size = window_size
        self.transform = transform
        self.audio_transform = audio_transform
        self.audio_sample_rate = audio_sample_rate
        self.fps = fps
        self.split = split
        self.train_ratio = train_ratio
        self.random_seed = random_seed
        self.wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("checkpoints/wav2vec2-base-960h/", local_files_only=True)

        self.index_dataset()

    def __len__(self):
        return len(self.subdirectories)

    def index_dataset(self):
        pass

    def get_metadata(self, subdir):
        pass

    def __getitem__(self, idx):
        subdir = self.subdirectories[idx]
        num_frame = self.num_frames[subdir]

        # Calculate maximum frame number for the window
        max_frame_num = num_frame - self.window_size - 1

        # Randomly select start frame number
        start_frame_num = random.randint(1, max_frame_num)

        # Load frames
        frames = []
        for i in range(self.window_size):
            # Frames were extracted using ffmpeg with fps=25
            # Frame filenames are padded with zeros: %05d.jpg (e.g., 00001.jpg, 00002.jpg, etc.)
            frame_path = subdir / f"{start_frame_num + i:05d}.jpg"

            if not frame_path.exists():
                raise FileNotFoundError(f"Frame not found: {frame_path}")

            frame = Image.open(frame_path)
            if self.transform:
                frame = self.transform(frame)
            frames.append(frame)

        frames = torch.stack(frames)  # Shape: [T, C, H, W]

        # Load audio
        # Audio files are in the original Actor directory, not in the cropped directory
        audio_path = self.root_dir / subdir.parent.name / f"{subdir.name}.wav"
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        audio, sr = torchaudio.load(audio_path)

        # Normalize before extracting audio segment
        audio = self.wav2vec_preprocessor(audio, sampling_rate=self.audio_sample_rate, return_tensors='pt').input_values[0]

        # Extract audio segment corresponding to the video window
        start_sample = int(start_frame_num / self.fps * sr)
        end_sample = start_sample + int((self.window_size / self.fps) * sr)
        audio = audio[:, start_sample:end_sample].squeeze(0)
        assert audio.shape[0] == int(self.window_size / self.fps * self.audio_sample_rate), f"subdir: {subdir}, audio.shape: {audio.shape}, sr: {sr}, start_sample: {start_sample}, end_sample: {end_sample}"


        if self.audio_transform:
            audio = self.audio_transform(audio)

        # Get metadata from filename
        # Format: XX-XX-XX-XX-XX-XX-XX.mp4
        # Where: modality-vocal_channel-emotion-intensity-statement-repetition-actor
        # modality: 1=audio-video, 2=video-only, 3=audio-only
        # vocal_channel: 1=speech, 2=song
        # emotion: 1=neutral, 2=calm, 3=happy, 4=sad, 5=angry, 6=fearful, 7=disgust, 8=surprised
        # intensity: 1=normal, 2=strong
        # statement: 1="Kids are talking by the door", 2="Dogs are sitting by the door"
        # repetition: 1=first repetition, 2=second repetition
        # actor: 1-24, representing different actors

        item = {
            'frames': frames,  # [T, C, H, W]
            'audio': audio,    # [T*sr/25]
            'metadata': {
                'start_frame_num': start_frame_num,
                'num_frame': num_frame,
            }
        }

        metadata = self.get_metadata(subdir)
        item['metadata'].update(metadata)

        return item
