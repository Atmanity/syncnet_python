from torch.utils.data import Dataset
from pathlib import Path
from .base import BaseDataset
from .RAVDESS import RAVDESSDataset
from .HDTF import HDTFDataset
from .TFHP import TFHPDataset
from .Hallo3 import Hallo3Dataset
from .VideoDataset import (TheSkinDeepListeningDataset, TheSkinDeepTalkingDataset,
                            PsychologyIsListeningDataset, PsychologyIsTalkingDataset, 
                            AmplifyMeHubListeningDataset, AmplifyMeHubTalkingDataset,
                            TheWellnessTheoryListeningDataset, TheWellnessTheoryTalkingDataset)

class CombinedDataset(BaseDataset):
    def __init__(self, datasets):
        self.datasets = datasets

    def __len__(self):
        return sum(len(dataset) for dataset in self.datasets)

    def __getitem__(self, idx):
        idx_dataset = 0
        for dataset in self.datasets:
            if idx < len(dataset):
                return dataset[idx]
            idx -= len(dataset)
        raise ValueError(f"Index out of range: {idx}")

def build_dataset(
    root_dir,
    dataset_names,
    transform,
    window_size=60,
    split='train',
    audio_transform=None,
    audio_sample_rate=16000,
    fps=25,
    wav2vec_model_path='./checkpoints/wav2vec2-base-960h',
):
    """
    Build a combined dataset from multiple datasets with weighted sampling.

    Args:
        root_dir (str): Root directory of the dataset
        dataset_names (str or list): Dataset name(s) to use
        transform (callable): Transform to apply to video frames
        window_size (int): Number of frames to sample in each window
        split (str): 'train' or 'val' to specify which split to use
        audio_transform (callable): Transform to apply to audio
        audio_sample_rate (int): Sample rate for audio
        fps (int): Frames per second of the video
        wav2vec_model_path (str): Path to wav2vec2 model checkpoints
    """

    if isinstance(dataset_names, str):
        dataset_names = [dataset_names]

    datasets = []
    for dataset_name in dataset_names:
        if dataset_name == "RAVDESS":
            datasets.append(
                RAVDESSDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "HDTF":
            datasets.append(
                HDTFDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "TFHP":
            datasets.append(
                TFHPDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "Hallo3":
            datasets.append(
                Hallo3Dataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "TheSkinDeepListening":
            datasets.append(
                TheSkinDeepListeningDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "TheSkinDeepTalking":
            datasets.append(
                TheSkinDeepTalkingDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "PsychologyIsListening":
            datasets.append(
                PsychologyIsListeningDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "PsychologyIsTalking":
            datasets.append(
                PsychologyIsTalkingDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "AmplifyMeHubListening":
            datasets.append(
                AmplifyMeHubListeningDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "AmplifyMeHubTalking":
            datasets.append(
                AmplifyMeHubTalkingDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "TheWellnessTheoryListening":
            datasets.append(
                TheWellnessTheoryListeningDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        elif dataset_name == "TheWellnessTheoryTalking":
            datasets.append(
                TheWellnessTheoryTalkingDataset(
                    root_dir=root_dir,
                    transform=transform,
                    window_size=window_size,
                    split=split,
                    audio_transform=audio_transform,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    wav2vec_model_path=wav2vec_model_path,
                )
            )
        else:
            raise ValueError(f"Invalid dataset: {dataset_name}")
    
    return CombinedDataset(datasets)
