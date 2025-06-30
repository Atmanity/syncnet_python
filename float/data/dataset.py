from torch.utils.data import Dataset
from pathlib import Path
import torch
import torchaudio
import random
from PIL import Image
from typing import Dict
from .base import BaseDataset
from .RAVDESS import RAVDESSDataset
from .HDTF import HDTFDataset
from .TFHP import TFHPDataset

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
):
    """
    Build a combined dataset from multiple datasets with weighted sampling.

    Args:
        transform (callable): Transform to apply to video frames
        window_size (int): Number of frames to sample in each window
        split (str): 'train' or 'val' to specify which split to use
        audio_transform (callable): Transform to apply to audio
        audio_sample_rate (int): Sample rate for audio
        fps (int): Frames per second of the video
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
                )
            )
        else:
            raise ValueError(f"Invalid dataset: {dataset_name}")
    return CombinedDataset(datasets)
