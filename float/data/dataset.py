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

class CombinedDataset(BaseDataset):
    def __init__(self, datasets, weights):
        self.datasets = datasets
        self.weights = weights

    def __len__(self):
        return sum(len(dataset) for dataset in self.datasets)
    
    def __getitem__(self, idx):
        # Use weighted sampling to select which dataset to sample from
        dataset_idx = random.choices(range(len(self.datasets)), weights=self.weights)[0]
        
        # Randomly select an item from the chosen dataset
        idx_in_dataset = random.randint(0, len(self.datasets[dataset_idx]) - 1)
        
        return self.datasets[dataset_idx][idx_in_dataset]

def build_dataset(
    dataset_weights: Dict[str, float],
    transform,
    window_size=50,
    split='train',
    audio_transform=None,
    audio_sample_rate=16000,
    fps=25,
):
    """
    Build a combined dataset from multiple datasets with weighted sampling.

    Args:
        dataset_weights (Dict[str, float]): Dictionary mapping dataset names to their weights
        transform (callable): Transform to apply to video frames
        window_size (int): Number of frames to sample in each window
        split (str): 'train' or 'val' to specify which split to use
        audio_transform (callable): Transform to apply to audio
        audio_sample_rate (int): Sample rate for audio
        fps (int): Frames per second of the video
    """
    # Normalize weights
    total_weight = sum(dataset_weights.values())
    assert total_weight > 0, "Total weight must be greater than 0"
    dataset_weights = {k: v / total_weight for k, v in dataset_weights.items()}

    datasets = []
    weights = []
    for dataset_name, weight in dataset_weights.items():
        if dataset_name == "RAVDESS":
            datasets.append(RAVDESSDataset(root_dir="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS", transform=transform, window_size=window_size, split=split))
        elif dataset_name == "HDTF":
            datasets.append(HDTFDataset(root_dir="/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted/", transform=transform, window_size=window_size, split=split))
        else:
            raise ValueError(f"Invalid dataset: {dataset_name}")
        weights.append(weight)
    return CombinedDataset(datasets, weights)