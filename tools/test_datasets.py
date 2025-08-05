#!/usr/bin/env python3

"""
Test script for RAVDESS and HDTF datasets.
This script can be run directly without relative import issues.
"""

import sys
from pathlib import Path
from torch.utils.data import DataLoader

# Add the float package to the Python path
sys.path.insert(0, str(Path(__file__).parent))

from float.data.dataset import build_dataset
from torchvision import transforms
import torch
from tqdm import tqdm
import h5py

def test_dataset(dataset_name):
    """Test HDTF dataset initialization"""
    print(f"Testing {dataset_name} Dataset...")

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Create datasets with dummy path for testing initialization
    train_dataset = build_dataset(
        root_dir="./data/",
        dataset_names=[dataset_name],
        window_size=60,
        transform=transform,
        audio_transform=None,
        audio_sample_rate=16000,
        fps=25,
        split='train',
        use_speaking_scores=True,
    )
    idx = -1
    print(f"✓ {dataset_name} dataset initialization successful")
    print(f"train_dataset length: {len(train_dataset)}")
    print(f"train_dataset[{idx}]: {train_dataset[idx]}")
    print(f"r_s_shape: {train_dataset[idx]['r_s'].shape}")
    print(f"audio_max: {train_dataset[idx]['audio'].max()}")
    print(f"audio_min: {train_dataset[idx]['audio'].min()}")
    print(f"audio_mean: {train_dataset[idx]['audio'].mean()}")
    print(f"audio_std: {train_dataset[idx]['audio'].std()}")

if __name__ == "__main__":
    print("Testing dataset implementations...")
    print("=" * 50)

    for dataset_name in [
        "RAVDESS",
        "HDTF",
        "Hallo3",
        "TFHP",
        "TheSkinDeepListening",
        "TheSkinDeepTalking",
        "PsychologyIsListening",
        "PsychologyIsTalking",
        "AmplifyMeHubListening",
        "AmplifyMeHubTalking",
        "TheWellnessTheoryListening",
        "TheWellnessTheoryTalking",
        "RealTalkListening",
    ]:
        test_dataset(dataset_name)
        print()
    
    print()
    print("All tests completed!")
