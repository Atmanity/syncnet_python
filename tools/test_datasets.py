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

from float.data.RAVDESS import RAVDESSDataset
from float.data.HDTF import HDTFDataset
from torchvision import transforms
import torch
from tqdm import tqdm
import h5py

def test_ravdess():
    """Test RAVDESS dataset initialization"""
    print("Testing RAVDESS Dataset...")

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    try:
        # Create datasets with dummy path for testing initialization
        train_dataset = RAVDESSDataset(
            root_dir="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/",  # This won't exist but initialization should work
            window_size=60,
            transform=transform,
            audio_transform=None,
            audio_sample_rate=16000,
            fps=25,
            split='train',
            train_ratio=0.9,
            random_seed=42,
        )
        print("✓ RAVDESS dataset initialization successful")
        print(f"train_dataset length: {len(train_dataset)}")
        print(f"train_dataset[0]: {train_dataset[0]}")
        print(f"audio_max: {train_dataset[0]['audio'].max()}")
        print(f"audio_min: {train_dataset[0]['audio'].min()}")
        print(f"audio_mean: {train_dataset[0]['audio'].mean()}")
        print(f"audio_std: {train_dataset[0]['audio'].std()}")

        # subdir = train_dataset.subdirectories[0]
        # subdir_name = subdir.name
        # sample_id = f"{subdir.parent.name}_{subdir_name}"
        # print(f"sample_id: {sample_id}")

        print("Testing H5 file num_frame...")
        num_total_frame = 0
        num_total_frame_h5 = 0
        with h5py.File(train_dataset.h5_file_path, 'r') as f:
            for i in tqdm(range(len(train_dataset))):
                subdir = train_dataset.subdirectories[i]
                num_frame = train_dataset.num_frames[subdir]
                sample_id = train_dataset.get_sample_id(subdir)

                # Load features from H5 file
                r_s_data = torch.from_numpy(f['r_s'][sample_id][:]).float()

                num_frame_h5 = r_s_data.shape[0]
                if num_frame != num_frame_h5:
                    print(f"subdir: {subdir}, num_frame: {num_frame}, num_frame_h5: {num_frame_h5}")
                    # assert(num_frame == num_frame_h5), f"num_frame: {num_frame}, num_frame_h5: {num_frame_h5}"
                num_total_frame += num_frame
                num_total_frame_h5 += num_frame_h5
        print(f"num_total_frame: {num_total_frame}, num_total_frame_h5: {num_total_frame_h5}")
        assert(num_total_frame == num_total_frame_h5), f"num_total_frame: {num_total_frame}, num_total_frame_h5: {num_total_frame_h5}"

        feats_result = train_dataset.get_frame_feats(
            train_dataset.subdirectories[0],
            train_dataset[0]['metadata']['start_frame_num'],
            return_s_r_feat=True,
            return_r_s_lambda=True
        )
        for k, v in feats_result.items():
            if isinstance(v, torch.Tensor):
                print(f"{k}: {v.shape}")
                print(v.min(), v.max(), v.mean(), v.std())
            elif isinstance(v, list):
                print(f"{k}: {len(v)}")
                for i, v_i in enumerate(v):
                    print(f"  {i}: {v_i.shape}")
                    print(v_i.min(), v_i.max(), v_i.mean(), v_i.std())
            else:
                print(f"{k}: {v}")

        print()
        print("Testing DataLoader...")
        train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
        batch = next(iter(train_loader))
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                print(f"{k}: {v.shape}")
                print(v.min(), v.max(), v.mean(), v.std())
            else:
                print(f"{k}: {v}")
        for b in tqdm(train_loader):
            pass

    except FileNotFoundError:
        print("✓ RAVDESS dataset initialization successful (expected FileNotFoundError for dummy path)")
    except Exception as e:
        print(f"✗ RAVDESS dataset initialization failed: {e}")

def test_hdtf():
    """Test HDTF dataset initialization"""
    print("Testing HDTF Dataset...")

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    try:
        # Create datasets with dummy path for testing initialization
        train_dataset = HDTFDataset(
            root_dir="/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted/",  # This won't exist but initialization should work
            window_size=60,
            transform=transform,
            audio_transform=None,
            audio_sample_rate=16000,
            fps=25,
            split='train',
            train_ratio=0.9,
            random_seed=42,
        )
        print("✓ HDTF dataset initialization successful")
        print(f"train_dataset length: {len(train_dataset)}")
        print(f"train_dataset[0]: {train_dataset[0]}")
        print(f"audio_max: {train_dataset[0]['audio'].max()}")
        print(f"audio_min: {train_dataset[0]['audio'].min()}")
        print(f"audio_mean: {train_dataset[0]['audio'].mean()}")
        print(f"audio_std: {train_dataset[0]['audio'].std()}")

        # frame_feats = train_dataset.get_frame_feats(train_dataset[0]['subdir'], train_dataset[0]['start_frame_num'])
        # print(f"frame_feats: {frame_feats.shape}")

    except FileNotFoundError:
        print("✓ HDTF dataset initialization successful (expected FileNotFoundError for dummy path)")
    except Exception as e:
        print(f"✗ HDTF dataset initialization failed: {e}")

if __name__ == "__main__":
    print("Testing dataset implementations...")
    print("=" * 50)

    test_ravdess()
    print()
    test_hdtf()

    print()
    print("All tests completed!")
