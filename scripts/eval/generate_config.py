#!/usr/bin/env python3
"""
Generate evaluation config YAML file by scanning directory structure.

Usage:
    python generate_config.py \
        --data_root /path/to/data/output_root \
        --datasets HDTF test_assets_5 test_assets_7  \
        --output /path/to/output/config.yaml \
Arguments:
    --data_root: Root directory containing datasets
    --datasets: List of dataset names to scan (e.g., HDTF test_assets_7 test_assets_5)
    --output: Path to save the generated YAML config file
    --include_all_cases: Include all cases from the dataset

Special handling:
- InterviewV3 and Seamless: multiple subfolders may belong to the same identity.
  We randomly select ONE subfolder per identity.
"""

import argparse
import yaml
from pathlib import Path
import os
import random
import re

random.seed(42)

TIMESTAMP_ID_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")


def extract_interviewv3_identity(folder_name: str) -> str:
    """
    Extract identity key for InterviewV3.

    Rules:
    1. If folder starts with YYYY-MM-DD_HH-MM-SS → identity = that timestamp
    2. Otherwise extract the name block between early tokens and the next date
    """

    # Case 1: timestamp-based identity
    m = TIMESTAMP_ID_PATTERN.match(folder_name)
    if m:
        return m.group(0)

    # Case 2: named identity
    parts = folder_name.split('_')

    # Look for a YYYY-MM-DD token indicating start of recording timestamp
    for i, p in enumerate(parts):
        if p.startswith("202") and p.count("-") == 2:
            # Identity is between the initial date/time tokens and this date
            return "_".join(parts[2:i])

    # Fallback: whole folder name
    return folder_name


def extract_seamless_identity(folder_or_file_name: str) -> str:
    """
    Extract identity for Seamless dataset.

    Example:
    V00_S0039_I00000313_P0061_97.975_119.182.mp4
    -> V00_S0039
    """
    name = Path(folder_or_file_name).stem  # remove .mp4 if present
    parts = name.split('_')
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return name


def find_avatar_names(data_root: Path, dataset: str, include_all_cases: bool = False) -> list:
    dataset_path = data_root / dataset
    if not dataset_path.exists():
        print(f"Warning: Dataset directory {dataset_path} does not exist")
        return []

    if not dataset_path.is_dir():
        print(f"Warning: {dataset_path} is not a directory")
        return []

    # ---------------- InterviewV3 special handling ----------------
    if dataset.lower() == "interviewv3":
        identity_to_folders = {}

        for root, dirs, files in os.walk(dataset_path):
            has_data = any(f.endswith(('.wav', '.png', '.mp4')) for f in files)
            if not has_data:
                continue

            rel_path = os.path.relpath(root, dataset_path)
            if rel_path == '.':
                continue

            folder_name = Path(rel_path).name
            identity = extract_interviewv3_identity(folder_name)

            identity_to_folders.setdefault(identity, []).append(
                rel_path.replace(os.sep, '/')
            )

        # Randomly select ONE folder per identity
        selected = []
        for identity, folders in identity_to_folders.items():
            chosen = random.choice(folders)
            selected.append(chosen)

        selected.sort()

        if not include_all_cases:
            selected = selected[::2]

        return selected

    # ---------------- Seamless special handling ----------------
    if dataset.lower() == "seamless":
        identity_to_folders = {}

        for root, dirs, files in os.walk(dataset_path):
            has_data = any(f.endswith(('.wav', '.png', '.mp4')) for f in files)
            if not has_data:
                continue

            rel_path = os.path.relpath(root, dataset_path)
            if rel_path == '.':
                continue

            name = Path(rel_path).name
            identity = extract_seamless_identity(name)

            identity_to_folders.setdefault(identity, []).append(
                rel_path.replace(os.sep, '/')
            )

        # Randomly select ONE subfolder per identity
        selected = []
        for identity, folders in identity_to_folders.items():
            chosen = random.choice(folders)
            selected.append(chosen)

        selected.sort()

        if not include_all_cases:
            selected = selected[::3]

        return selected

    # ---------------- Default behavior ----------------
    avatar_names = []

    for root, dirs, files in os.walk(dataset_path):
        has_wav = any(f.endswith('.wav') for f in files)
        has_png = any(f.endswith('.png') for f in files)
        has_mp4 = any(f.endswith('.mp4') for f in files)

        if has_wav or has_png or has_mp4:
            rel_path = os.path.relpath(root, dataset_path)
            if rel_path != '.':
                avatar_names.append(rel_path.replace(os.sep, '/'))

    if not include_all_cases:
        if dataset.lower() == "hallo3":
            avatar_names = avatar_names[::5]

    return sorted(list(set(avatar_names)))


def generate_config(data_root: str, datasets: list, output_path: str, eval_root: str = None, include_all_cases: bool = False):
    data_root_path = Path(data_root)

    if not data_root_path.exists():
        raise ValueError(f"Data root directory {data_root} does not exist")

    if eval_root is None:
        eval_root = str(data_root_path / "incontext_eval" / "default_eval")

    config = {
        'data_root': str(data_root),
        'eval_root': eval_root,
        'avatars': []
    }

    for dataset in datasets:
        print(f"Scanning dataset: {dataset}")
        avatar_names = find_avatar_names(data_root_path, dataset, include_all_cases)

        if avatar_names:
            config['avatars'].append({
                'dataset': dataset,
                'name': avatar_names
            })
            print(f"  Selected {len(avatar_names)} avatars")
        else:
            print(f"  No avatars found in {dataset}")

    with open(output_path, 'w') as f:
        yaml.dump(
            config,
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True
        )

    print(f"\nConfig file saved to: {output_path}")
    print(f"Total datasets: {len(config['avatars'])}")
    print(f"Total avatars: {sum(len(entry['name']) for entry in config['avatars'])}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate evaluation config YAML file by scanning directory structure'
    )
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--datasets', type=str, nargs='+', required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--eval_root', type=str, default="/path/to/evaluation/output")
    parser.add_argument('--include_all_cases', action='store_true', help='Include all cases from the dataset')

    args = parser.parse_args()

    generate_config(
        data_root=args.data_root,
        datasets=args.datasets,
        output_path=args.output,
        eval_root=args.eval_root,
        include_all_cases=args.include_all_cases
    )


if __name__ == "__main__":
    main()