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
"""

import argparse
import yaml
from pathlib import Path
import os


def find_avatar_names(data_root: Path, dataset: str) -> list:
    """
    Find all avatar names (subdirectories) under a dataset directory.

    Args:
        data_root: Root directory containing datasets
        dataset: Dataset name (subdirectory name)

    Returns:
        List of avatar names (relative paths from dataset root)
    """
    dataset_path = data_root / dataset
    if not dataset_path.exists():
        print(f"Warning: Dataset directory {dataset_path} does not exist")
        return []

    if not dataset_path.is_dir():
        print(f"Warning: {dataset_path} is not a directory")
        return []

    avatar_names = []

    # Walk through the dataset directory to find all subdirectories
    # that contain at least one .wav, .png, or .mp4 file
    for root, dirs, files in os.walk(dataset_path):
        # Check if this directory has any relevant files
        has_wav = any(f.endswith('.wav') for f in files)
        has_png = any(f.endswith('.png') for f in files)
        has_mp4 = any(f.endswith('.mp4') for f in files)

        if has_wav or has_png or has_mp4:
            # Get relative path from dataset root
            rel_path = os.path.relpath(root, dataset_path)
            # Only add if it's not the root itself
            if rel_path != '.':
                avatar_names.append(rel_path.replace(os.sep, '/'))  # Use forward slashes

    # Remove duplicates and sort
    avatar_names = sorted(list(set(avatar_names)))
    return avatar_names


def generate_config(data_root: str, datasets: list, output_path: str, eval_root: str = None):
    """
    Generate YAML config file from directory structure.

    Args:
        data_root: Root directory containing datasets
        datasets: List of dataset names to scan
        output_path: Path to save the generated YAML file
        eval_root: Evaluation root directory (optional)
    """
    data_root_path = Path(data_root)

    if not data_root_path.exists():
        raise ValueError(f"Data root directory {data_root} does not exist")

    # Default eval_root if not provided
    if eval_root is None:
        eval_root = str(data_root_path / "incontext_eval" / "default_eval")

    config = {
        'data_root': str(data_root),
        'eval_root': eval_root,
        'avatars': []
    }

    # Process each dataset
    for dataset in datasets:
        print(f"Scanning dataset: {dataset}")
        avatar_names = find_avatar_names(data_root_path, dataset)

        if avatar_names:
            config['avatars'].append({
                'dataset': dataset,
                'name': avatar_names
            })
            print(f"  Found {len(avatar_names)} avatars")
        else:
            print(f"  No avatars found in {dataset}")

    # Write YAML file
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    print(f"\nConfig file saved to: {output_path}")
    print(f"Total datasets: {len(config['avatars'])}")
    print(f"Total avatars: {sum(len(entry['name']) for entry in config['avatars'])}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate evaluation config YAML file by scanning directory structure'
    )
    parser.add_argument(
        '--data_root',
        type=str,
        required=True,
        help='Root directory containing datasets'
    )
    parser.add_argument(
        '--datasets',
        type=str,
        nargs='+',
        required=True,
        help='List of dataset names to scan (e.g., HDTF test_assets_7 test_assets_5)'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to save the generated YAML config file'
    )
    parser.add_argument(
        '--eval_root',
        type=str,
        default="/path/to/evaluation/output",
        help='Evaluation root directory (default: data_root/incontext_eval/default_eval)'
    )

    args = parser.parse_args()

    generate_config(
        data_root=args.data_root,
        datasets=args.datasets,
        output_path=args.output,
        eval_root=args.eval_root
    )


if __name__ == "__main__":
    main()