#!/usr/bin/env python3
"""
Check for missing latents and SMIRK features for videos in evaluation CSV.
Extracts required videos from CSV and identifies which ones need processing.
"""

import csv
import argparse
import os
from pathlib import Path


def extract_required_videos(csv_path: str):
    """Extract unique reference videos from CSV. Returns absolute paths."""
    required_videos = set()

    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if len(row) >= 5:
                ref_video_path = row[4].strip()  # RefVideoPath column (index 3)
                if ref_video_path and ref_video_path != "null":
                    # Convert to absolute path if relative
                    if not os.path.isabs(ref_video_path):
                        # If relative, we'll need data_root to resolve it
                        # For now, keep as-is and let caller handle it
                        pass
                    required_videos.add(ref_video_path)

    return sorted(list(required_videos))


def find_common_root(video_paths: list):
    """Find the common root directory for a list of video paths."""
    if not video_paths:
        return None

    # Convert all paths to absolute Path objects
    abs_paths = []
    for vp in video_paths:
        if os.path.isabs(vp):
            abs_paths.append(Path(vp))
        else:
            # If relative, we can't determine common root without data_root
            return None

    if not abs_paths:
        return None

    # Find common prefix
    common = Path(os.path.commonpath([str(p.parent) for p in abs_paths]))
    return str(common)


def convert_to_relative_paths(video_paths: list, root_dir: str):
    """Convert absolute video paths to relative paths from root_dir."""
    root_path = Path(root_dir).resolve()
    relative_paths = []

    for vp in video_paths:
        if os.path.isabs(vp):
            video_path = Path(vp).resolve()
            try:
                rel_path = video_path.relative_to(root_path)
                relative_paths.append(str(rel_path))
            except ValueError:
                # Path is not under root_dir, use full path
                relative_paths.append(vp)
        else:
            # Already relative, use as-is
            relative_paths.append(vp)

    return relative_paths


def check_missing_latents(required_videos: list, latent_index_csv: str):
    """Find videos that are missing from the latent index."""
    existing_videos = set()

    # Read existing latents
    if os.path.exists(latent_index_csv) and os.path.getsize(latent_index_csv) > 0:
        with open(latent_index_csv, 'r') as f:
            reader = csv.reader(f)
            # Try to detect header
            first_row = next(reader, None)
            if first_row:
                # Check if first row is header (contains 'video' or 'path')
                if not any(keyword in first_row[0].lower() for keyword in ['video', 'path']):
                    # First row is data, not header
                    if len(first_row) >= 1:
                        existing_videos.add(first_row[0].strip())

                # Read remaining rows
                for row in reader:
                    if len(row) >= 1:
                        existing_videos.add(row[0].strip())

    # Find missing videos (normalize paths for comparison)
    missing_videos = []
    for v in required_videos:
        # Normalize path for comparison
        normalized = os.path.normpath(v)

        if normalized not in existing_videos:
            # Also check with different path formats
            found = False
            for existing in existing_videos:
                if os.path.normpath(existing) == normalized:
                    found = True
                    break
            if not found:
                missing_videos.append(v)

    return missing_videos, len(existing_videos)


def check_missing_features(required_videos: list, smirk_feats_root: str):
    """Find videos that are missing SMIRK features."""
    existing_features = set()

    # Scan for existing feature files
    if os.path.exists(smirk_feats_root):
        for feat_file in Path(smirk_feats_root).rglob("*_smirk_feats.pth"):
            # Extract video name from feature file
            video_stem = feat_file.stem.replace("_smirk_feats", "")
            existing_features.add(video_stem)

    # Find missing videos (compare by stem name)
    missing_videos = []
    for video_path in required_videos:
        video_stem = Path(video_path).stem
        if video_stem not in existing_features:
            missing_videos.append(video_path)

    return missing_videos, len(existing_features)


def write_video_list(videos: list, output_path: str):
    """Write list of videos to file."""
    with open(output_path, 'w') as f:
        for video in videos:
            f.write(f"{video}\n")


def main():
    parser = argparse.ArgumentParser(description='Check for missing latents and SMIRK features')
    parser.add_argument('--csv', type=str, required=True, help='Path to test_combinations.csv')
    parser.add_argument('--data_root', type=str, help='Data root directory (for resolving relative paths)')
    parser.add_argument('--latent_index', type=str, help='Path to latent_index.csv')
    parser.add_argument('--smirk_feats_root', type=str, help='Root directory for SMIRK features')
    parser.add_argument('--output_required', type=str, help='Output file for all required videos (absolute paths)')
    parser.add_argument('--output_required_rel', type=str, help='Output file for required videos (relative paths)')
    parser.add_argument('--output_root_dir', type=str, help='Output file for the common root directory')
    parser.add_argument('--output_missing_latents', type=str, help='Output file for videos missing latents')
    parser.add_argument('--output_missing_features', type=str, help='Output file for videos missing features')
    args = parser.parse_args()

    # Extract required videos from CSV
    print("Extracting required videos from CSV...")
    required_videos = extract_required_videos(args.csv)

    # Resolve relative paths if data_root is provided
    if args.data_root:
        resolved_videos = []
        for vp in required_videos:
            if os.path.isabs(vp):
                resolved_videos.append(vp)
            else:
                resolved_videos.append(os.path.join(args.data_root, vp))
        required_videos = resolved_videos

    print(f"Found {len(required_videos)} unique reference videos")

    # Find common root directory
    root_dir = find_common_root(required_videos)
    if root_dir:
        print(f"Common root directory: {root_dir}")
        if args.output_root_dir:
            with open(args.output_root_dir, 'w') as f:
                f.write(f"{root_dir}\n")

        # Convert to relative paths
        relative_videos = convert_to_relative_paths(required_videos, root_dir)
    else:
        print("Warning: Could not determine common root directory (paths may be relative)")
        root_dir = args.data_root or "."
        relative_videos = required_videos

    # Write required videos (absolute paths)
    if args.output_required:
        write_video_list(required_videos, args.output_required)

    # Write required videos (relative paths)
    if args.output_required_rel:
        write_video_list(relative_videos, args.output_required_rel)

    # Check for missing latents
    if args.latent_index and args.output_missing_latents:
        print(f"\nChecking for missing latents in {args.latent_index}...")
        missing_latents, existing_count = check_missing_latents(required_videos, args.latent_index)
        print(f"Found {len(missing_latents)} videos missing latents (out of {existing_count + len(missing_latents)} total)")
        # Write relative paths for missing latents
        missing_latents_rel = convert_to_relative_paths(missing_latents, root_dir) if root_dir else missing_latents
        write_video_list(missing_latents_rel, args.output_missing_latents)

    # Check for missing features
    if args.smirk_feats_root and args.output_missing_features:
        print(f"\nChecking for missing SMIRK features in {args.smirk_feats_root}...")
        missing_features, existing_count = check_missing_features(required_videos, args.smirk_feats_root)
        print(f"Found {len(missing_features)} videos missing SMIRK features (out of {existing_count + len(missing_features)} total)")
        # Write relative paths for missing features
        missing_features_rel = convert_to_relative_paths(missing_features, root_dir) if root_dir else missing_features
        write_video_list(missing_features_rel, args.output_missing_features)


if __name__ == '__main__':
    main()