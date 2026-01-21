import argparse
import yaml
import pandas as pd
import os
from pathlib import Path
import sys
sys.path.append(os.getcwd())
from float.utils import get_files
from loguru import logger

def normalize_patterns(patterns, name_prefix):
    """
    Normalize file patterns by prepending name prefix if needed.
    Handles both string and list inputs.
    """
    if isinstance(patterns, str):
        patterns = [patterns]

    normalized = []
    for pattern in patterns:
        # If pattern is already a full path (starts with / or contains path separators beyond just the pattern),
        # use it as-is. Otherwise, prepend the name prefix.
        if pattern.startswith('/') or '/' in pattern and not pattern.startswith('*'):
            # Already has a path component
            normalized.append(pattern)
        else:
            # Just a pattern like "*.png", prepend name
            # Ensure name_prefix ends with / if it doesn't already
            prefix = name_prefix.rstrip('/') + '/'
            normalized.append(prefix + pattern)

    return normalized

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to evaluation YAML config')
    parser.add_argument('--output_csv', type=str, default='test_combinations.csv', help='Output CSV file path')
    parser.add_argument('--eval_root', type=str, required=True, help='Path to evaluation root directory')
    parser.add_argument('--baseline', action='store_true', help='Generate baseline combination CSV')
    parser.add_argument('--output_video_list', type=str, default=None, help='Optional: Output text file with list of unique reference videos')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # get data_root and eval_root
    data_root_str = str(config.get('data_root', ''))
    if not data_root_str:
        raise ValueError("'data_root' field is missing or empty in config file")
    data_root = Path(data_root_str)

    eval_root_str = str(args.eval_root) if args.eval_root else None
    if not eval_root_str:
        raise ValueError("'eval_root' field is missing or empty in config file")
    eval_root = Path(eval_root_str)

    print(f"Found {len(config['avatars'])} dataset entries in config")

    combinations = []
    all_ref_videos = {}  # Change to dict: {video_path: dataset}
    for avatar in config['avatars']:

        dataset = avatar.get('dataset')
        if dataset is None:
            raise ValueError(f"Avatar entry missing 'dataset' field")
        print(f"Processing dataset: {dataset}")

        names = avatar.get('name')
        if names is None:
            raise ValueError(f"Avatar entry missing 'names' field (new format required)")
        if not isinstance(names, list):
            raise ValueError(f"Avatar entry 'names' must be a list")

        avatar_root = data_root / dataset

        # Get file patterns with defaults
        audio_patterns_base = avatar.get('audio_files', ['*.wav'])
        ref_image_patterns_base = avatar.get('ref_images', ['*.jpg', '*.jpeg', '*.png'])
        ref_video_patterns_base = avatar.get('ref_videos', ['*.mp4', '*.mov'])

        # Process each name in the list
        for avatar_name in names:
            # print(f"  Processing avatar: {avatar_name}")
            # Normalize patterns by prepending avatar name if needed
            audio_patterns = normalize_patterns(audio_patterns_base, avatar_name)
            ref_image_patterns = normalize_patterns(ref_image_patterns_base, avatar_name)
            ref_video_patterns = normalize_patterns(ref_video_patterns_base, avatar_name)

            audio_files = get_files(audio_patterns, root=avatar_root, return_rel_path=True)
            ref_images = get_files(ref_image_patterns, root=avatar_root, return_rel_path=True)
            ref_videos = get_files(ref_video_patterns, root=avatar_root, return_rel_path=True)
            # print(f"    Found: {len(audio_files)} audio, {len(ref_images)} images, {len(ref_videos)} videos")

            if args.baseline:
                ref_videos = ["null"]
            elif not ref_videos:
                print(f"    WARNING: No reference videos found for {avatar_name}")

            if not audio_files or not ref_images:
                print(f"    SKIPPING {avatar_name}: Missing required files")
                continue

            # Add to dict for bulk processing, tracking which dataset each video belongs to
            for ref_vid in ref_videos:
                all_ref_videos[ref_vid] = dataset

            # Generate combinations
            import itertools
            for audio, ref_img, ref_vid in itertools.product(audio_files, ref_images, ref_videos):
                audio_name = Path(audio).stem
                ref_img_name = Path(ref_img).stem
                ref_vid_name = Path(ref_vid).stem
                combinations.append({
                    'Dataset': dataset,
                    'Avatar': avatar_name,
                    'AudioPath': avatar_root / audio,
                    'RefImagePath': avatar_root / ref_img,
                    'RefVideoPath': avatar_root / ref_vid,
                    'OutputVideoPath': (
                        f"{args.eval_root}/results/"
                        f"{dataset}/{avatar_name}/{audio_name}/{ref_img_name}/{ref_vid_name}.mp4"
                    )
                })
                os.makedirs(f"{args.eval_root}/results/{dataset}/{avatar_name}/{audio_name}/{ref_img_name}", exist_ok=True)

    # Save video list if requested
    if args.output_video_list:
        with open(args.output_video_list, 'w') as f:
            for v in sorted(all_ref_videos.keys()):
                ref_v = os.path.join(all_ref_videos[v], v)  # Use the correct dataset for each video
                f.write(ref_v + '\n')
        print(f"Saved relative paths of {len(all_ref_videos)} unique videos to {args.output_video_list}")

    df = pd.DataFrame(combinations)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved {len(combinations)} combinations to {args.output_csv}")

if __name__ == "__main__":
    main()
