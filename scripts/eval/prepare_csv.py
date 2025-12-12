import argparse
import yaml
import pandas as pd
import os
from pathlib import Path
import sys
sys.path.append(os.getcwd())
from float.utils import get_files
from loguru import logger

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

    combinations = []
    all_ref_videos = set()

    data_root = config['data_root']
    for avatar in config['avatars']:
        avatar_name = avatar['name']
        print(f"Processing avatar: {avatar_name}")
        
        audio_files = get_files(avatar.get('audio_files', []), root=data_root, return_rel_path=True)
        ref_images = get_files(avatar.get('ref_images', []), root=data_root, return_rel_path=True)
        ref_videos = get_files(avatar.get('ref_videos', []), root=data_root, return_rel_path=True)

        if args.baseline:
            ref_videos = ["null"]

        print(f"audio_files: {audio_files}")

        # Add to set for bulk processing
        # We assume ref_videos in YAML are absolute or relative to CWD.
        all_ref_videos.update(ref_videos)

        import itertools
        for audio, ref_img, ref_vid in itertools.product(audio_files, ref_images, ref_videos):
            audio_name = Path(audio).stem
            ref_img_name = Path(ref_img).stem
            ref_vid_name = Path(ref_vid).stem
            combinations.append({
                'Avatar': avatar_name,
                'AudioPath': audio,
                'RefImagePath': ref_img,
                'RefVideoPath': ref_vid,
                # Output path logic: results/Avatar/audio/ref_image/ref_video.mp4
                'OutputVideoPath': f"{args.eval_root}/results/{avatar_name}/{audio_name}/{ref_img_name}/{ref_vid_name}.mp4"
            })
            os.makedirs(f"{args.eval_root}/results/{avatar_name}/{audio_name}/{ref_img_name}", exist_ok=True)

    # Save video list if requested
    if args.output_video_list:
        with open(args.output_video_list, 'w') as f:
            for v in sorted(list(all_ref_videos)):
                f.write(v + '\n')
        print(f"Saved relative paths of {len(all_ref_videos)} unique videos to {args.output_video_list}")

    df = pd.DataFrame(combinations)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved {len(combinations)} combinations to {args.output_csv}")

if __name__ == "__main__":
    main()
