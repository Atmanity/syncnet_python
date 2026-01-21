import argparse
import os
import json
import csv
from typing import Dict, Any, List
import numpy as np

from video_evaluator import VideoEvaluator


def to_json_safe(obj):
    import numpy as np

    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_json_safe(v) for v in obj]
    elif isinstance(obj, tuple):
        return [to_json_safe(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    else:
        return obj


def parse_video_csv_list(video_list_path: str, gt_folder_path: str = None, model_name: str = None) -> List[tuple]:
    """Parse a video list file.

    Expected format: each line contains gen_vid,gt_vid,gt_img
    Separator can be comma or tab.
    Supports both CSV files (with headers) and plain text files.

    Args:
        video_list_path: Path to video list file
        gt_folder_path: Path to reference image and video folder that used for inference
    Returns:
        List of tuples (gen_vid, gt_vid, gt_img)
    """
    video_triplets = []
    with open(video_list_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)

        # Process data rows
        for line_num, row in enumerate(reader, start=2):
            if not row or (len(row) > 0 and row[0].strip().startswith('#')):
                continue

            parts = [p.strip() for p in row]
            # if len(parts) != 5:
            if len(parts) != 6:
                print(f"Warning: Line {line_num} does not have 6 parts, skipping: {row}")
                continue

            # Avatar, AudioPath, RefImagePath, RefVideoPath, gen_vid = parts
            Dataset, Avatar, AudioPath, RefImagePath, RefVideoPath, gen_vid = parts
            if RefVideoPath == "null":
                gt_vid = None
            else:
                # gt_cropped_folder_path = os.path.join(gen_vid.split(model_name, 1)[0], model_name, "cropped")
                # gt_vid = os.path.join(gt_cropped_folder_path, RefVideoPath)
                gt_vid = os.path.join(gt_folder_path, RefVideoPath)
            gt_img = os.path.join(gt_folder_path, RefImagePath)
            video_triplets.append((gen_vid, gt_vid, gt_img))

    return video_triplets


def summarize_metrics(all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean scores across all video evaluations.

    Args:
        all_results: List of metric dictionaries from individual evaluations

    Returns:
        Dictionary with mean scores for each metric
    """
    summary = {
        'num_videos': len(all_results),
        'eval_metrics': {}
    }

    metric_values = {}
    for result in all_results:
        # LSE
        if 'lse' in result and result['lse'] is not None:
            if 'lse' not in metric_values:
                metric_values['lse'] = {}
            lse_dict = result['lse']
            for key, value in lse_dict.items():
                if isinstance(value, (int, float)):
                    if key not in metric_values['lse']:
                        metric_values['lse'][key] = []
                    metric_values['lse'][key].append(value)

        # Pixel quality
        if 'pixel_quality' in result and result['pixel_quality'] is not None:
            if 'pixel_quality' not in metric_values:
                metric_values['pixel_quality'] = {}
            pq_dict = result['pixel_quality']
            for key, value in pq_dict.items():
                if "_mean" not in key:  # only compute mean metrics
                    continue
                if isinstance(value, (int, float)):
                    if key not in metric_values['pixel_quality']:
                        metric_values['pixel_quality'][key] = []
                    metric_values['pixel_quality'][key].append(value)

        # Head motion
        if 'head_motion' in result and result['head_motion'] is not None:
            if 'head_motion' not in metric_values:
                metric_values['head_motion'] = []
            metric_values['head_motion'].append(result['head_motion'])

    # Compute means
    for metric_name, values in metric_values.items():
        if isinstance(values, list):
            # Simple metric (single value)
            summary['eval_metrics'][metric_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)) if len(values) > 1 else 0.0,
                'count': int(len(values))
            }
        elif isinstance(values, dict):
            # Complex metric (multiple sub-metrics)
            summary['eval_metrics'][metric_name] = {}
            for sub_metric, sub_values in values.items():
                summary['eval_metrics'][metric_name][sub_metric] = {
                    'mean': float(np.mean(sub_values)),
                    'std': float(np.std(sub_values)) if len(sub_values) > 1 else 0.0,
                    'count': int(len(sub_values))
                }

            # For LSE offset, also compute mean absolute offset
            if metric_name == 'lse' and 'offset' in values:
                abs_values = [abs(v) for v in values['offset']]
                summary['eval_metrics'][metric_name]['offset_abs_mean'] = {
                    'mean': float(np.mean(abs_values)),
                    'std': float(np.std(abs_values)) if len(abs_values) > 1 else 0.0,
                    'count': int(len(abs_values))
                }
    return summary


def evaluate_video_list(video_list_path: str, gt_folder_path: str = None, model_name: str = None,
                        config_path: str = 'config.yaml',
                        output_dir: str = None, device: str = None) -> Dict[str, Any]:
    """Evaluate a list of videos and compute mean metrics.

    Args:
        video_list_path: Path to file containing video paths (format: gen_vid,gt_vid,gt_img per line)
        gt_folder_path: Path to reference image and video folder that used for inference
        config_path: Configuration file path
        output_dir: Override output directory
        device: Override device

    Returns:
        Dictionary containing summary with mean metrics and individual results
    """
    # Parse video list
    video_triplets = parse_video_csv_list(video_list_path, gt_folder_path, model_name)
    print(f"Found {len(video_triplets)} videos to evaluate")

    # Initialize evaluator
    evaluator = VideoEvaluator(config_path, output_dir, device)

    # Create a batch results directory
    batch_res_dir = evaluator.create_results_directory(output_dir, model_name)

    # Evaluate each video
    all_results = []
    failed_videos = []

    for idx, (gen_vid, gt_vid, gt_img) in enumerate(video_triplets, 1):
        print(f"\n{'='*60}")
        print(f"Evaluating video {idx}/{len(video_triplets)}")
        print(f"{'='*60}")

        try:
            result = evaluator.evaluate_videos(gt_vid, gt_img, gen_vid, config_path, batch_res_dir)
            all_results.append(result)
        except Exception as e:
            print(f"Error evaluating {gen_vid}: {e}")
            failed_videos.append({
                'gen_vid': gen_vid,
                'gt_vid': gt_vid,
                'gt_img': gt_img,
                'error': str(e)
            })
            continue

    # Compute mean metrics
    summary = summarize_metrics(all_results)
    summary['model_name'] = model_name
    summary['failed_videos'] = failed_videos
    summary['individual_results'] = all_results
    summary = to_json_safe(summary)

    # Save summary
    summary_path = os.path.join(batch_res_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total videos evaluated: {summary['num_videos']}")
    print(f"Failed videos: {len(failed_videos)}")
    print(f"\Evaluation Metrics:")
    print(json.dumps(summary['eval_metrics'], indent=2))
    print(f"\nSummary saved to: {summary_path}")

    return summary


def main():
    """Command line interface for video evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_list', type=str, required=True, help='Path to video list file (format: gen_vid,gt_vid,gt_img per line)')
    parser.add_argument('--gt_folder', type=str, help='Path to reference image and video folder that used for inference')
    parser.add_argument('--gt_vid', type=str, help='Ground truth video path (for single video evaluation)')
    parser.add_argument('--gt_img', type=str, help='Ground truth image path (for single video evaluation)')
    parser.add_argument('--gen_vid', type=str, help='Generated video path (for single video evaluation)')
    parser.add_argument('--model_name', type=str, help='Model name')
    parser.add_argument('--config', type=str, default='config.yaml', help='Configuration file path')
    parser.add_argument('--output_dir', type=str, default='./eval_results', help='Override output directory from config')
    parser.add_argument('--device', type=str, help='Override device from config')
    args = parser.parse_args()

    # Evaluate all videos in the list
    results = evaluate_video_list(
        video_list_path=args.video_list,
        gt_folder_path=args.gt_folder,
        model_name=args.model_name,
        config_path=args.config,
        output_dir=args.output_dir,
        device=args.device
    )

    # Print mean metrics
    print("\n" + "="*70)
    print("MEAN METRICS SUMMARY")
    print("="*70)
    print()
    print("lipsync (original & absolute): ", results["eval_metrics"]["lse"]["offset"]["mean"], results["eval_metrics"]["lse"]["offset_abs_mean"]["mean"])
    print("brisque: ", results["eval_metrics"]["pixel_quality"]["brisque_mean"]["mean"])
    print("sharpness: ", results["eval_metrics"]["pixel_quality"]["sharpness_mean"]["mean"])
    print("hyper iqa: ", results["eval_metrics"]["pixel_quality"]["hyper_iqa_mean"]["mean"])
    print("motion: ", results["eval_metrics"]["head_motion"]["mean"])
    print("\n" + "="*70 + "\n")



if __name__ == "__main__":
    main()