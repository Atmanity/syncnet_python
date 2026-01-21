# Copyright (c) 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
from pathlib import Path
import os
import tqdm
import numpy as np
import json

from multiprocessing import Process
from decord import VideoReader
from einops import rearrange

import torch
import torchvision

from hyper_iqa import HyperNet, TargetNet


def get_hyper_iqa_score(video_input, model_hyper, device):
    transforms = torchvision.transforms.Compose(
        [
            torchvision.transforms.CenterCrop(size=224),
            torchvision.transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    video_frames = read_video(video_input)
    video_frames = transforms(video_frames)
    video_frames = video_frames.clone().detach().to(device)
    paras = model_hyper(video_frames)  # 'paras' contains the network weights conveyed to target network

    # Building target network
    model_target = TargetNet(paras).to(device)
    for param in model_target.parameters():
        param.requires_grad = False

    # Quality prediction
    # quality score ranges from 0-100, a higher score indicates a better quality
    pred = model_target(paras["target_in_vec"])  # 'paras['target_in_vec']' is the input to target net
    quality_score = pred.mean().item()

    return quality_score


def gather_paths(input_dir, output_dir):
    # os.makedirs(output_dir, exist_ok=True)
    paths = []

    for video in tqdm.tqdm(sorted(os.listdir(input_dir))):
        if video.endswith(".mp4"):
            video_input = os.path.join(input_dir, video)
            video_output = os.path.join(output_dir, video)
            if os.path.isfile(video_output):
                continue
            paths.append((video_input, video_output))
        elif os.path.isdir(os.path.join(input_dir, video)):
            sub_paths = gather_paths(os.path.join(input_dir, video), os.path.join(output_dir, video))
            paths.extend(sub_paths)

    return paths


def gather_paths_from_list(input_list_file, output_dir, data_root=None):
    """Read video paths from a text file (one path per line)

    Args:
        input_list_file: Text file containing video paths (one per line)
        output_dir: Output directory for processed videos
        data_root: Root directory to prepend to relative paths in input_list_file
    """
    paths = []

    with open(input_list_file, 'r') as f:
        video_paths = [line.strip() for line in f if line.strip()]

    for rel_path in tqdm.tqdm(video_paths, desc="Loading video list"):
        # Combine data_root with relative path if data_root is provided
        if data_root is not None:
            video_input = os.path.join(data_root, rel_path)
        else:
            video_input = rel_path

        if not os.path.exists(video_input):
            print(f"Warning: Video not found: {video_input}")
            continue

        # Generate output path based on input filename
        video_filename = os.path.basename(video_input)
        video_output = os.path.join(output_dir, video_filename)

        if os.path.isfile(video_output):
            continue

        paths.append((video_input, video_output))

    return paths


def read_video(video_path: str):
    vr = VideoReader(video_path)
    first_frame = vr[0].asnumpy()
    middle_frame = vr[len(vr) // 2].asnumpy()
    last_frame = vr[-1].asnumpy()
    vr.seek(0)
    video_frames = np.stack([first_frame, middle_frame, last_frame], axis=0)
    video_frames = torch.from_numpy(rearrange(video_frames, "b h w c -> b c h w"))
    video_frames = video_frames / 255.0
    return video_frames

def get_key(video_path):
    if "realtalk" in video_path.lower():
        filename = os.path.basename(video_path)
        dirname = Path(video_path).parent.name
        return os.path.join(dirname, filename.split(".")[0])
    else:
        filename = os.path.basename(video_path)
        return filename.split(".")[0]

def func(paths, device_id, worker_id, result_dict, quality_score_output_json, save_interval=1000):
    device = f"cuda:{device_id}"

    # Create worker-specific temporary JSON file
    base_name = os.path.splitext(quality_score_output_json)[0]
    temp_json = f"{base_name}_gpu{device_id}_worker{worker_id}_temp.json"

    # Local results dictionary for this worker
    local_results = {}

    model_hyper = HyperNet(16, 112, 224, 112, 56, 28, 14, 7).to(device)
    model_hyper.train(False)

    # load the pre-trained model on the koniq-10k dataset
    model_hyper.load_state_dict(
        (torch.load("checkpoints/auxiliary/koniq_pretrained.pkl", map_location=device, weights_only=True))
    )

    transforms = torchvision.transforms.Compose(
        [
            torchvision.transforms.CenterCrop(size=224),
            torchvision.transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    for idx, (video_input, video_output) in enumerate(tqdm.tqdm(paths, desc=f"GPU {device_id} Worker {worker_id}"), 1):
        try:
            video_frames = read_video(video_input)
            video_frames = transforms(video_frames)
            video_frames = video_frames.clone().detach().to(device)
            paras = model_hyper(video_frames)  # 'paras' contains the network weights conveyed to target network

            # Building target network
            model_target = TargetNet(paras).to(device)
            for param in model_target.parameters():
                param.requires_grad = False

            # Quality prediction
            pred = model_target(paras["target_in_vec"])  # 'paras['target_in_vec']' is the input to target net

            # quality score ranges from 0-100, a higher score indicates a better quality
            quality_score = pred.mean().item()
            key = get_key(video_input)

            # Save to both local dict and shared dict
            local_results[key] = {"quality_score": quality_score}
            result_dict[key] = {"quality_score": quality_score}
            print(f"Input video: {video_input}\nVisual quality score: {quality_score:.2f}")

            # Periodically save local results to worker-specific temp JSON
            if idx % save_interval == 0:
                with open(temp_json, "w") as f:
                    json.dump(local_results, f, indent=2)
                print(f"💾 [GPU {device_id} Worker {worker_id}] Saved checkpoint at {idx}/{len(paths)} videos to {temp_json}")

        except Exception as e:
            print(f"Error processing {video_input}: {e}")

    # Final save of this worker's results to temp file
    with open(temp_json, "w") as f:
        json.dump(local_results, f, indent=2)
    print(f"✅ [GPU {device_id} Worker {worker_id}] Completed all {len(paths)} videos and saved to {temp_json}")


def split(a, n):
    k, m = divmod(len(a), n)
    return (a[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n))


# def filter_visual_quality_multi_gpus(input_dir, output_dir, num_workers):
#     gather_paths(input_dir, output_dir)
#     num_devices = torch.cuda.device_count()
#     if num_devices == 0:
#         raise RuntimeError("No GPUs found")
#     split_paths = list(split(paths, num_workers * num_devices))
#     processes = []

#     for i in range(num_devices):
#         for j in range(num_workers):
#             process_index = i * num_workers + j
#             process = Process(target=func, args=(split_paths[process_index], i))
#             process.start()
#             processes.append(process)

#     for process in processes:
#         process.join()

def filter_visual_quality_multi_gpus(
        input_dir=None,
        input_list=None,
        data_root=None,
        output_dir=None,
        num_workers=4,
        quality_score_output_json=None,
        max_videos=None,
        gpu_ids=None,
):
    # Gather paths from either directory or list file
    if input_dir is not None:
        paths = gather_paths(input_dir, output_dir)
    elif input_list is not None:
        paths = gather_paths_from_list(input_list, output_dir, data_root)
    else:
        raise ValueError("Either input_dir or input_list must be provided")

    if max_videos is not None:
        paths = paths[:max_videos]

    # If no GPU IDs specified, use all available GPUs
    if gpu_ids is None:
        num_devices = torch.cuda.device_count()
        if num_devices == 0:
            raise RuntimeError("No GPUs found")
        gpu_ids = list(range(num_devices))
    else:
        # Validate that specified GPU IDs exist
        num_available_gpus = torch.cuda.device_count()
        for gpu_id in gpu_ids:
            if gpu_id >= num_available_gpus:
                raise RuntimeError(f"GPU {gpu_id} not available. Only {num_available_gpus} GPUs found.")

    num_devices = len(gpu_ids)
    split_paths = list(split(paths, num_workers * num_devices))
    manager = torch.multiprocessing.Manager()
    result_dict = manager.dict()
    processes = []

    for i, gpu_id in enumerate(gpu_ids):
        for j in range(num_workers):
            process_index = i * num_workers + j
            worker_id = j  # Worker ID within this GPU
            process = Process(target=func, args=(split_paths[process_index], gpu_id, worker_id, result_dict, quality_score_output_json))
            process.start()
            processes.append(process)

    for process in processes:
        process.join()

    # Merge all temporary JSON files into the final output
    print("🔄 Merging temporary JSON files...")
    base_name = os.path.splitext(quality_score_output_json)[0]
    temp_pattern = f"{base_name}_gpu*_worker*_temp.json"

    merged_results = {}
    temp_files = []

    # Find all temporary files
    import glob
    temp_files = glob.glob(temp_pattern)

    # Merge all temp files
    for temp_file in temp_files:
        if os.path.exists(temp_file):
            with open(temp_file, "r") as f:
                temp_data = json.load(f)
                merged_results.update(temp_data)
            print(f"  Merged: {temp_file} ({len(temp_data)} videos)")

    # Save final merged results
    with open(quality_score_output_json, "w") as f:
        json.dump(merged_results, f, indent=2)
    print(f"✅ Visual quality scores saved to: {quality_score_output_json} (Total: {len(merged_results)} videos)")

    # Clean up temporary files
    for temp_file in temp_files:
        try:
            os.remove(temp_file)
            print(f"  Cleaned up: {temp_file}")
        except Exception as e:
            print(f"  Warning: Could not remove {temp_file}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter videos by visual quality using HyperIQA")

    # Input source: either directory or list file
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-dir", type=str,
                             help="Input directory containing videos")
    input_group.add_argument("--input-list", type=str,
                             help="Text file containing video paths (one per line)")

    parser.add_argument("--data-root", type=str, default=None,
                        help="Root directory to prepend to relative paths in input-list")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for high quality videos")
    parser.add_argument("--output-json", type=str, required=True,
                        help="Output JSON file to save quality scores")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Number of worker processes per GPU (default: 4)")
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=None,
                        help="Specific GPU IDs to use (e.g., --gpu-ids 0 1 2). If not specified, uses all available GPUs")
    parser.add_argument("--max-videos", type=int, default=None,
                        help="Maximum number of videos to process (default: process all)")

    args = parser.parse_args()

    print(f"Input directory: {args.input_dir if args.input_dir else 'N/A'}")
    print(f"Input list: {args.input_list if args.input_list else 'N/A'}")
    print(f"Data root: {args.data_root if args.data_root else 'N/A'}")
    print(f"Output directory: {args.output_dir}")
    print(f"Output JSON: {args.output_json}")
    print(f"Number of workers per GPU: {args.num_workers}")
    print(f"GPU IDs: {args.gpu_ids if args.gpu_ids else 'All available GPUs'}")
    print(f"Max videos: {args.max_videos if args.max_videos else 'All videos'}")

    filter_visual_quality_multi_gpus(
        input_dir=args.input_dir,
        input_list=args.input_list,
        data_root=args.data_root,
        output_dir=args.output_dir,
        num_workers=args.num_workers,
        quality_score_output_json=args.output_json,
        max_videos=args.max_videos,
        gpu_ids=args.gpu_ids
    )