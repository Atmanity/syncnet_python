import os
import gc
import h5py
import torch
import argparse
from pathlib import Path


def seconds_to_hms(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec - (h*3600 + m*60)
    # Keep fractional seconds if small decimals exist
    if abs(s - round(s)) < 1e-6:
        return f"{h:02d}:{m:02d}:{int(round(s)):02d}"
    return f"{h:02d}:{m:02d}:{s:06.3f}"

def get_video_paths(video_list_file: str, root_dir: str) -> list[str]:
    video_paths = []
    with open(video_list_file, 'r') as f:
        for line in f:
            relative_path = line.strip()
            if relative_path:  # Skip empty lines
                video_path = Path(root_dir) / relative_path
                if video_path.exists() and video_path.is_file():
                    video_paths.append(video_path)
                else:
                    print(f"Warning: Video file not found: {video_path}")
    
    return video_paths

def get_videoid(video_path: Path, root_dir: Path, video_dataset_name: str) -> str:
    if video_dataset_name == "RAVDESS":
        video_id = video_path.parent.name + "_" + video_path.parts[-1].split(".")[0]
    else:
        video_id = video_id = video_path.stem
    return video_id

@torch.inference_mode()
def gather_features(
    feature_path: str,
    num_gpus: int,
):
    r"""
    Concatenate the 3D features for the same video in the order of frame index.

    Features are saved in the following format:
    {
        video_id (str): {
            frame_idx (int): {
                'pose_params': tensor
                'cam': tensor
                'shape_params': tensor
                'expression_params': tensor
                'eyelid_params': tensor
                'jaw_params': tensor
            },
            ...
        },
    }

    Features will be saved in the following format in the hdf5 file:
    {
        'pose_params': {
            video_id_1 (str): pose_ndarray (float16), (N, 3), N: number of frames
            video_id_2 (str): pose_ndarray (float16), (N, 3), N: number of frames
            ...
        },
        'cam': {
            video_id_1 (str): cam_ndarray (float16), (N, 3)
            ...
        },
        'shape_params': {
            video_id_1 (str): shape_ndarray (float16), (N, 300)
            ...
        },
        'expression_params': {
            video_id_1 (str): expression_ndarray (float16), (N, 50)
            ...
        },
        'eyelid_params': {
            video_id_1 (str): eyelid_ndarray (float16), (N, 2)
            ...
        },
        'jaw_params': {
            video_id_1 (str): jaw_ndarray (float16), (N, 3)
            ...
        }
    }

    Args:
        video_list_file (str): Path to text file containing video file paths relative to root_dir (one per line)
        root_dir (str): Root directory of the dataset
        feature_path (str): Output path to the extracted 3D features in .pth file
        hdf5_path (str): Path to save the concatenated features in HDF5 format
        num_gpus (int): Number of GPUs used for processing
        cleanup (bool): Whether to delete individual rank files after concatenation
    """
    print("\nGathering 3D features from each rank file...")

    # Get base name and extension
    output_base, output_ext = os.path.splitext(feature_path)

    # Collect all rank files
    rank_files = []

    # Dictionaries to store 3D features
    pose_dict = {}
    cam_dict = {}
    shape_dict = {}
    expression_dict = {}
    eyelid_dict = {}
    jaw_dict = {}

    for rank in range(num_gpus):
        rank_file = f"{output_base}_rank{rank}{output_ext}"
        if not os.path.exists(rank_file):
            raise FileNotFoundError(f"Rank file {rank_file} not found!")
        
        rank_files.append(rank_file)

        print(f"Loading {rank_file}...")
        rank_dict = torch.load(rank_file, map_location='cpu')
        # Gather 3D features
        for video_id, frame_dict in rank_dict.items():
            sorted_frame_dict = dict(sorted(frame_dict.items(), key=lambda x: x[0]))

            if video_id in pose_dict:
                # Check if the chunk_dict is in the correct order
                start_frame_idx = list(sorted_frame_dict.keys())[0]
                if start_frame_idx != len(pose_dict[video_id]):
                    raise ValueError(f"(Video {video_id}) Frame index mismatch: start_frame_idx {start_frame_idx} != {len(pose_dict[video_id])}.")
            else:
                pose_dict[video_id] = []
                cam_dict[video_id] = []
                shape_dict[video_id] = []
                expression_dict[video_id] = []
                eyelid_dict[video_id] = []
                jaw_dict[video_id] = []

                start_frame_idx = 0

            for frame_idx in range(start_frame_idx, len(sorted_frame_dict) + start_frame_idx):
                pose_dict[video_id].append(sorted_frame_dict[frame_idx]['pose_params'])
                cam_dict[video_id].append(sorted_frame_dict[frame_idx]['cam'])
                shape_dict[video_id].append(sorted_frame_dict[frame_idx]['shape_params'])
                expression_dict[video_id].append(sorted_frame_dict[frame_idx]['expression_params'])
                eyelid_dict[video_id].append(sorted_frame_dict[frame_idx]['eyelid_params'])
                jaw_dict[video_id].append(sorted_frame_dict[frame_idx]['jaw_params'])

        del rank_dict
        gc.collect()

    print("\n✓ Features gathered successfully!")

    # Print summary statistics
    print(f"\nSummary:")
    print(f"  Number of GPUs: {num_gpus}")
    print(f"  Total videos processed: {len(pose_dict)}")

    return pose_dict, cam_dict, shape_dict, expression_dict, eyelid_dict, jaw_dict, rank_files
    

@torch.inference_mode()
def save_features_hdf5(
    video_dataset_name: str,
    video_list_file: str,
    root_dir: str,
    hdf5_path: str,
    pose_dict: dict,
    cam_dict: dict,
    shape_dict: dict,
    expression_dict: dict,
    eyelid_dict: dict,
    jaw_dict: dict,
    rank_files: list[str],
    cleanup: bool = True
):
    print("\nConcatenating and grouping 3D features by video_id...")

    valid_video_count = 0
    valid_frame_count = 0

    video_paths = get_video_paths(video_list_file, root_dir)

    with h5py.File(hdf5_path, 'w') as f:
        pose_group = f.create_group('pose_params')
        cam_group = f.create_group('cam')
        shape_group = f.create_group('shape_params')
        expression_group = f.create_group('expression_params')
        eyelid_group = f.create_group('eyelid_params')
        jaw_group = f.create_group('jaw_params')

        for idx, video_path in enumerate(video_paths, 1):
            # print(f"  [{idx}/{len(video_paths)}] Processing {video_paths}...")
            video_id = get_videoid(video_path, root_dir, video_dataset_name)
            if video_id not in pose_dict:
                continue

            N = len(pose_dict[video_id])
            
            # Concatenate and free pose features
            pose_feats_np = torch.stack(pose_dict[video_id], dim=0).half().numpy()  # (N, 3)
            pose_group.create_dataset(
                video_id,
                data=pose_feats_np,
                compression='gzip',
                compression_opts=6,
                shuffle=True
            )
            del pose_feats_np, pose_dict[video_id]
            
            # Concatenate and free static latents
            if N != len(cam_dict[video_id]):
                raise ValueError(f"(Video {video_id}) Frame length mismatch for cam: {len(cam_dict[video_id])} != {N}.")
            cam_feats_np = torch.stack(cam_dict[video_id], dim=0).half().numpy()  # (N, 3)
            cam_group.create_dataset(
                video_id,
                data=cam_feats_np,
                compression='gzip',
                compression_opts=6,
                shuffle=True
            )
            del cam_feats_np, cam_dict[video_id]
            
            # Concatenate and free shape features
            if N != len(shape_dict[video_id]):
                raise ValueError(f"(Video {video_id}) Frame length mismatch for shape: {len(shape_dict[video_id])} != {N}.")
            shape_feats_np = torch.stack(shape_dict[video_id], dim=0).half().numpy()  # (N, 300)
            shape_group.create_dataset(
                video_id,
                data=shape_feats_np,
                compression='gzip',
                compression_opts=6,
                shuffle=True
            )
            del shape_feats_np, shape_dict[video_id]

            # Concatenate and free expression features
            if N != len(expression_dict[video_id]):
                raise ValueError(f"(Video {video_id}) Frame length mismatch for expression: {len(expression_dict[video_id])} != {N}.")
            expression_feats_np = torch.stack(expression_dict[video_id], dim=0).half().numpy()  # (N, 50)
            expression_group.create_dataset(
                video_id,
                data=expression_feats_np,
                compression='gzip',
                compression_opts=6,
                shuffle=True
            )
            del expression_feats_np, expression_dict[video_id]

            # Concatenate and free eyelid features
            if N != len(eyelid_dict[video_id]):
                raise ValueError(f"(Video {video_id}) Frame length mismatch for eyelid: {len(eyelid_dict[video_id])} != {N}.")
            eyelid_feats_np = torch.stack(eyelid_dict[video_id], dim=0).half().numpy()  # (N, 2)
            eyelid_group.create_dataset(
                video_id,
                data=eyelid_feats_np,
                compression='gzip',
                compression_opts=6,
                shuffle=True
            )
            del eyelid_feats_np, eyelid_dict[video_id]

            # Concatenate and free jaw features
            if N != len(jaw_dict[video_id]):
                raise ValueError(f"(Video {video_id}) Frame length mismatch for jaw: {len(jaw_dict[video_id])} != {N}.")
            jaw_feats_np = torch.stack(jaw_dict[video_id], dim=0).half().numpy()  # (N, 3)
            jaw_group.create_dataset(
                video_id,
                data=jaw_feats_np,
                compression='gzip',
                compression_opts=6,
                shuffle=True
            )
            del jaw_feats_np, jaw_dict[video_id]

            valid_video_count += 1
            valid_frame_count += N

            # Force garbage collection periodically to free memory immediately
            if idx % 500 == 0:  # Every 500 videos
                gc.collect()
                print(f"  Processed {idx}/{len(video_paths)} videos...")

    # Cleanup individual rank files if requested
    if cleanup:
        print("\nCleaning up individual rank files...")
        for rank_file in rank_files:
            try:
                os.remove(rank_file)
                print(f"  Removed {rank_file}")
            except OSError as e:
                print(f"  Warning: Could not remove {rank_file}: {e}")

    print(f"\nInitial video count: {len(video_paths)} videos")
    print(f"Final valid video count: {valid_video_count} videos")
    print(f"Final valid frame count: {valid_frame_count} frames")
    print(f"Final valid duration: {seconds_to_hms(valid_frame_count / 25)}")
    print(f"Successfully processed data!")
    print(f"Saved to: {hdf5_path}")


def main():
    parser = argparse.ArgumentParser(description='Concatenate latent tensors from parallel preprocessing')
    
    parser.add_argument('--root_dir', type=str, required=True,
                        help='Root directory of the dataset')
    parser.add_argument('--video_dataset_name', type=str, required=True,
                        help='Name of the video dataset')
    parser.add_argument('--video_list_file', type=str, required=True,
                        help='Path to text file containing video file paths relative to root_dir (one per line)')
    parser.add_argument('--feature_path', type=str, default="smirk_3d_features.pth",
                        help='Output path for 3D features in HDF5 format')
    parser.add_argument('--hdf5_path', type=str, required=True,
                        help='Path to save the concatenated features in HDF5 format')
    parser.add_argument('--num_gpus', type=int, required=True,
                        help='Number of GPUs used for processing')
    parser.add_argument('--no_cleanup', action='store_true',
                        help='Keep individual rank files after concatenation')

    args = parser.parse_args()


    pose_dict, cam_dict, shape_dict, expression_dict, eyelid_dict, \
        jaw_dict, rank_files = gather_features(
                                    feature_path = args.feature_path,
                                    num_gpus = args.num_gpus
                                )

    save_features_hdf5(
        video_dataset_name = args.video_dataset_name,
        video_list_file = args.video_list_file,
        root_dir = args.root_dir,
        hdf5_path = args.hdf5_path,
        pose_dict = pose_dict,
        cam_dict = cam_dict,
        shape_dict = shape_dict,
        expression_dict = expression_dict,
        eyelid_dict = eyelid_dict,
        jaw_dict = jaw_dict,
        rank_files = rank_files,
        cleanup = not args.no_cleanup
    )

if __name__ == "__main__":
    main()