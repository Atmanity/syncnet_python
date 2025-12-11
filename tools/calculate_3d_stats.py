import os
import h5py
import torch
import argparse
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate 3D stats")
    parser.add_argument("--h5_dir", type=str, default="/mnt/667A81BA54BECACE/float/data/smirk_feats",
                        help="Path to the 3D HDF5 directory")
    parser.add_argument("--dataset_names", type=str, nargs='+', default=["HDTF", "Hallo3_hq", "Interview_v3"],
                        help="Dataset names")
    parser.add_argument("--output_dir", type=str, default="data/",
                        help="Path to the output directory")
    args = parser.parse_args()

    output_name = f"{args.output_dir}/{'_'.join(args.dataset_names)}_3d_stats.pth"
    os.makedirs(args.output_dir, exist_ok=True)

    # Two-pass algorithm to avoid overflow:
    # Pass 1: Calculate means (no squaring, so no overflow)
    # Pass 2: Calculate variance using (x - mean)^2 (more numerically stable)
    
    print("Pass 1: Calculating means...")
    pose_sum = np.zeros(3, dtype=np.float64)
    expression_sum = np.zeros(50, dtype=np.float64)
    jaw_sum = np.zeros(3, dtype=np.float64)
    total_count = 0

    # First pass: calculate means only
    for dataset_name in args.dataset_names:
        h5_file_path = f"{args.h5_dir}/{dataset_name}_3d_features_512x512.h5"
        with h5py.File(h5_file_path, 'r') as f:
            for actor_id in f['pose_params'].keys():                
                pose_data = f[f'pose_params/{actor_id}'][:]  # [N, 3]
                expression_data = f[f'expression_params/{actor_id}'][:]  # [N, 50]
                jaw_data = f[f'jaw_params/{actor_id}'][:]  # [N, 3]
                
                num_frames = pose_data.shape[0]
                
                # Accumulate sums (no squaring, so no overflow risk)
                pose_sum += pose_data.sum(axis=0)
                expression_sum += expression_data.sum(axis=0)
                jaw_sum += jaw_data.sum(axis=0)
                total_count += num_frames

    # Calculate means
    pose_mean = pose_sum / total_count
    expression_mean = expression_sum / total_count
    jaw_mean = jaw_sum / total_count

    if np.isinf(pose_mean).any() or np.isnan(pose_mean).any():
        raise ValueError(f"Pose mean has inf or nan")
    if np.isinf(expression_mean).any() or np.isnan(expression_mean).any():
        raise ValueError(f"Expression mean has inf or nan")
    if np.isinf(jaw_mean).any() or np.isnan(jaw_mean).any():
        raise ValueError(f"Jaw mean has inf or nan")
    
    print(f"  Total count: {total_count:,}")
    print(f"  Means calculated successfully")

    
    # Second pass: calculate variance using (x - mean)^2
    print("Pass 2: Calculating variances...")
    pose_sum_sq_diff = np.zeros(3, dtype=np.float64)
    expression_sum_sq_diff = np.zeros(50, dtype=np.float64)
    jaw_sum_sq_diff = np.zeros(3, dtype=np.float64)

    for dataset_name in args.dataset_names:
        h5_file_path = f"{args.h5_dir}/{dataset_name}_3d_features_512x512.h5"
        with h5py.File(h5_file_path, 'r') as f:
            for actor_id in f['pose_params'].keys():                
                pose_data = f[f'pose_params/{actor_id}'][:]  # [N, 3]
                expression_data = f[f'expression_params/{actor_id}'][:]  # [N, 50]
                jaw_data = f[f'jaw_params/{actor_id}'][:]  # [N, 3]
                
                # Calculate (x - mean)^2, which is more numerically stable
                # This avoids squaring large numbers directly
                pose_diff = pose_data - pose_mean  # [N, 3]
                expression_diff = expression_data - expression_mean  # [N, 50]
                jaw_diff = jaw_data - jaw_mean  # [N, 3]
                
                # Accumulate squared differences
                pose_sum_sq_diff += (pose_diff ** 2).sum(axis=0)
                expression_sum_sq_diff += (expression_diff ** 2).sum(axis=0)
                jaw_sum_sq_diff += (jaw_diff ** 2).sum(axis=0)
    
    # Calculate variances and standard deviations
    # Variance = E[(X - mean)^2] = sum((x - mean)^2) / count
    pose_var = pose_sum_sq_diff / total_count
    expression_var = expression_sum_sq_diff / total_count
    jaw_var = jaw_sum_sq_diff / total_count

    if np.isinf(pose_var).any() or np.isnan(pose_var).any():
        raise ValueError(f"Pose var has inf or nan")
    if np.isinf(expression_var).any() or np.isnan(expression_var).any():
        raise ValueError(f"Expression var has inf or nan")
    if np.isinf(jaw_var).any() or np.isnan(jaw_var).any():
        raise ValueError(f"Jaw var has inf or nan")

    # Ensure non-negative (shouldn't be needed, but safe)
    pose_var = np.maximum(pose_var, 0.0)
    expression_var = np.maximum(expression_var, 0.0)
    jaw_var = np.maximum(jaw_var, 0.0)
    
    # Calculate standard deviations
    pose_std = np.sqrt(pose_var)
    expression_std = np.sqrt(expression_var)
    jaw_std = np.sqrt(jaw_var)
    
    print(f"\nResults:")
    print(f"Pose mean: {pose_mean}, Pose std: {pose_std}")
    print(f"Expression mean: {expression_mean}, Expression std: {expression_std}")
    print(f"Jaw mean: {jaw_mean}, Jaw std: {jaw_std}")

    torch.save({
        'pose_mean': torch.tensor(pose_mean, dtype=torch.float32),
        'pose_std': torch.tensor(pose_std, dtype=torch.float32),
        'expression_mean': torch.tensor(expression_mean, dtype=torch.float32),
        'expression_std': torch.tensor(expression_std, dtype=torch.float32),
        'jaw_mean': torch.tensor(jaw_mean, dtype=torch.float32),
        'jaw_std': torch.tensor(jaw_std, dtype=torch.float32),
    }, output_name)
    print(f"3D stats saved to {output_name}")