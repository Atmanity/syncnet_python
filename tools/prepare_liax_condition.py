import h5py
import torch
import os
import numpy as np
from tqdm import tqdm
import argparse

def main(args):

    dataset = args.dataset
    mode = args.mode
    copy_original = args.copy_original

    hdf5_path = f"data/hdf5_LIA_X/{dataset}_{mode}_preprocessed.h5"
    hdf5_liax_path = f"data/hdf5_LIA_X_condition/{dataset}_{mode}_preprocessed.h5"
    os.makedirs(os.path.dirname(hdf5_liax_path), exist_ok=True)

    # Q: Basis of motion latent space (512, 20)
    checkpoint = torch.load("checkpoints/lia-x.pt", map_location="cpu")
    Q, _ = torch.linalg.qr(checkpoint['dec.direction.weight'])
    Q_float = Q.float().cuda()
    print(f"Q shape: {Q.shape}")
    
    # Copy original h5 file and add alpha group
    with h5py.File(hdf5_path, "r") as src_f:
        with h5py.File(hdf5_liax_path, "w") as dst_f:
            # if copy_original:
            #     # Copy all existing groups and datasets
            #     def copy_group(src_group, dst_group):
            #         for key in tqdm(src_group.keys()):
            #             if isinstance(src_group[key], h5py.Group):
            #                 # Create group and recursively copy
            #                 new_group = dst_group.create_group(key)
            #                 copy_group(src_group[key], new_group)
            #             else:
            #                 # Copy dataset
            #                 src_group.copy(key, dst_group)
                
            #     copy_group(src_f, dst_f)
            #     print("Original structure copied successfully")
            
            # Create alpha group with same structure as r_s
            r_s = src_f["r_s"]
            alpha_group = dst_f.create_group("alpha")
            
            print("Creating alpha group...")
            for video_id in tqdm(r_s.keys()):
                video_group = alpha_group.create_group(video_id)
                print(f"Processing video {video_id}")
                
                for chunk_id in r_s[video_id].keys():
                    # Get r_s data and compute matmul with Q
                    r_s_data = torch.tensor(r_s[video_id][chunk_id][:]).float().cuda()
                    
                    alpha_data = torch.matmul(r_s_data, Q_float)
                    
                    # Store in alpha group
                    video_group.create_dataset(chunk_id, data=alpha_data.cpu().numpy())
                    print(f"  Created alpha[{video_id}][{chunk_id}] with shape {alpha_data.shape}")
            
            print("Alpha group created successfully")
    
    print(f"File saved to: {hdf5_liax_path}")
    
    # Verify the result
    with h5py.File(hdf5_liax_path, "r") as f:
        print("\nVerification:")
        print(f"Groups in file: {list(f.keys())}")
        if "r_s" in f and "alpha" in f:
            r_s = f["r_s"]
            alpha = f["alpha"]
            print(f"r_s videos: {list(r_s.keys())}")
            print(f"alpha videos: {list(alpha.keys())}")
            
            # Check shapes match structure
            for video_id in list(r_s.keys())[:1]:  # Check first video
                print(f"\nVideo {video_id}:")
                print(f"  r_s chunks: {list(r_s[video_id].keys())}")
                print(f"  alpha chunks: {list(alpha[video_id].keys())}")
                
                for chunk_id in list(r_s[video_id].keys())[:1]:  # Check first chunk
                    r_s_shape = r_s[video_id][chunk_id].shape
                    alpha_shape = alpha[video_id][chunk_id].shape
                    print(f"  Chunk {chunk_id}:")
                    print(f"    r_s shape: {r_s_shape}")
                    print(f"    alpha shape: {alpha_shape}")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="RAVDESS")
    parser.add_argument("--mode", type=str, default="talking")
    parser.add_argument("--copy_original", action="store_true")
    args = parser.parse_args()

    print(args)
    main(args)