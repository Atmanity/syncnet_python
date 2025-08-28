
"""
Prepare Behavior Reference Profiles

This script creates behavior reference profiles from pre-processed motion latents to guide 
avatar generation with specific motion characteristics.

Prerequisites:
- Pre-extracted motion latents saved as: `data/latents_{lia_version}/behavior_ref_{ref_vid_group_name}.pth`
- Input tensor shape: (num_frames, latent_dim) where latent_dim = 512 for LIA/LIA_v3, 1024 for LIA_X
- Video list file containing relative paths to the source videos
- Corresponding LIA model checkpoint for the specified version

Process:
1. Loads motion latents tensor and extracts motion basis (Q) from LIA checkpoint
2. Projects latents onto coefficient space (20-dim for LIA/LIA_v3, 40-dim for LIA_X) using Q matrix
3. Maps video frames to global latent indices based on frame counts
4. Computes coefficient standard deviations per video to capture motion variability
5. Saves behavior profiles as .npy files for inference-time style control

Usage:
    python tools/prepare_behavior_ref.py \
        --lia_version LIA_X \
        --ref_name ref_vid_group_name \
        --root_dir /path/to/video_dir \
        --video_list_file /path/to/video_list.txt

The resulting behavior references can be used during inference to control the style and 
motion characteristics of generated avatar videos (e.g., head movement patterns, 
facial expressions, gesture intensity).

Examples of behavior types: eyebrow movement, mouth opening, head shaking, static poses.
"""

import torch
import cv2
from pathlib import Path
import numpy as np
import os
import argparse

def main(args):

    lia_version = args.lia_version
    latents_path = f"data/latents_{lia_version}/behavior_ref_{args.ref_name}.pth"
    root_dir = args.root_dir
    video_list_file = args.video_list_file
    save_path = f"data/behavior_ref_{lia_version}/{args.ref_name}.npy"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    latents = torch.load(latents_path, map_location="cpu")

    if lia_version == "highres":
        lia_path = "checkpoints/float.pth"
    elif lia_version == "LIA_v3":
        lia_path = "checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth"
    elif lia_version == "LIA_X":
        lia_path = "checkpoints/lia-x.pt"
    else:
        raise ValueError(f"Invalid LIA version: {lia_version}")

    checkpoint = torch.load(lia_path, map_location="cpu")

    ### Q: Basis of motion latent space (512, 20)
    Q, _ = torch.linalg.qr(checkpoint['motion_autoencoder.dec.direction.weight'])

    ### Extract coefficients
    a = torch.matmul(latents, Q) # (num_sample, 20)
    print(f"a.shape: {a.shape} # coefficients (num_sample, 20)")

    ### Read video paths from text file and create frame mapping
    root_path = Path(root_dir)
    video_paths = []
    with open(video_list_file, 'r') as f:
        for line in f:
            relative_path = line.strip()
            if relative_path:  # Skip empty lines
                video_path = root_path / relative_path
                if video_path.exists() and video_path.is_file():
                    video_paths.append(video_path)
                else:
                    print(f"Warning: Video file not found: {video_path}")

    ### Create mapping from (video_path, frame_index) to global latent index
    frame_to_latent_idx = {}
    global_frame_idx = 0
    num_frames = {}

    for video_path in video_paths:
        # Get video frame count
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            num_frames[video_path] = frame_count
            cap.release()
            
            # Map each frame to its global latent index
            for frame_idx in range(frame_count):
                frame_to_latent_idx[(video_path, frame_idx)] = global_frame_idx
                global_frame_idx += 1
        else:
            print(f"Warning: Could not open video: {video_path}")

    print(f"Indexed {global_frame_idx} total frames from {len(video_paths)} videos")

    assert global_frame_idx == latents.shape[0], f"Number of frames {global_frame_idx} does not match number of latents {latents.shape[0]}"


    a_std = {}
    for video_path in video_paths:
        frame_count = num_frames[video_path]
        
        latent_idx = [frame_to_latent_idx[(video_path, frame_idx)] for frame_idx in range(frame_count)]
        a_std[str(video_path.stem)] = a[latent_idx].std(dim=0).cpu().numpy()
        print(f"{str(video_path.stem)}: {a_std[str(video_path.stem)]}")

    np.save(save_path, a_std)
    print(f"LIA version: {lia_version}, ref name: {args.ref_name}, saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lia_version", type=str, default="highres")
    parser.add_argument("--root_dir", type=str, default="/home/ysuh/code/float_mingi/test_assets/ref_video_cropped/")
    parser.add_argument("--video_list_file", type=str, default="behavior_ref_videos.txt")
    parser.add_argument("--ref_name", type=str, default="mingi")
    args = parser.parse_args()

    main(args)


# eyebrows_trim: [0.25113124 0.44077566 0.31780386 1.419671   3.3169286  0.2673527
#  0.60764855 0.6317954  0.6837529  0.5392136  1.1154705  0.83040446
#  0.34607446 0.5515531  0.8690497  1.7151476  1.1502849  0.27760178
#  0.59901464 0.5702705 ]
# open_mouth_large_crop_b20: [0.8138107  2.2766073  0.76686126 3.2217054  2.2260463  0.37686056
#  0.68082076 1.6935602  0.3017657  1.2080276  1.2903521  1.226316
#  0.6799452  0.6683405  0.6978579  4.21814    5.2579317  0.39728093
#  0.51595616 1.0437036 ]
# shake_haed_side_fast_crop_b20: [ 0.9537252   1.5280805   2.206846    3.882572   11.681329    0.89121187
#   0.7909756   1.5141649   1.1175871   0.66635096  0.9906385   1.5135394
#   0.62398714  4.813352    1.6975089   3.7532682   4.311017    1.6031966
#   0.8209155   0.8907863 ]
# shake_haed_updown_slow_crop_b20: [ 0.4943177   4.4569893   1.0306642   4.8903346   5.164792    1.1790923
#   0.4335525   1.8179609   0.7200247   2.0388463   2.691179    1.8524134
#   0.45031133  0.94056916  0.85522205 12.190559    8.799917    0.93217754
#   0.7039839   0.79013264]
# shake_head_side_slow_crop_b20: [ 1.0711292  1.1104928  1.6473674  5.381586  19.524534   1.1575729
#   0.9552391  1.214906   0.9130418  0.5659096  1.147599   1.1215361
#   0.5730902  3.715221   1.4568472  3.8323839  3.5663922  1.3101727
#   1.379692   0.7034906]
# shake_head_updown_fast_crop_b20: [0.40306103 1.2866154  0.4273711  4.0480657  4.4580183  0.8520144
#  0.42362902 1.3642567  0.881164   0.7098364  0.9260071  1.3644196
#  0.32251346 2.0110548  0.44996646 7.6866875  7.3168917  0.4338099
#  0.87519544 0.58590376]
# static_crop10: [0.23318286 0.33510363 0.18356465 0.79729474 1.2066642  0.2883294
#  0.1376414  0.23788303 0.26712155 0.22628649 0.26258618 0.2173554
#  0.13987076 0.16355509 0.27283144 1.1853664  1.0700818  0.19489346
#  0.21329574 0.2823714 ]