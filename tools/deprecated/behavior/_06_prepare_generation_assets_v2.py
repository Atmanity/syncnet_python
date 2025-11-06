import os
from glob import glob
import torch
import numpy as np
from pathlib import Path
import pandas as pd
import h5py
from tools.prepare_behavior_ref_e2e import get_Q_from_lia, get_ref_behaviors
from tools.deprecated.behavior.common_paths import lia_version as LIA_VERSION
from tools.deprecated.behavior.common_paths import lia_path as LIA_PATH
from tools.deprecated.behavior.common_paths import GPU_ID as GPU_ID
from tools.deprecated.behavior.common_paths import shapes_dir as SHAPES_DIR
from tools.deprecated.behavior.common_paths import gallery_dir as GALLERY_DIR
from tools.deprecated.behavior.common_paths import neutral_pose_csv as NEUTRAL_POSE_CSV
from tools.deprecated.behavior.common_paths import all_frames_pose_csv as ALL_FRAMES_POSE_CSV

def write_txt(lines, save_path):
    with open(save_path, "w") as f:
        for line in lines:
            f.write(f"{line}\n")

def prepare_generation_assets_singleID(avatar_name):
    """
    Generate video for the participant with the highest similarity score
    """
    #
    data = pd.read_csv(ALL_FRAMES_POSE_CSV)
    is_pid = data['participant_id'].isin(avatar_name) if isinstance(avatar_name, list) else data['participant_id'] == avatar_name
    video_list = sorted(list(set(data[is_pid]['video_path'].tolist())))
    print(f"len(video_list): {len(video_list)}")
    os.makedirs(GALLERY_DIR, exist_ok=True)
    write_txt(video_list, GALLERY_DIR / "vid_list.txt")
    
    ### 3. Prepare test assets using the selected reference videos
    cmd = f"""
    CUDA_VISIBLE_DEVICES={GPU_ID} PYTHONPATH=./ python tools/prepare_test_assets.py \
    --ref_vid_list_txt {GALLERY_DIR / "vid_list.txt"} \
    --lia_version {LIA_VERSION} \
    --lia_path {LIA_PATH} \
    --save_dir {GALLERY_DIR}
    """
    # Run the command
    print(f"gallery_dir: {GALLERY_DIR}")
    os.system(cmd)
    
    ### 4. Prepare the combined pth file for the reference videos
    motion_latents_list = [torch.load(GALLERY_DIR / Path(path).name.replace(".mp4", ".pth"))['r_s'] for path in video_list]
    Q = get_Q_from_lia(LIA_PATH)
    print(f"len(motion_latents_list): {len(motion_latents_list)}")
    ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    identity_list = [Path(path).stem.split("_")[3].replace("A", "") for path in video_list]
    r_s_refvid_0 = torch.cat([torch.load(SHAPES_DIR / f"{id}.pth")['r_s'] for id in identity_list], dim=0) # (num_ref, 512)
    ref_behavior['r_s_refvid_0'] = r_s_refvid_0
    behavior_ref_save_path = f"{GALLERY_DIR}/behavior_ref.pth"
    os.makedirs(os.path.dirname(behavior_ref_save_path), exist_ok=True)
    torch.save(ref_behavior, behavior_ref_save_path)
    print(f"saved {behavior_ref_save_path}")
    #

    #
    ### 5. Generate videos
    # ref_appearance_pid = "P0086"
    # cmd = f"""
    # CUDA_VISIBLE_DEVICES={GPU_ID} PYTHONPATH=./ uv run python tests/offline_inference_v2.py \
    # {avatar_name} \
    # {behavior_ref_save_path} \
    # {GALLERY_DIR}/results/
    # """
    # print("Run the command in avatar_service/audio-to_avatar/")
    # print(cmd)

def prepare_generation_assets_Seamless_v3_listening_singleID(avatar_name):
    """
    Generate video for the participant with the highest similarity score
    """
    #
    data = pd.read_csv(ALL_FRAMES_POSE_CSV)
    is_pid = data['participant_id'].isin(avatar_name) if isinstance(avatar_name, list) else data['participant_id'] == avatar_name
    video_list = sorted(list(set(data[is_pid]['video_path'].tolist())))
    print(f"len(video_list): {len(video_list)}")
    os.makedirs(GALLERY_DIR, exist_ok=True)
    write_txt(video_list, GALLERY_DIR / "vid_list.txt")

    ### 4. Prepare the combined pth file for the reference videos
    key_list = [Path(path).stem for path in video_list]
    with h5py.File("data/hdf5_LIA_v4/Seamless_v3_listening_preprocessed.h5") as f:
        motion_latents_list = [torch.from_numpy(np.concatenate([f['r_s'][key][chunk][()] for chunk in f['r_s'][key].keys()], axis=0)).float() for key in key_list]
    Q = get_Q_from_lia(LIA_PATH)
    print(f"len(motion_latents_list): {len(motion_latents_list)}")
    ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    identity_list = [Path(path).stem.split("_")[3].replace("A", "") for path in video_list]
    r_s_refvid_0 = torch.cat([torch.load(SHAPES_DIR / f"{id}.pth")['r_s'] for id in identity_list], dim=0) # (num_ref, 512)
    ref_behavior['r_s_refvid_0'] = r_s_refvid_0
    behavior_ref_save_path = f"{GALLERY_DIR}/behavior_ref.pth"
    os.makedirs(os.path.dirname(behavior_ref_save_path), exist_ok=True)
    torch.save(ref_behavior, behavior_ref_save_path)
    print(f"saved {behavior_ref_save_path}")

def prepare_generation_assets_Seamless_v3_from_gallery_csv(gallery_csv):
    """
    Generate video for the participant with the highest similarity score
    """
    #
    data = pd.read_csv(gallery_csv)
    video_list = sorted(list(set(data['video_path'].tolist())))
    print(f"len(video_list): {len(video_list)}")
    os.makedirs(GALLERY_DIR, exist_ok=True)
    write_txt(video_list, GALLERY_DIR / "vid_list.txt")

    ### 4. Prepare the combined pth file for the reference videos
    key_list = [Path(path).stem for path in video_list]
    with h5py.File("data/hdf5_LIA_v4/Seamless_v3_listening_preprocessed.h5") as f:
        motion_latents_list = [torch.from_numpy(np.concatenate([f['r_s'][key][chunk][()] for chunk in f['r_s'][key].keys()], axis=0)).float() for key in key_list]
    Q = get_Q_from_lia(LIA_PATH)
    print(f"len(motion_latents_list): {len(motion_latents_list)}")
    ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    identity_list = [Path(path).stem.split("_")[3].replace("A", "") for path in video_list]
    r_s_refvid_0 = torch.cat([torch.load(SHAPES_DIR / f"{id}.pth")['r_s'] for id in identity_list], dim=0) # (num_ref, 512)
    ref_behavior['r_s_refvid_0'] = r_s_refvid_0
    behavior_ref_save_path = f"{GALLERY_DIR}/behavior_ref.pth"
    os.makedirs(os.path.dirname(behavior_ref_save_path), exist_ok=True)
    torch.save(ref_behavior, behavior_ref_save_path)
    print(f"saved {behavior_ref_save_path}")

def prepare_generation_assets(avatar_name, num_sample=5):
    """
    Generate video for the participant with the highest similarity score
    """
    #
    data = pd.read_csv(NEUTRAL_POSE_CSV)
    has_neutral = data[data['yaw'].abs() < 10][data['pitch'].abs() < 10][data['roll'].abs() < 5][data['roll'].abs() + data['yaw'].abs() + data['roll'].abs() < 10]

    # 2. Get reference videos for the selected participants
    video_list = has_neutral['video_path'].tolist()[:25]
    os.makedirs(GALLERY_DIR, exist_ok=True)
    write_txt(video_list, GALLERY_DIR / "vid_list.txt")
    
    ### 3. Prepare test assets using the selected reference videos
    cmd = f"""
    CUDA_VISIBLE_DEVICES={GPU_ID} PYTHONPATH=./ python tools/prepare_test_assets.py \
    --ref_vid_list_txt {GALLERY_DIR / "vid_list.txt"} \
    --lia_version {LIA_VERSION} \
    --lia_path {LIA_PATH} \
    --save_dir {GALLERY_DIR}
    """
    # Run the command
    print(f"gallery_dir: {GALLERY_DIR}")
    # os.system(cmd)

    #
    ### 4. Prepare the combined pth file for the reference videos
    motion_latents_list = [torch.load(GALLERY_DIR / Path(path).name.replace(".mp4", ".pth"))['r_s'] for path in video_list]
    Q = get_Q_from_lia(LIA_PATH)
    print(f"len(motion_latents_list): {len(motion_latents_list)}")
    ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    identity_list = [Path(path).stem.split("_")[3].replace("A", "") for path in video_list]
    r_s_refvid_0 = torch.cat([torch.load(SHAPES_DIR / f"{id}.pth")['r_s'] for id in identity_list], dim=0) # (num_ref, 512)
    ref_behavior['r_s_refvid_0'] = r_s_refvid_0
    behavior_ref_save_path = f"{GALLERY_DIR}/behavior_ref.pth"
    os.makedirs(os.path.dirname(behavior_ref_save_path), exist_ok=True)
    torch.save(ref_behavior, behavior_ref_save_path)
    print(f"saved {behavior_ref_save_path}")
    #

    #
    ### 5. Generate videos
    avatar_name = "P0066"
    cmd = f"""
    CUDA_VISIBLE_DEVICES={GPU_ID} PYTHONPATH=./ uv run python tests/offline_inference_v2.py \
    {avatar_name} \
    {behavior_ref_save_path} \
    {GALLERY_DIR}/results/
    """
    print("Run the command in avatar_service/audio-to_avatar/")
    print(cmd)