import os
from glob import glob
import torch
from pathlib import Path
from tools.prepare_behavior_ref_e2e import get_Q_from_lia, get_ref_behaviors
from tools.deprecated.behavior.common_paths import similarity_dir as SIMILARITY_DIR
from tools.deprecated.behavior.common_paths import video_root_dir as VIDEO_ROOT_DIR
from tools.deprecated.behavior.common_paths import lia_version as LIA_VERSION
from tools.deprecated.behavior.common_paths import lia_path as LIA_PATH
from tools.deprecated.behavior.common_paths import generation_assets_dir as GENERATION_ASSETS_DIR
from tools.deprecated.behavior.common_paths import generated_videos_dir as GENERATED_VIDEOS_DIR
from tools.deprecated.behavior.common_paths import GPU_ID as GPU_ID
from tools.deprecated.behavior.common_paths import video_list_file as VIDEO_LIST_FILE
from tools.deprecated.behavior.common_paths import shapes_dir as SHAPES_DIR

def prepare_generation_assets(avatar_name, num_sample=5):
    """
    Generate video for the participant with the highest similarity score
    """
    #
    generation_assets_dir = GENERATION_ASSETS_DIR / avatar_name
    generated_videos_dir = GENERATED_VIDEOS_DIR / avatar_name
    os.makedirs(generation_assets_dir, exist_ok=True)
    os.makedirs(generated_videos_dir, exist_ok=True)
    #
    ### 1. Get the participant with the highest similarity score
    similarity_dir = SIMILARITY_DIR / avatar_name
    similarity_files = sorted([file for file in list(similarity_dir.glob("*.png")) if file.stem[0].isdigit()])
    similarity_scores = [float(file.stem.split("_")[-1]) for file in similarity_files]
    pid_list = [file.stem.split("_")[1] for file in similarity_files]
    print(similarity_files)
    print(similarity_scores)
    print(pid_list)
    #
    ### 2. Get reference videos for the selected participants
    REF_VID_LIST_TXT = f"{generation_assets_dir}/ref_vid_list.txt"
    ref_video_paths = []
    over30db_list = open(VIDEO_LIST_FILE, 'r').read().splitlines()
    pid_to_video_list = {pid: [path for path in over30db_list if pid in Path(path).stem] for pid in pid_list}
    pid_to_video_list = {pid: sorted(pid_to_video_list[pid])[:num_sample] for pid in pid_list}
    print(pid_to_video_list)
    if os.path.exists(REF_VID_LIST_TXT):
        print(f"REF_VID_LIST_TXT already exists: {REF_VID_LIST_TXT}")
        ref_video_paths = open(REF_VID_LIST_TXT, 'r').read().splitlines()
    else:
        with open(REF_VID_LIST_TXT, 'w') as f:
            for pid in pid_list:
                for video_path in pid_to_video_list[pid]:
                    ref_video_paths.append(VIDEO_ROOT_DIR / video_path)
                    f.write(f"{VIDEO_ROOT_DIR / video_path}\n")
    
    ### 3. Prepare test assets using the selected reference videos
    cmd = f"""
    CUDA_VISIBLE_DEVICES={GPU_ID} PYTHONPATH=./ python tools/prepare_test_assets.py \
    --ref_vid_list_txt {REF_VID_LIST_TXT} \
    --lia_version {LIA_VERSION} \
    --lia_path {LIA_PATH} \
    --save_dir {generation_assets_dir}
    """
    # Run the command
    print(f"generated_assets_dir: {generation_assets_dir}")
    os.system(cmd)

    #
    ### 4. Prepare the combined pth file for the reference videos
    motion_latents_list = [torch.load(generation_assets_dir / Path(path).name.replace(".mp4", ".pth"))['r_s'] for path in ref_video_paths]
    Q = get_Q_from_lia(LIA_PATH)
    print(f"len(motion_latents_list): {len(motion_latents_list)}")
    ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    identity_list = [Path(path).stem.split("_")[3].replace("A", "") for path in ref_video_paths]
    r_s_refvid_0 = torch.cat([torch.load(SHAPES_DIR / f"{id}.pth")['r_s'] for id in identity_list], dim=0) # (num_ref, 512)
    ref_behavior['r_s_refvid_0'] = r_s_refvid_0
    behavior_ref_save_path = f"{generation_assets_dir}/behavior_ref.pth"
    os.makedirs(os.path.dirname(behavior_ref_save_path), exist_ok=True)
    torch.save(ref_behavior, behavior_ref_save_path)
    print(f"saved {behavior_ref_save_path}")
    #

    #
    ### 5. Generate videos
    cmd = f"""
    CUDA_VISIBLE_DEVICES={GPU_ID} PYTHONPATH=./ uv run python tests/offline_inference.py \
    {avatar_name} \
    {behavior_ref_save_path} \
    {generated_videos_dir}
    """
    print("Run the command in avatar_service/audio-to_avatar/")
    print(cmd)