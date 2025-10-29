from pathlib import Path

lia_version = "LIA_v4"
# dataset_name = "Seamless_v2_listening"
dataset_name = "Seamless_v3_listening"
# selection_method = "refined_neutral_pose_similarity"
selection_method = "contains_neutral_pose"

DATA = Path("data")
CKPTS = DATA / "checkpoints"
BEHAV_ANAL = DATA / "behavior_analysis"
PSNR_DIR = DATA / "self-reconstruction_psnr"
INFLUENCER = DATA / "behavior_control" / "influencer_v1"
LATENTS_DIR = INFLUENCER / f"latents_{lia_version}"
REF_IMAGE_DIR = LATENTS_DIR / "ref_image"
GPU_ID = 2

lia_path = CKPTS / "lia_v4.pth"
psnr_path = PSNR_DIR / f"{dataset_name}_visual_quality.csv"

# Derived paths
video_root_dir = Path("/data/Seamless/v3")
video_list_file = BEHAV_ANAL / f"{dataset_name}_self_reconstruction_over_30dB.txt"
neutral_pose_csv = BEHAV_ANAL / f"{dataset_name}_neutral_pose_per_participant.csv"
neutral_pose_frames_dir = BEHAV_ANAL / f"{dataset_name}_neutral_frames"
all_frames_pose_csv = BEHAV_ANAL / f"{dataset_name}_all_frames_pose.csv"  # pose information of every 5 frames for all videos
shapes_dir = BEHAV_ANAL / f"{dataset_name}_neutral_frames" / f"latents_{lia_version}"
# similarity_dir = BEHAV_ANAL / f"{dataset_name}_neutral_frames" / f"similarity_{lia_version}"
# generation_assets_dir = BEHAV_ANAL / f"{dataset_name}_neutral_frames" / f"generation_assets_{lia_version}"
# generated_videos_dir = BEHAV_ANAL / f"{dataset_name}_neutral_frames" / f"generated_videos_{lia_version}"
similarity_dir = BEHAV_ANAL / f"{dataset_name}_{selection_method}" / f"similarity_{lia_version}"
generation_assets_dir = BEHAV_ANAL / f"{dataset_name}_{selection_method}" / f"generation_assets_{lia_version}"
generated_videos_dir = BEHAV_ANAL / f"{dataset_name}_{selection_method}" / f"generated_videos_{lia_version}"
gallery_dir = BEHAV_ANAL / "gallery" / f"{dataset_name}_{selection_method}" / f"{lia_version}"
mapping_csv = BEHAV_ANAL / "Seamless_mp4_path_mapping.csv"


print(f"video_root_dir: {video_root_dir}")
print(f"video_list_file: {video_list_file}")
print(f"neutral_pose_csv: {neutral_pose_csv}")
print(f"neutral_pose_frames_dir: {neutral_pose_frames_dir}")
print(f"all_frames_pose_csv: {all_frames_pose_csv}")
print(f"shapes_dir: {shapes_dir}")
# print(f"similarity_dir: {similarity_dir}")
print(f"generation_assets_dir: {generation_assets_dir}")
print(f"generated_videos_dir: {generated_videos_dir}")
print(f"gallery_dir: {gallery_dir}")
print(f"mapping_csv: {mapping_csv}")