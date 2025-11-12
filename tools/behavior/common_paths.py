from pathlib import Path
from loguru import logger

lia_version = "LIA_v4"
dataset_name = "Eurie"
# dataset_name = "influencers"
# dataset_name = "Seamless_v3_listening"
target_pid = "PhilHellmuth"
selection_method = "A"
gallery_name = f"{selection_method}_{target_pid}"

DATA = Path("data")
CKPTS = DATA / "checkpoints"
BEHAV_ANAL = DATA / "behavior_analysis"

""" Inputs """
# lia_version = "LIA_v4"
# lia_path = CKPTS / "lia_v4.pth"
lia_version = "LIA_X"
lia_path = "checkpoints/lia-x.pt"
# psnr_path = PSNR_DIR / f"{dataset_name}_visual_quality.csv" -> already reflected in the video_list_file

""" Inputs """
video_root_dir = Path("/data/Seamless/v3")
# video_list_file = BEHAV_ANAL / f"{dataset_name}_self_reconstruction_over_30dB.txt"
video_list_file = BEHAV_ANAL / f"video_list_example.txt"
### Image preprocessing (shared directory for all targets)
preprocess_image_dir = BEHAV_ANAL / dataset_name / "preprocess_image"
raw_image_dir = preprocess_image_dir / "raw"

""" Derived paths """
# Using nanobanana for neutral pose image
neutral_pose_image_dir = preprocess_image_dir / "neutral_pose"
# Detect & crop from neutral pose image
neutral_cropped_image_dir = preprocess_image_dir / "neutral_cropped"
# Latents of the neutral cropped image
neutral_image_latent_path = preprocess_image_dir / f"latents_{lia_version}.pth"

### Video preprocessing
preprocess_video_dir = BEHAV_ANAL / dataset_name / "preprocess_video"
# Using nanobanana, one frame per participant
neutral_pose_video_dir = preprocess_video_dir / "neutral_pose"
# Detect & crop from neutral pose frames
neutral_cropped_video_dir = preprocess_video_dir / "neutral_cropped"
# Data neutral pose directory
data_neutral_pose_root = Path("data") / "neutral_pose" / dataset_name / "v1" 
data_neutral_pose_images_dir = data_neutral_pose_root / "images"
data_pid_list_txt = data_neutral_pose_root / "pid_list.txt"
raw_neutral_video_latent_path = data_neutral_pose_root / f"latents_{lia_version}_rank0.pth"
## -> copy to data/neutral_pose/Seamless_v3_listening/v1/images/
## -> cd data/neutral_pose/Seamless_v3_listening/v1/images/; ls -1 *.png > ../pid_list.txt
# Latents of the neutral cropped frames
neutral_video_latent_path = data_neutral_pose_root / f"latents_{lia_version}.pth"
# Master CSV columns (updated by each script):
#   - _02_1: video_path, participant_id, frame_index, yaw, pitch, roll
#   - _02_2: + emotion
#   - Future: + latent, eye_blinking_frequency, etc.
all_video_csv = preprocess_video_dir / "all_video.csv"

### Gallery csv
# Selected rows from all_video.csv
gallery_csv = BEHAV_ANAL / dataset_name / "gallery"/ f"{gallery_name}.csv"
# Combined pth file for the selected reference videos
gallery_pth = BEHAV_ANAL / dataset_name / "gallery" / lia_version / f"{gallery_name}.pth"

""" Visualization """
visualization_dir = BEHAV_ANAL / dataset_name / "visualization"
visualization_html = visualization_dir / f"{dataset_name}_{selection_method}.html"

logger.info(f"================================================")
logger.info(f"Common paths for {dataset_name} with {selection_method} selection method")
logger.info(f"================================================")
logger.info(f"lia_version:                {lia_version}")
logger.info(f"lia_path:                   {lia_path}")
logger.info(f"Inputs: ========================================")
# logger.info(f"psnr_path: {psnr_path}")
logger.info(f"video_root_dir:             {video_root_dir}")
logger.info(f"video_list_file:            {video_list_file}")
logger.info(f"preprocess_image_dir:       {preprocess_image_dir}")
logger.info(f"raw_image_dir:              {raw_image_dir}")
logger.info(f"Derived directories: ========================================")
logger.info(f"neutral_pose_image_dir:     {neutral_pose_image_dir}")
logger.info(f"neutral_cropped_image_dir:  {neutral_cropped_image_dir}")
logger.info(f"neutral_image_latent_path: {neutral_image_latent_path}")
logger.info(f"preprocess_video_dir:       {preprocess_video_dir}")
logger.info(f"neutral_cropped_video_dir:  {neutral_cropped_video_dir}")
logger.info(f"neutral_video_latent_path: {neutral_video_latent_path}")
logger.info(f"CSV paths: ========================================")
logger.info(f"all_video_csv:              {all_video_csv}")
logger.info(f"gallery_csv:                {gallery_csv}")
logger.info(f"Gallery: ========================================")
logger.info(f"gallery_pth:                {gallery_pth}")
logger.info(f"Visualization: ========================================")
logger.info(f"visualization_dir:          {visualization_dir}")
logger.info(f"visualization_html:         {visualization_html}")