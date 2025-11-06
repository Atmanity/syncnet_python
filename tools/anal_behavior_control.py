from tools.behavior import common_paths
from tools.extract_motion_latents_video import extract_latents_image
import os
import torch

### 1. Preprocess the target person's image (assume the cropped image is already prepared)
# # 1.1. Extract the neutral pose image
# cmd = f"PYTHONPATH=./ python tools/behavior/_01_1_image_neutral_pose.py"
# os.system(cmd)
# # 1.2. Detect & crop from neutral pose image
# cmd = f"PYTHONPATH=./ python tools/detect_and_crop.py --image_dir {common_paths.neutral_pose_image_dir} --output_dir {common_paths.neutral_cropped_image_dir}"
# os.system(cmd)
# print(f"✅ Done detecting and cropping the neutral pose image, saved to {common_paths.neutral_cropped_image_dir}")
# 1.3. Extract the latents of the neutral cropped image
### TODO

### 2. Preprocess the videos and create the master CSV (assume the cropped videos are already prepared)
# # 2.1. Extract pose information and create pose CSV
# cmd = f"PYTHONPATH=./ python tools/behavior/_02_1_create_pose_csv.py"
# os.system(cmd)

# # 2.2. Add emotion information to pose CSV
# cmd = f"PYTHONPATH=./ python tools/behavior/_02_2_add_emotion_to_pose_csv.py"
# os.system(cmd)

# # 2.3 Visualize the CSV
# cmd = f"PYTHONPATH=./ python tools/behavior/_02_3_visualize_pose_csv.py"
# os.system(cmd)

# 2.4 Given the neutral pose images per participant, detect and crop the neutral pose frames
# You need to prepare the neutral pose images per participant first (nanobanana is used for now)
print("\nStep 2: Detecting and cropping neutral pose frames...")
cmd = f"""
python tools/detect_and_crop.py \
--gpu_ids 1 2 \
--image_dir {common_paths.neutral_pose_video_dir} \
--output_dir {common_paths.neutral_cropped_video_dir}
"""
print(cmd)
# os.system(cmd)

# 2.4.1 Copy the neutral cropped frames to the neutral pose video directory
cmd = f"""
cp -r {common_paths.neutral_cropped_video_dir} {common_paths.data_neutral_pose_dir}
"""
print(cmd)
# os.system(cmd)
# 2.4.2 Create the PID list txt file
cmd = f"""
cd {common_paths.data_neutral_pose_dir} && ls -1 *.png > {common_paths.data_pid_list_txt}
"""
print(cmd)
# os.system(cmd)

# 2.5 Given the neutral cropped frames, extract the latents
print("\nStep 2: Extracting neutral pose latents...")
extract_latents_image(
    root_dir=common_paths.data_neutral_pose_dir,
    image_list_file=common_paths.data_pid_list_txt,
    output_path=common_paths.neutral_video_latent_path, # saves to raw_neutral_video_latent_path (TODO: fix this)
    batch_size=8,
    rank=0,
    lia_path=common_paths.lia_path,
    lia_version=common_paths.lia_version,
)

# 2.5.1 Convert the raw latents (tensor) into a dictionary that maps PID to torch tensor of motion latent
with open(common_paths.data_pid_list_txt, "r") as f:
    pid_list = [line.rstrip() for line in f.readlines()]

latents = torch.load(common_paths.raw_neutral_video_latent_path)

shape = {}
for pid, latent in zip(pid_list, latents):
    shape[pid] = latent

torch.save(shape, common_paths.neutral_video_latent_dict_path)

### 3. Create the gallery
# 3.1. Select the reference videos from the master CSV (filter, balance emotion/motion, etc.)
# cmd = f"PYTHONPATH=./ python tools/behavior/_03_1_select_reference_videos.py"
# os.system(cmd)
# Adhoc -> just copy
# cmd = f"mkdir -p {common_paths.gallery_csv.parent} && cp {common_paths.all_video_csv} {common_paths.gallery_csv}"
# os.system(cmd)
# 3.2. Generate transferred videos
# cmd = f"PYTHONPATH=./ python tools/behavior/_03_2_generate_transferred_videos.py"
# os.system(cmd)
# # 3.2. Create the gallery CSV
# cmd = f"PYTHONPATH=./ python tools/behavior/_03_3_create_gallery_csv.py"
# os.system(cmd)
# # 3.3. Combine the pth files for the selected reference videos
# cmd = f"PYTHONPATH=./ python tools/behavior/_03_4_combine_pth_files.py"
# os.system(cmd)