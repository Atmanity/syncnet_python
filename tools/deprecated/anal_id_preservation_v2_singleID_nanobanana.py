from tools.deprecated.behavior import (
    _01_filter_psnr_and_list as step1,
    _02_2_convert_to_neutral_nanobanana as step2,
    _03_extract_neutral_latents as step3,
    _06_prepare_generation_assets_v2 as step6,
    _07_save_original_video_timestamp as step7,
    _08_add_emotion_to_pose_csv as step8,
    _08_1_visualize_emotion_results as step8_1,
)
from tools.deprecated.behavior.common_paths import neutral_pose_frames_dir as NEUTRAL_POSE_FRAMES_DIR
import tools.deprecated.behavior.common_paths as common_paths

if __name__ == "__main__":
    # ==================== STEP 1: VIDEO QUALITY FILTERING ====================
    print("Step 1: Filtering videos by PSNR...")
    """
    INPUT: PSNR quality metrics CSV file for all videos in dataset
           File: data/self-reconstruction_psnr/Seamless_v2_listening_visual_quality.csv
           Columns: video_path, psnr_score, other_quality_metrics
    
    PROCESSING: Filter videos above 30dB PSNR threshold for good visual quality
    - Read PSNR CSV and filter rows where psnr_score >= 30.0
    - Extract video paths from filtered rows
    - Write filtered video paths to output text file
    
    OUTPUT: Text file list of high-quality video paths
    File: data/behavior_analysis/Seamless_v2_listening_self_reconstruction_over_30dB.txt
    Format: One video path per line
    Example content:
    - /data/Seamless/v3/video1.mp4
    - /data/Seamless/v3/video2.mp4
    """
    # step1.filter_videos_by_psnr(out_file=VIDEO_LIST_FILE.as_posix())

    # ==================== STEP 2: DETECT AND CROP NEUTRAL POSE FRAMES ====================
    print("\nStep 2: Detecting and cropping neutral pose frames...")
    # step2.convert_to_neutral_nanobanana()
    # Run `conda activate FLOAT_detect` before running the following command
    cmd = f"""
    python tools/detect_and_crop.py \
    --gpu_ids 1 2 \
    --image_dir {NEUTRAL_POSE_FRAMES_DIR}/nanobanana \
    --output_dir {NEUTRAL_POSE_FRAMES_DIR}/nanobanana_cropped
    """
    print(cmd)
    # os.system(cmd)

    # ==================== STEP 3: LATENT REPRESENTATION ====================
    print("\nStep 3: Extracting neutral pose latents...")
    """
    INPUT: Neutral pose CSV from Step 2 (participant_id → image_path mappings)
           Example: data/behavior_analysis/Seamless_v2_listening_neutral_pose_per_participant.csv
    
    PROCESSING: Use LIA model to encode neutral pose images into latent shape vectors
    
    OUTPUT: Directory of .pth files containing latent representations
            Path: data/behavior_analysis/Seamless_v2_listening_neutral_frames/
            Files: "P0002.pth", "P0003.pth", ... (one per participant)
            Content: Each .pth contains r_s shape tensor for that participant's neutral pose
    """
    # step3.extract_neutral_latents()

    # ==================== STEP 6: Prepare behavior gallery ====================
    print("\nStep 6: Generating video...")
    """
    INPUT: Ranked similarity results from Step 4
    Path: data/behavior_analysis/Seamless_v2_listening_neutral_frames/similarity_LIA_v4/PhilHellmuth/
    Files:
    - "PhilHellmuth.png" (reference image)
    - "00_P0394_0.6259.png", "01_P0002_0.4747.png", ... (ranked participant images with similarity scores)
    
    PROCESSING:
    - Extract participant IDs from ranked similarity results
    - Find reference videos for each participant
    - Prepare generation assets (latent vectors, motion data)
    - Create combined behavior reference from top ranked participants
    
    OUTPUT: Generation assets directory with prepared data
    Path: data/behavior_analysis/Seamless_v2_listening_neutral_frames/generation_assets_LIA_v4/{avatar_name}/
    Files:
    - "ref_vid_list.txt" (list of reference video paths)
    - "behavior_ref.pth" (combined behavior latent from reference videos)
      - keys: alpha_mean_list, alpha_std_list, speed_mean_list, speed_std_list, r_s_refvid_0
      - values:
        - alpha_mean_list: (num_ref, 20) - mean alpha values
        - alpha_std_list: (num_ref, 20) - std alpha values
        - speed_mean_list: (num_ref, 20) - mean alpha speeds
        - speed_std_list: (num_ref, 20) - std alpha speeds
        - r_s_refvid_0: (num_ref, 512) - motion latent vectors for the neutral pose and expression frame of the corresponding reference video
    """
    avatar_name_list = ["P0002", "P0003", "P0004", "P0005", "P0006"]
    step6.prepare_generation_assets_singleID(avatar_name_list)
    # step6.prepare_generation_assets(avatar_name)
    
    # ==================== STEP 7: SAVE ORIGINAL VIDEO TIMESTAMP ====================
    print("\nStep 7: Saving original video timestamp...")
    """
    INPUT: Generation assets directory from Step 6
    Path example: data/behavior_analysis/Seamless_v3_listening_top3_similarity/generation_assets_LIA_v4/{avatar_name}/
    Files:
    - "ref_vid_list.txt" (list of reference video paths)
    - "behavior_ref.pth" (combined behavior latent from reference videos)
    """
    step7.save_original_video_timestamp()

    # ==================== STEP 8: ADD EMOTION TO POSE CSV ====================
    print("\nStep 8: Adding emotion to pose CSV...")
    # step8.add_emotion_to_pose_csv()
    # step8.merge_emotion_parts(common_paths.all_frames_pose_csv_with_emotion)

    # ==================== STEP 8-1: VISUALIZE EMOTION RESULTS ====================
    # print("\nStep 8-1: Visualizing emotion results...")
    # Run `PYTHONPATH=./ python tools/behavior/_08_1_visualize_emotion_results.py --port 5001` to visualize emotion results

    # ==================== STEP 9: FILTER BY EMOTION BALANCED GALLERY ====================
    print("\nStep 9: Filtering by emotion balanced gallery...")
    print(f"Run `PYTHONPATH=./ python tools/behavior/_09_emotion_balanced_gallery.py` to filter by emotion balanced gallery")

    # Visualize the emotion balanced gallery
    print("\nStep 9-1: Visualizing emotion balanced gallery...")
    print(f"Run `PYTHONPATH=./ python tools/behavior/_09_1_visualize_emotion_balanced_gallery.py` to visualize emotion balanced gallery")

    # Prepare generation assets from gallery csv
    step6.prepare_generation_assets_Seamless_v3_from_gallery_csv(common_paths.gallery_csv)

    # ==================== STEP 10: GENERATE VIDEO ====================
    print("\nStep 10: Generating video...")
    print("cd to /home/ysuh/code/e2e_pipeline/avatar_service/audio-to-avatar/")
    avatar_name = "P0066"
    cmd = f"""
    uv run python tests/offline_inference_v2.py {avatar_name} {common_paths.generation_assets_dir / "behavior_ref.pth"} {common_paths.gallery_assets_dir / "results"}
    """
    print("Run `uv run python tests/offline_inference_v2.py` to generate video")