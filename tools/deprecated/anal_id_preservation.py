"""
Identity Preservation Analysis Pipeline v2

Full end-to-end pipeline for analyzing facial identity preservation in talking head generation:
1. Filter high-quality videos by PSNR threshold
2. Extract neutral pose frames per participant  
3. Generate latent representations for neutral poses
4. Analyze shape similarity against reference faces
5. Visualize similarity scores via web interface

OVERALL INPUT: 
- Video dataset with PSNR quality metrics
- Reference influencer images for comparison

OVERALL OUTPUT:
- Ranked similarity visualization showing how well each participant matches reference faces
- Web interface displaying reference vs. ranked participant frames with cosine similarity scores
"""

from tools.deprecated.behavior import (
    _01_filter_psnr_and_list as step1,
    # _02_save_head_pose_to_csv as step2,
    _03_extract_neutral_latents as step3,
    # _04_analyze_shape_similarity as step4,
    # _05_visualize_similarity_scores as step5,
    # _06_prepare_generation_assets as step6,
    _06_prepare_generation_assets_v2 as step6,
    _07_save_original_video_timestamp as step7,
)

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

    # ==================== STEP 2: NEUTRAL POSE EXTRACTION ====================
    print("\nStep 2: Run 02_save_head_pose_to_csv.py externally to generate neutral_pose_per_participant.csv")
    """
    INPUT: High-quality video list from Step 1
           File: data/behavior_analysis/Seamless_v2_listening_self_reconstruction_over_30dB.txt
           Content: List of video paths that passed PSNR quality threshold
    
    PROCESSING: For each video in the list:
    - Load video frames and analyze head pose using MediaPipe
    - Find frame with head pose closest to neutral/frontal (minimal rotation)
    - Extract and save that frame as participant's neutral pose image
    
    INTERMEDIATE FILES:
    - Creates neutral pose image directory (if not exists)
    - Saves one neutral pose frame per participant as PNG image (NEUTRAL_POSE_FRAMES_DIR)
    - Generates head pose analysis data for frame selection
    
    OUTPUT: CSV file mapping participant IDs to their neutral pose image paths
    File: data/behavior_analysis/Seamless_v2_listening_neutral_pose_per_participant.csv
    Format: participant_id,video_path,frame_index,yaw,pitch,roll,expr_score,score,image_path
    Example rows:
    - P0002, ..., /data/behavior_analysis/Seamless_v2_listening_neutral_frames/P0002.png
    - P0003, ..., /data/behavior_analysis/Seamless_v2_listening_neutral_frames/P0003.png
    
    NOTE: This step runs externally and must be executed manually before proceeding
          Run: python tools/behavior/_02_save_head_pose_to_csv.py
    """
    # step2.main(is_seamless=True) # If Seamless dataset is used
    # step2.main(is_seamless=False)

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

    # ==================== STEP 4: SIMILARITY ANALYSIS ====================
    print("\nStep 4: Analyzing shape similarity...")
    """
    INPUT: 
    - Neutral pose latents from Step 3: data/behavior_analysis/Seamless_v2_listening_neutral_frames/latents_LIA_v4/
      Files: "P0002.pth", "P0003.pth", ... (participant latent vectors)
    - Reference influencer images: data/behavior_control/influencer_v1/ref_image/
      Example: "PhilHellmuth/" directory with reference images
    - Neutral pose CSV: data/behavior_analysis/Seamless_v2_listening_neutral_pose_per_participant.csv
      Maps participant_id → original neutral pose image path
    
    PROCESSING: 
    - Load all participant latent vectors from .pth files
    - Encode reference influencer images to latent vectors using LIA model
    - Compute cosine similarity between reference and each participant latent
    - Rank all participants by similarity score (highest to lowest)
    - Sample ~20 diverse participants across the similarity spectrum
    - Copy participant images and reference image to output directory
    
    INTERMEDIATE FILES:
    - Creates similarity directory per avatar
    
    OUTPUT: Ranked similarity image files with scores embedded in filenames
    Full path: data/behavior_analysis/Seamless_v2_listening_neutral_frames/similarity_LIA_v4/{avatar_name}/
    Files created:
    - "PhilHellmuth.png" (reference image for comparison)
    - "00_P0394_0.6259.png" (rank 0, participant P0394, similarity: 0.6259)
    - "01_P0002_0.4747.png" (rank 1, participant P0002, similarity: 0.4747) 
    - "02_P0003_0.3893.png", ... (decreasing similarity)
    """
    # step4.analyze_similarity()

    # ==================== STEP 5: WEB VISUALIZATION ====================
    """
    INPUT: Ranked similarity images from Step 4
    Path: data/behavior_analysis/Seamless_v2_listening_neutral_frames/similarity_LIA_v4/{avatar_name}/
    Files:
    - "PhilHellmuth.png" (reference image for comparison)
    - "00_P0394_0.6259.png" (rank 0, participant P0394, similarity: 0.6259)
    - "01_P0002_0.4747.png" (rank 1, participant P0002, similarity: 0.4747) 
    - "02_P0003_0.3893.png", ... (decreasing similarity)

    PROCESSING: Launch Flask web server to display interactive similarity visualization
    - Parse similarity scores from filenames (e.g., "00_P0394_0.6259.png" → score: 0.6259)
    - Load reference image and ranked participant frames
    - Render HTML template with image grid and score visualization
    - Serve images through Flask static file serving
    """
    print("Step 5: Visualizing similarity scores...")
    print("Run the following command to start the web server:")
    print("PYTHONPATH=./ python tools/behavior/_05_visualize_similarity_scores.py")

    # ==================== STEP 6: GENERATE VIDEO ====================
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
    for avatar_name in [
        "PhilHellmuth",
        "JamieHess",
        "ChristiLukasiak",
        "JessicaWeiss",
        "GeorgiaHassarati",
        "IsabelTimerman",
        "CatherineMccord",
    ]:
        step6.prepare_generation_assets(avatar_name)
    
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