import cv2
import subprocess
import os
from pathlib import Path

video_paths_all_influencers = {
    # Phil Hellmuth
    "PhilHellmuth": [
        "/mnt/disk/video_data/influencers/All/cropped_highres/phil_interview_2_clean/phil_meeting_0/segment/talking/phil_meeting_0_shot_001_002_face0_spk0_seg000_talking.mp4",
        "/mnt/disk/video_data/influencers/All/cropped_highres/phil_interview_2_clean/phil_meeting_1/segment/talking/phil_meeting_1_shot_001_001_face0_spk1_seg000_talking.mp4",
    ],
    # Catherine McCord
    "CatherineMccord": [
        "/mnt/disk/video_data/influencers/All/cropped_highres/catherine_mccord_upscaled_talking/catherine_mccord_upscaled_talking_0.mp4",
        "/mnt/disk/video_data/influencers/All/cropped_highres/catherine_mccord_upscaled_talking/catherine_mccord_upscaled_talking_1.mp4",
    ],
    # Christi Lukasiak
    "ChristiLukasiak": [
        "/mnt/disk/video_data/influencers/All/cropped_highres/christi_lukasiak_upscaled_talking/christi_lukasiak_upscaled_talking4.mp4",
        "/mnt/disk/video_data/influencers/All/cropped_highres/christi_lukasiak_upscaled_talking/christi_lukasiak_upscaled_talking43.mp4",
    ],
    # Georgia Hassarati
    "GeorgiaHassarati": [
        "/mnt/disk/video_data/influencers/All/cropped_highres/georgia_hassarati_clean/talking/georgia_hassarati_talking_0.mp4",
        "/mnt/disk/video_data/influencers/All/cropped_highres/georgia_hassarati_clean/talking/georgia_hassarati_talking_1.mp4",
    ],
    # Isabel Timerman
    "IsabelTimerman": [
        "/mnt/disk/video_data/influencers/All/cropped_highres/isabel_timerman_clean/talking/isabel_timerman_talking_0.mp4",
        "/mnt/disk/video_data/influencers/All/cropped_highres/isabel_timerman_clean/talking/isabel_timerman_talking_1.mp4",
    ],
    # Jamie Hess
    "JamieHess": [
        "/mnt/disk/video_data/influencers/All/cropped_highres/jamie_hess_upscaled_talking/jamie_hess_upscaled_talking_0.mp4",
        "/mnt/disk/video_data/influencers/All/cropped_highres/jamie_hess_upscaled_talking/jamie_hess_upscaled_talking_1.mp4",
    ],
    # Jessica Weiss
    "JessicaWeiss": [
        "/mnt/disk/video_data/influencers/All/cropped_highres/jessica_weiss_upscaled_talking/jessica_weiss_upscaled_talking_0.mp4",
        "/mnt/disk/video_data/influencers/All/cropped_highres/jessica_weiss_upscaled_talking/jessica_weiss_upscaled_talking_1.mp4",
    ],
    # Chloe Ting
    "ChloeTing": [
        "/mnt/disk/video_data/influencers/All/cropped_highres/chloe_ting_clean_youtube_talking/talking/chloe_ting_talking_54.mp4",
        "/mnt/disk/video_data/influencers/All/cropped_highres/chloe_ting_clean_youtube_talking/talking/chloe_ting_talking_53.mp4",
    ],
}
chunk_length_sec = 4.0  # convert to seconds
save_root = "/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/ysuh/exps/float/influencer_reference_videos/"

for avatar_name, video_paths in video_paths_all_influencers.items():
    output_dir = Path(save_root) / Path(avatar_name)
    # Create output directory
    output_dir.mkdir(exist_ok=True, parents=True)

    for video_path in video_paths:
        # Get video properties
        cap = cv2.VideoCapture(video_path)

        # Check if video opened successfully
        if not cap.isOpened():
            print(f"Error: Could not open video file: {video_path}")
            print("Possible issues:")
            print("1. File doesn't exist")
            print("2. File is corrupted") 
            print("3. Unsupported codec/format")
            print("4. Permission issues")
            exit(1)

        video_len = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # number of frames
        fps = cap.get(cv2.CAP_PROP_FPS)

        # Debug info
        print(f"Video file: {video_path}")
        print(f"File exists: {os.path.exists(video_path)}")
        print(f"Video opened successfully: {cap.isOpened()}")
        print(f"Frame count: {video_len}")
        print(f"FPS: {fps}")

        cap.release()

        assert chunk_length_sec * 1000 % fps == 0, f"Chunk length {chunk_length_sec} seconds is not a multiple of FPS {fps}"

        # Calculate total video duration and number of chunks needed
        total_duration = video_len / fps
        # Only create full-length chunks (no partial chunks at the end)
        num_chunks = int(total_duration // chunk_length_sec)

        print(f"Video length: {video_len} frames, {total_duration:.2f} seconds")
        print(f"FPS: {fps}, Chunk length: {chunk_length_sec} seconds")
        print(f"Number of full chunks to create: {num_chunks}")
        
        # Show how much video will be unused
        used_duration = num_chunks * chunk_length_sec
        unused_duration = total_duration - used_duration
        if unused_duration > 0:
            print(f"  ⚠️  {unused_duration:.2f} seconds at the end will be skipped (partial chunk)")

        # Extract video chunks
        for chunk_idx in range(num_chunks):
            
            start_time = chunk_idx * chunk_length_sec
            output_filename = f"{Path(video_path).stem}_chunk_{chunk_idx:03d}.mp4"
            output_path = output_dir / output_filename
            
            # Use ffmpeg to extract the chunk
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start_time),  # Seek before input for faster processing
                "-i", video_path,
                "-t", str(chunk_length_sec),
                "-c:v", "libx264",
                "-crf", "0",
                "-preset", "veryfast",
                "-c:a", "aac",
                "-b:a", "48k",
                "-ar", "16000",
                "-ac", "1",
                "-avoid_negative_ts", "make_zero",  # Handle timing issues
                "-v", "info",    # More verbose output
                str(output_path)
            ]
            
            print(f"Creating chunk {chunk_idx + 1}/{num_chunks}: {output_filename}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                print(f"  ✓ Successfully created {output_filename}")
            else:
                print(f"  ✗ Failed to create {output_filename}")
                print(f"  Error: {result.stderr}")

        print("Chunk extraction complete!")

print("All video processing complete!")