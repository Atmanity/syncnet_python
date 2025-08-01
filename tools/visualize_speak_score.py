import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
import json
import subprocess
import random
import multiprocessing as mp
from functools import partial
from pathlib import Path
from matplotlib.backends.backend_agg import FigureCanvasAgg
import glob

def get_available_clips(root_dir):
    """Get all available (video_id, clip_idx) pairs"""
    clips = []
    video_dirs = [Path(p) for p in glob.glob(str(root_dir / "*")) if Path(p).is_dir()]
    
    for video_dir in video_dirs:
        video_id = video_dir.name
        scores_dir = video_dir / "scores"
        if scores_dir.exists():
            score_files = list(scores_dir.glob("*_scores.json"))
            for score_file in score_files:
                clip_idx = int(score_file.stem.split("_")[0])
                video_path = video_dir / f"{clip_idx:04d}.mp4"
                if video_path.exists():
                    clips.append((video_id, clip_idx))
    
    return clips

def process_single_clip(clip_info, root_dir):
    """Process a single clip to create visualization"""
    video_id, clip_idx = clip_info
    
    print(f"Processing video: {video_id}, clip: {clip_idx}")
    
    scores_dir = root_dir / video_id / "scores"
    video_path = root_dir / video_id / f"{clip_idx:04d}.mp4"
    output_video_path = f"speak_score_visualization/{video_id}_{clip_idx:04d}.mp4"
    os.makedirs(Path(output_video_path).parent, exist_ok=True)
    
    try:
        with open(scores_dir / f"{clip_idx:04d}_scores.json", "r") as f:
            speak_scores = json.load(f)
    except FileNotFoundError:
        print(f"Error: Score file not found for {video_id} clip {clip_idx}")
        return False

    # Create output directory for frames
    output_dir = f"speak_score_frames_{video_id}_{clip_idx:04d}"
    os.makedirs(output_dir, exist_ok=True)

    # Set up figure with consistent size
    fig, ax = plt.subplots(figsize=(5, 5))

    # Calculate axis limits to keep them consistent
    x_min, x_max = 0, 9
    y_min, y_max = -3, 3

    frames = []
    for frame_idx in range(len(speak_scores)):
        speak_score_window = speak_scores[frame_idx:frame_idx+10]
        
        # Clear the plot
        ax.clear()
        
        # Plot the window
        ax.plot(range(len(speak_score_window)), speak_score_window, 'b-', linewidth=2)
        
        # Set consistent axis limits
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        
        # Add red arrow to indicate current frame at x=0
        arrow_y = y_max - 0.1 * (y_max - y_min)  # Position arrow near top
        ax.annotate('Current Frame', 
                    xy=(0, speak_score_window[0] if len(speak_score_window) > 0 else 0), 
                    xytext=(0, arrow_y),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2),
                    ha='center', va='bottom', color='red', fontweight='bold')
        
        # Add labels and title
        ax.set_xlabel('Frame Offset')
        ax.set_ylabel('Speak Score')
        ax.set_title(f'Speak Score Window - Frame {frame_idx}')
        ax.grid(True, alpha=0.3)
        
        # Save frame
        frame_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")
        plt.savefig(frame_path, dpi=100, bbox_inches='tight')
        frames.append(frame_path)

    plt.close()

    # Create video from frames
    if frames:
        # Read first frame to get dimensions
        first_frame = cv2.imread(frames[0])
        height, width, layers = first_frame.shape
        
        # Define video codec and create VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(output_video_path, fourcc, 25.0, (width, height))  # 25 FPS
        
        # Add frames to video
        for frame_path in frames:
            frame = cv2.imread(frame_path)
            video.write(frame)
        
        # Release video writer
        video.release()
        cv2.destroyAllWindows()
        
        print(f"Video saved as: {output_video_path}")
        
        # Concatenate with original video using ffmpeg (preserves audio)
        if video_path.exists():
            print(f"Concatenating {video_id}_{clip_idx:04d} with original video (preserving audio)...")
            
            combined_video_path = f"speak_score_visualization/{video_id}_{clip_idx:04d}_combined.mp4"
            
            # Use ffmpeg to horizontally stack videos and preserve audio from original
            ffmpeg_cmd = [
                'ffmpeg',
                '-i', str(video_path),          # Input: original video (with audio)
                '-i', output_video_path,        # Input: visualization video (no audio)
                '-filter_complex', '[0:v]scale=512:512[v0];[1:v]scale=512:512[v1];[v0][v1]hstack=inputs=2[v]',  # Scale both to same size then stack
                '-map', '[v]',                  # Use stacked video
                '-map', '0:a',                  # Use audio from original video
                '-c:v', 'libx264',              # Video codec
                '-c:a', 'aac',                  # Audio codec
                '-r', '25',                     # Frame rate
                '-y',                           # Overwrite output file
                combined_video_path
            ]
            
            try:
                # Run ffmpeg command
                result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, check=True)
                print(f"Combined video with audio saved as: {combined_video_path}")
                
                # Clean up the intermediate plot-only video file
                os.remove(output_video_path)
                print(f"Cleaned up intermediate file: {output_video_path}")
                
            except subprocess.CalledProcessError as e:
                print(f"Error combining videos for {video_id}_{clip_idx:04d}: {e}")
                return False
            except FileNotFoundError:
                print("Error: ffmpeg not found. Please install ffmpeg to combine videos with audio.")
                return False
                
        else:
            print(f"Original video not found at: {video_path}")
            return False
        
        # Clean up frame images (optional)
        for frame_path in frames:
            os.remove(frame_path)
        os.rmdir(output_dir)
        print(f"Temporary frames cleaned up for {video_id}_{clip_idx:04d}")
        return True
    else:
        print(f"No frames to create video - speak_scores list is empty for {video_id}_{clip_idx:04d}")
        return False

# Main execution
if __name__ == "__main__":
    root_dir = Path("/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped/")
    n_clips = 50 # Number of clips to process in parallel
    
    # Get all available clips
    all_clips = get_available_clips(root_dir)
    print(f"Found {len(all_clips)} available clips")
    
    if len(all_clips) == 0:
        print("No clips found!")
        exit(1)
    
    # Randomly select n_clips
    selected_clips = random.sample(all_clips, min(n_clips, len(all_clips)))
    print(f"Randomly selected {len(selected_clips)} clips: {selected_clips}")
    
    # Create partial function with root_dir
    process_func = partial(process_single_clip, root_dir=root_dir)
    
    # Process clips in parallel
    with mp.Pool(processes=min(mp.cpu_count(), len(selected_clips))) as pool:
        results = pool.map(process_func, selected_clips)
    
    # Report results
    successful = sum(results)
    print(f"\nCompleted! {successful}/{len(selected_clips)} clips processed successfully.")