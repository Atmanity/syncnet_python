from pathlib import Path
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor
import h5py
from tqdm import tqdm
import numpy as np
import os
import cv2
import json

def save_preprocessed_data_hdf5(
    root_dir: str,
    video_list_file: str,
    r_s_path: str,
    hdf5_path: str,
    fps: int = 25,
    audio_sample_rate: int = 16000,
    window_size: int = 60,
):
    """
    Save all preprocessed data to a single HDF5 file with half precision and compression
    """
    # Load the precomputed latents
    r_s_all = torch.load(r_s_path)
    print(f"Loaded latents with shape: {r_s_all.shape}")

    # Read video paths from text file and create frame mapping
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

    # Create mapping from (video_path, frame_index) to global latent index
    frame_to_latent_idx = {}
    global_frame_idx = 0
    
    for video_path in video_paths:
        # Get video frame count
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            
            # Map each frame to its global latent index
            for frame_idx in range(frame_count):
                frame_to_latent_idx[(video_path, frame_idx)] = global_frame_idx
                global_frame_idx += 1
        else:
            print(f"Warning: Could not open video: {video_path}")

    print(f"Indexed {global_frame_idx} total frames from {len(video_paths)} videos")

    assert global_frame_idx == r_s_all.shape[0], f"Number of frames {global_frame_idx} does not match number of latents {r_s_all.shape[0]}"

    wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("checkpoints/wav2vec2-base-960h/", local_files_only=True)

    with h5py.File(hdf5_path, 'w') as f:
        # Create groups for different data types
        r_s_group = f.create_group('r_s')
        audio_group = f.create_group('audio')
        metadata_group = f.create_group('metadata')
        scores_group = f.create_group('scores')

        print(f"Processing {len(video_paths)} videos...")

        def get_scores(video_path):
            clip_idx = video_path.parts[-1].split(".")[0]
            scores_path = video_path.parent / "scores" / f"{clip_idx}_scores.json"
            if not scores_path.exists():
                print(f"Warning: Scores file not found: {scores_path}")
                return None
            with open(scores_path, "r") as f:
                scores = json.load(f) # list of scores
            return scores
        
        def get_videoid(video_path):
            # video_id = video_path.parts[-1].split(".")[0]
            video_id = video_path.parent.name + "_" + video_path.parts[-1].split(".")[0]
            return video_id
        
        for video_path in tqdm(video_paths):
            
            video_id = get_videoid(video_path)
            clip_idx = video_path.parts[-1].split(".")[0]
            scores = get_scores(video_path)
            print(f"video_id: {video_id}, scores: {scores}")

            try:
                # Extract audio directly from video file
                audio, original_sr = torchaudio.load(str(video_path))
                
                # Resample to target sample rate if needed
                if original_sr != audio_sample_rate:
                    resampler = torchaudio.transforms.Resample(orig_freq=original_sr, new_freq=audio_sample_rate)
                    audio = resampler(audio)
                
                # Convert to mono if stereo
                if audio.shape[0] > 1:
                    audio = torch.mean(audio, dim=0, keepdim=True)
                
                # Normalize before extracting audio segment
                audio = wav2vec_preprocessor(audio, sampling_rate=audio_sample_rate, return_tensors='pt').input_values[0]
            except Exception as e:
                print(f"Error extracting audio from {video_path}: {e}, skipping...")
                continue

            # Get frame count for this video
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"Warning: Could not open video: {video_path}")
                continue
                
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            try:
                # Collect latents for all frames in this video
                video_rs_list = []
                for frame_idx in range(frame_count):
                    latent_idx = frame_to_latent_idx[(video_path, frame_idx)]
                    video_rs_list.append(r_s_all[latent_idx])
                
                video_rs = torch.stack(video_rs_list)
            except KeyError as e:
                print(f"Error: Frame not found in latents for {video_path}: {e}")
                continue

            # Use the entire audio for the video
            # Calculate expected audio length based on number of frames
            expected_audio_length = int((frame_count / fps) * audio_sample_rate)

            if expected_audio_length > audio.shape[1]:
                print(f"Warning: Audio too short for {video_path} (expected {expected_audio_length}, got {audio.shape[1]}), using available audio...")
                audio_chunk = audio
            else:
                audio_chunk = audio[:, :expected_audio_length]

            num_chunks = frame_count // window_size
            for i in range(num_chunks):
                if int((i + 1) * window_size * audio_sample_rate / fps) > audio_chunk.shape[1]:
                    print(f"Warning: Audio too short for {video_path} (expected {int((i + 1) * window_size * audio_sample_rate / fps)}, got {audio.shape[1]}), using available audio...")
                    continue

                chunk_name = f"chunk_{i:03d}"
                chunk_rs = video_rs[i * window_size : (i + 1) * window_size]
                print(f"Chunk {video_id}/{chunk_name} has shape {chunk_rs.shape}")
                
                if video_id not in r_s_group:
                    video_group_rs = r_s_group.create_group(video_id)
                else:
                    video_group_rs = r_s_group[video_id]
                
                video_group_rs.create_dataset(
                    chunk_name,
                    data=chunk_rs.cpu().numpy().astype(np.float16),
                    compression='gzip',
                    compression_opts=6
                )
                
                if video_id not in audio_group:
                    video_group_audio = audio_group.create_group(video_id)
                else:
                    video_group_audio = audio_group[video_id]
                
                video_group_audio.create_dataset(
                    chunk_name,
                    data=audio_chunk[:, int(i * window_size * audio_sample_rate / fps) : int((i + 1) * window_size * audio_sample_rate / fps)].cpu().numpy().astype(np.float16),
                    compression='gzip',
                    compression_opts=6
                )

                if scores is not None:
                    if len(scores[i * window_size : (i + 1) * window_size]) != window_size:
                        print(f"Warning: Scores too short for {video_path} (expected {window_size}, got {len(scores[i * window_size : (i + 1) * window_size])}), using available scores...")
                        continue
                
                if video_id not in scores_group:
                    video_group_scores = scores_group.create_group(video_id)
                else:
                    video_group_scores = scores_group[video_id]
                
                video_group_scores.create_dataset(
                    chunk_name,
                    data=scores[i * window_size : (i + 1) * window_size],
                    compression='gzip',
                    compression_opts=6
                )
                
                if video_id not in metadata_group:
                    video_group_meta = metadata_group.create_group(video_id)
                else:
                    video_group_meta = metadata_group[video_id]
                
                chunk_meta_group = video_group_meta.create_group(chunk_name)
                chunk_meta_group.attrs.update({
                    'num_frame': window_size,
                    'video_id': video_id,
                    'audio_path': str(video_path),
                    'score_path': str(video_path.parent / "scores" / f"{clip_idx}_scores.json")
                })

    print(f"Successfully processed data!")
    print(f"Saved to: {hdf5_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Create HDF5 file from video dataset and pre-saved latents')
    parser.add_argument('--root_dir', type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/the_skip_deep/frames",
                        help='Root directory of the dataset')
    parser.add_argument('--video_list_file', type=str, default="video_list.txt",
                        help='Text file containing relative paths to video files')
    parser.add_argument('--r_s_path', type=str, default="the-skin-deep_latents.pth",
                        help='Path to precomputed latents file')
    parser.add_argument('--h5_path', type=str, default="the-skin-deep_preprocessed.h5",
                        help='Output HDF5 file path')
    parser.add_argument('--fps', type=int, default=25,
                        help='Frames per second')
    parser.add_argument('--audio_sample_rate', type=int, default=16000,
                        help='Audio sample rate')
    parser.add_argument('--window_size', type=int, default=60,
                        help='Window size in frames')

    args = parser.parse_args()

    save_preprocessed_data_hdf5(
        root_dir=args.root_dir,
        video_list_file=args.video_list_file,
        r_s_path=args.r_s_path,
        hdf5_path=args.h5_path,
        fps=args.fps,
        audio_sample_rate=args.audio_sample_rate,
        window_size=args.window_size,
    )