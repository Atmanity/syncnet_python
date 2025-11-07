from pathlib import Path
import torch
import torchaudio
import tempfile
import subprocess
from transformers import Wav2Vec2FeatureExtractor
import h5py
from tqdm import tqdm
import numpy as np
import os
import cv2
from loguru import logger
import signal
import sys
from multiprocessing import Pool, cpu_count
import pickle
import hashlib
import zarr

def load_audio_from_mp4(path):
    try:
        waveform, sr = torchaudio.load(str(path))
    except:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            subprocess.run(["ffmpeg", "-y", "-i", path, "-vn", tmp.name], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            waveform, sr = torchaudio.load(tmp.name)
    return waveform, sr


def get_frame_count(video_path):
    """Helper function for parallel processing"""
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return (video_path, frame_count)
    else:
        return (video_path, None)


def build_frame_mapping_parallel(video_paths, num_workers=None):
    """Build frame mapping using multiprocessing for speed"""
    if num_workers is None:
        num_workers = min(cpu_count(), 32)  # Cap at 32 to avoid too many processes
    
    frame_to_latent_idx = {}
    global_frame_idx = 0
    
    print(f"Processing {len(video_paths)} videos with {num_workers} workers...")
    
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(get_frame_count, video_paths, chunksize=100),
            total=len(video_paths),
            desc="Indexing video frames"
        ))
    
    # Build mapping from results
    for video_path, frame_count in results:
        if frame_count is not None:
            for frame_idx in range(frame_count):
                frame_to_latent_idx[(video_path, frame_idx)] = global_frame_idx
                global_frame_idx += 1
        else:
            print(f"Warning: Could not open video: {video_path}")
    
    print(f"Indexed {global_frame_idx} total frames from {len(video_paths)} videos")
    return frame_to_latent_idx, global_frame_idx


def get_cache_path(video_list_file):
    """Generate cache file path based on video list file"""
    base_path = Path(video_list_file)
    cache_dir = base_path.parent / ".cache"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / f"{base_path.stem}_frame_mapping.pkl"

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
    if r_s_path.endswith(".pth"):
        r_s_all = torch.load(r_s_path)
    elif r_s_path.endswith(".zarr"):
        r_s_all = zarr.open(r_s_path, mode='r')
    else:
        raise ValueError(f"Invalid latents path: {r_s_path}")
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

    # Try to load cached frame mapping
    cache_file = get_cache_path(video_list_file)
    
    if cache_file.exists():
        print(f"Loading cached frame mapping from {cache_file}")
        try:
            with open(cache_file, 'rb') as f:
                frame_to_latent_idx, global_frame_idx = pickle.load(f)
            print(f"✅ Loaded cached mapping with {global_frame_idx} total frames")
        except Exception as e:
            print(f"Warning: Failed to load cache ({e}), rebuilding...")
            frame_to_latent_idx, global_frame_idx = build_frame_mapping_parallel(video_paths)
            # Save to cache
            with open(cache_file, 'wb') as f:
                pickle.dump((frame_to_latent_idx, global_frame_idx), f)
            print(f"💾 Saved frame mapping cache to {cache_file}")
    else:
        print("No cache found, building frame mapping with parallel processing...")
        frame_to_latent_idx, global_frame_idx = build_frame_mapping_parallel(video_paths)
        # Save to cache
        with open(cache_file, 'wb') as f:
            pickle.dump((frame_to_latent_idx, global_frame_idx), f)
        print(f"💾 Saved frame mapping cache to {cache_file}")

    assert global_frame_idx == r_s_all.shape[0], f"Number of frames {global_frame_idx} does not match number of latents {r_s_all.shape[0]}"

    wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("checkpoints/wav2vec2-base-960h/", local_files_only=True)

    # Use 'a' (append) mode if file exists, 'w' if new
    file_mode = 'a' if os.path.exists(hdf5_path) else 'w'
    print(f"Opening HDF5 file in '{file_mode}' mode: {hdf5_path}")

    # Setup graceful shutdown handler
    hdf5_file_handle = None
    shutdown_requested = False
    
    def signal_handler(signum, frame):
        nonlocal shutdown_requested
        print("\n⚠️  Shutdown signal received. Finishing current video and closing file safely...")
        shutdown_requested = True
    
    signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # kill command

    with h5py.File(hdf5_path, file_mode) as f:
        hdf5_file_handle = f
        # Create groups for different data types (if they don't exist)
        r_s_group = f.require_group('r_s')
        audio_group = f.require_group('audio')
        metadata_group = f.require_group('metadata')

        # Get list of already processed videos
        existing_videos = set(r_s_group.keys())
        print(f"Found {len(existing_videos)} already processed videos")

        print(f"Processing {len(video_paths)} videos...")

        def get_videoid(video_path):
            if "RAVDESS" in str(video_path.resolve()):
                video_id = video_path.parent.name + "_" + video_path.parts[-1].split(".")[0]
            else:
                video_id = Path(video_path).stem
            return video_id

        for video_path in tqdm(video_paths):
            # Check if shutdown was requested
            if shutdown_requested:
                print("\n✅ Gracefully stopping. Already processed data has been saved.")
                print(f"📊 Processed {len(existing_videos)} videos before shutdown.")
                break

            video_id = get_videoid(video_path)
            
            # Skip if already processed
            if video_id in existing_videos:
                print(f"Skipping already processed video: {video_id}")
                continue
                
            print(f"video_id: {video_id}")

            try:
                # wav_path = str(video_path).replace(".mp4", ".wav")
                wav_path = str(video_path).replace(".mp4", "_speak.wav")
                if os.path.exists(wav_path):
                    audio, original_sr = torchaudio.load(str(wav_path))
                    logger.info(f"extracted audio from {wav_path}")
                else:
                    # Extract audio directly from video file
                    audio, original_sr = load_audio_from_mp4(str(video_path))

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
                # Use slicing for efficiency (works for both torch and zarr)
                start_idx = frame_to_latent_idx[(video_path, 0)]
                end_idx = frame_to_latent_idx[(video_path, frame_count - 1)] + 1
                
                # Verify contiguity (frames should be consecutive)
                expected_size = end_idx - start_idx
                if expected_size != frame_count:
                    raise ValueError(f"Frame indices not contiguous for {video_path}: expected {frame_count} frames, got range of {expected_size}")
                
                video_rs = r_s_all[start_idx:end_idx]
                
                # Convert to torch tensor if it's a numpy array (from zarr)
                if isinstance(video_rs, np.ndarray):
                    video_rs = torch.from_numpy(video_rs)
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

                if video_id not in metadata_group:
                    video_group_meta = metadata_group.create_group(video_id)
                else:
                    video_group_meta = metadata_group[video_id]

                chunk_meta_group = video_group_meta.create_group(chunk_name)
                chunk_meta_group.attrs.update({
                    'num_frame': window_size,
                    'video_id': video_id,
                    'audio_path': str(video_path)
                })
            
            # Flush to disk after each video (ensures data is saved)
            f.flush()
            existing_videos.add(video_id)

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
