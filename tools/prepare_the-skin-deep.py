from pathlib import Path
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor
import h5py
from tqdm import tqdm
import numpy as np
import os

def save_preprocessed_data_hdf5(
    root_dir: str,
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

    # Index all image paths to create mapping
    img_paths = []
    for video_dir in sorted(Path(root_dir).iterdir()):
        if video_dir.is_dir() and video_dir.name.startswith("video"):
            for listener_dir in sorted(video_dir.iterdir()):
                if listener_dir.is_dir() and listener_dir.name.startswith("listener"):
                    for img_path in sorted(listener_dir.glob('*.jpg')):
                        img_paths.append(img_path)

    imgpath_to_idx = {img_path: idx for idx, img_path in enumerate(img_paths)}
    print(f"Indexed {len(img_paths)} image paths")

    assert len(img_paths) == r_s_all.shape[0], f"Number of image paths {len(img_paths)} does not match number of latents {r_s_all.shape[0]}"

    wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("checkpoints/wav2vec2-base-960h/", local_files_only=True)

    # Get all video and listener directories
    video_listener_pairs = []
    for video_dir in sorted(Path(root_dir).iterdir()):
        if video_dir.is_dir() and video_dir.name.startswith("video"):
            for listener_dir in sorted(video_dir.iterdir()):
                if listener_dir.is_dir() and listener_dir.name.startswith("listener"):
                    video_listener_pairs.append((video_dir, listener_dir))

    with h5py.File(hdf5_path, 'w') as f:
        # Create groups for different data types
        r_s_group = f.create_group('r_s')
        audio_group = f.create_group('audio')
        metadata_group = f.create_group('metadata')

        print(f"Processing {len(video_listener_pairs)} video-listener pairs...")

        for video_dir, listener_dir in tqdm(video_listener_pairs):
            print(f"Processing {video_dir.name}/{listener_dir.name}")

            # Look for audio file in the listener directory or video directory
            audio_path = video_dir.parent.parent / "audios" / video_dir.name / f'{listener_dir.name}.wav'
            if not os.path.isfile(audio_path):
                print(f"Warning: No audio file found for {video_dir.name}/{listener_dir.name}, skipping...")
                continue

            try:
                audio, _ = torchaudio.load(audio_path)
                # Normalize before extracting audio segment
                audio = wav2vec_preprocessor(audio, sampling_rate=audio_sample_rate, return_tensors='pt').input_values[0]
            except Exception as e:
                print(f"Error loading audio for {video_dir.name}/{listener_dir.name}: {e}, skipping...")
                continue

            frame_list = sorted(listener_dir.glob('*.jpg'))
            num_frame = len(frame_list)

            try:
                video_rs = torch.stack([r_s_all[imgpath_to_idx[img_path]] for img_path in frame_list])
            except KeyError as e:
                print(f"Error: Frame not found in latents for {video_dir.name}/{listener_dir.name}: {e}")
                continue

            sample_id = f"{video_dir.name}/{listener_dir.name}"

            # Use the entire audio for the video
            # Calculate expected audio length based on number of frames
            expected_audio_length = int((num_frame / fps) * audio_sample_rate)

            if expected_audio_length > audio.shape[1]:
                print(f"Warning: Audio too short for {video_dir.name}/{listener_dir.name} (expected {expected_audio_length}, got {audio.shape[1]}), using available audio...")
                audio_chunk = audio
            else:
                audio_chunk = audio[:, :expected_audio_length]

            num_chunks = num_frame // window_size
            for i in range(num_chunks):
                if int((i + 1) * window_size * audio_sample_rate / fps) > audio_chunk.shape[1]:
                    print(f"Warning: Audio too short for {video_dir.name}/{listener_dir.name} (expected {int((i + 1) * window_size * audio_sample_rate / fps)}, got {audio.shape[1]}), using available audio...")
                    continue

                chunk_id = f"{sample_id}/chunk_{i:03d}"
                chunk_rs = video_rs[i * window_size : (i + 1) * window_size]
                print(f"Chunk {chunk_id} has shape {chunk_rs.shape}")
                r_s_group.create_dataset(
                    chunk_id,
                    data=chunk_rs.cpu().numpy().astype(np.float16),
                    compression='gzip',
                    compression_opts=6
                )
                audio_group.create_dataset(
                    chunk_id,
                    data=audio_chunk[:, int(i * window_size * audio_sample_rate / fps) : int((i + 1) * window_size * audio_sample_rate / fps)].cpu().numpy().astype(np.float16),
                    compression='gzip',
                    compression_opts=6
                )
                meta_group = metadata_group.create_group(chunk_id)
                meta_group.attrs.update({
                    'num_frame': window_size,
                    'video_id': video_dir.name,
                    'listener_id': listener_dir.name,
                    'audio_path': str(audio_path)
                })

    print(f"Successfully processed data!")
    print(f"Saved to: {hdf5_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Create HDF5 file from The Skin Deep dataset and pre-saved latents')
    parser.add_argument('--root_dir', type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/the_skip_deep/frames",
                        help='Root directory of the dataset')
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
        r_s_path=args.r_s_path,
        hdf5_path=args.h5_path,
        fps=args.fps,
        audio_sample_rate=args.audio_sample_rate,
        window_size=args.window_size,
    )
