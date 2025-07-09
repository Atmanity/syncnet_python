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
):
    """
    Save all preprocessed data to a single HDF5 file with half precision and compression
    """
    # Load the precomputed latents
    r_s_all = torch.load(r_s_path)
    print(f"Loaded latents with shape: {r_s_all.shape}")

    # Index all image paths to create mapping
    video_dirs = []
    img_paths = []
    for video_dir in sorted(Path(root_dir).iterdir()):
        if video_dir.is_dir():
            video_dirs.append(video_dir)
            for img_path in sorted(video_dir.glob('*.jpg')):
                img_paths.append(img_path)
    
    imgpath_to_idx = {img_path: idx for idx, img_path in enumerate(img_paths)}
    print(f"Indexed {len(img_paths)} image paths")

    assert len(img_paths) == r_s_all.shape[0], f"Number of image paths {len(img_paths)} does not match number of latents {r_s_all.shape[0]}"

    wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("checkpoints/wav2vec2-base-960h/", local_files_only=True)

    with h5py.File(hdf5_path, 'w') as f:
        # Create groups for different data types
        r_s_group = f.create_group('r_s')
        audio_group = f.create_group('audio')
        metadata_group = f.create_group('metadata')

        print(f"Processing {len(video_dirs)} video directories...")
        
        for video_dir in tqdm(video_dirs):
            print(f"Processing {video_dir}")
            
            # Look for audio file - try common locations and extensions
            audio_path = video_dir.parent.parent / "audios" / f'{video_dir.name}.wav'
            if not os.path.isfile(audio_path):
                print(f"Warning: No audio file found for {video_dir}, skipping...")
                continue
            
            try:
                audio, _ = torchaudio.load(audio_path)
                # Normalize before extracting audio segment
                audio = wav2vec_preprocessor(audio, sampling_rate=audio_sample_rate, return_tensors='pt').input_values[0]
            except Exception as e:
                print(f"Error loading audio for {video_dir}: {e}, skipping...")
                continue

            frame_list = sorted(video_dir.glob('*.jpg'))
            num_frame = len(frame_list)
            
            try:
                video_rs = torch.stack([r_s_all[imgpath_to_idx[img_path]] for img_path in frame_list])
            except KeyError as e:
                print(f"Error: Frame not found in latents for {video_dir}: {e}")
                continue
                
            sample_id = video_dir.name

            # Use the entire audio for the video
            # Calculate expected audio length based on number of frames
            expected_audio_length = int((num_frame / fps) * audio_sample_rate)
            
            if expected_audio_length > audio.shape[1]:
                print(f"Warning: Audio too short for {video_dir} (expected {expected_audio_length}, got {audio.shape[1]}), using available audio...")
                audio_chunk = audio
            else:
                audio_chunk = audio[:, :expected_audio_length]

            r_s_group.create_dataset(
                sample_id,
                data=video_rs.cpu().numpy().astype(np.float16),
                compression='gzip',
                compression_opts=6
            )
            audio_group.create_dataset(
                sample_id,
                data=audio_chunk.cpu().numpy().astype(np.float16),
                compression='gzip',
                compression_opts=6
            )

            meta_group = metadata_group.create_group(video_dir.name)
            meta_group.attrs.update({
                'num_frame': num_frame,
                'video_id': video_dir.name,
                'audio_path': str(audio_path) if audio_path else ''
            })

    print(f"Successfully processed data!")
    print(f"Saved to: {hdf5_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create HDF5 file from Hallo3 dataset and pre-saved latents')
    parser.add_argument('--root_dir', type=str, default="/mnt/wwn-0x5002538f34a0a7de/data/hallo3/cropped_frames", 
                        help='Root directory of the dataset')
    parser.add_argument('--r_s_path', type=str, default="hallo3_latents.pth", 
                        help='Path to precomputed latents file')
    parser.add_argument('--h5_path', type=str, default="hallo3_preprocessed.h5", 
                        help='Output HDF5 file path')
    parser.add_argument('--fps', type=int, default=25, 
                        help='Frames per second')
    parser.add_argument('--audio_sample_rate', type=int, default=16000, 
                        help='Audio sample rate')
    
    args = parser.parse_args()

    save_preprocessed_data_hdf5(
        root_dir=args.root_dir,
        r_s_path=args.r_s_path,
        hdf5_path=args.h5_path,
        fps=args.fps,
        audio_sample_rate=args.audio_sample_rate,
    ) 