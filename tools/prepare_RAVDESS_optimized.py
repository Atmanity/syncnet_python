import h5py
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import torch
import torchaudio
import random
from PIL import Image
from typing import Dict
from transformers import Wav2Vec2FeatureExtractor
from torchvision import transforms
from float.models.generator import Generator
from float.models.FLOAT import AudioEncoder
from float.options.base_options import BaseOptions
import torchvision
import tempfile
import os
import subprocess
from tqdm import tqdm

def save_video(vid_target_recon: torch.Tensor, video_path: str, audio_path: str) -> str:
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video:
        temp_filename = temp_video.name
        vid = vid_target_recon.permute(0, 2, 3, 1)
        vid = vid.detach().clamp(-1, 1).cpu()
        vid = ((vid + 1) / 2 * 255).type('torch.ByteTensor')
        torchvision.io.write_video(temp_filename, vid, fps=25)
        if audio_path is not None:
            with open(os.devnull, 'wb') as f:
                command =  "ffmpeg -i {} -i {} -c:v copy -c:a aac {} -y".format(temp_filename, audio_path, video_path)
                subprocess.call(command, shell=True, stdout=f, stderr=f)
            if os.path.exists(video_path):
                os.remove(temp_filename)
        else:
            os.rename(temp_filename, video_path)
        return video_path

class RAVDESSDatasetPreprocess(Dataset):
    def __init__(
        self,
        root_dir,
        audio_sample_rate=16000,
        fps=25,
    ):
        """
        Args:
            root_dir (str): Root directory of the dataset
            audio_sample_rate (int): Sample rate for audio
            fps (int): Frames per second of the video
        """
        self.root_dir = Path(root_dir)
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.audio_sample_rate = audio_sample_rate
        self.fps = fps
        self.wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("checkpoints/wav2vec2-base-960h/", local_files_only=True)
        self.index_dataset()

    def index_dataset(self):
        # Get all subdirectories
        self.subdirectories = []
        self.num_frames = {}
        for actor_dir in sorted((self.root_dir / "cropped").glob('Actor_*')):
            actor_name = actor_dir.name
            for subdir in sorted(actor_dir.iterdir()):
                print(f"subdir: {subdir}, type: {type(subdir)}")
                if subdir.is_dir():
                    num_frame = len(list(subdir.glob('*.jpg')))
                    self.num_frames[subdir] = num_frame
                    self.subdirectories.append(subdir)
        ### for debug
        # self.subdirectories = self.subdirectories[:100]

    def get_metadata(self, subdir):
        filename = subdir.name
        metadata_raw = filename.split('-')

        metadata = {
            'emotion': int(metadata_raw[2]),
            'intensity': int(metadata_raw[3]),
            'statement': int(metadata_raw[4]),
            'repetition': int(metadata_raw[5]),
            'actor': int(metadata_raw[6]),
        }
        return metadata

    def __getitem__(self, idx):
        subdir = self.subdirectories[idx]

        num_frame = self.num_frames[subdir]

        # Load frames
        frames = []
        for i in range(1, num_frame + 1):
            frame_path = subdir / f"{i:05d}.jpg"

            if not frame_path.exists():
                raise FileNotFoundError(f"Frame not found: {frame_path}")

            frame = Image.open(frame_path)
            if self.transform:
                frame = self.transform(frame)
            frames.append(frame)

        frames = torch.stack(frames)  # Shape: [T, C, H, W]

        # Load audio
        audio_path = self.root_dir / subdir.parent.name / f"{subdir.name}.wav"
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        audio, sr = torchaudio.load(audio_path)
        audio = self.wav2vec_preprocessor(audio, sampling_rate=self.audio_sample_rate, return_tensors='pt').input_values[0]

        item = {
            'frames': frames,  # [T, C, H, W]
            'audio': audio,    # [T*sr/25]
            'audio_path': audio_path,
            'metadata': {
                'num_frame': num_frame,
            }
        }

        metadata = self.get_metadata(subdir)
        item['metadata'].update(metadata)

        return item

    def __len__(self):
        return len(self.subdirectories)

def save_preprocessed_data_hdf5(dataset, output_file='ravdess_preprocessed.h5'):
    """
    Save all preprocessed data to a single HDF5 file with half precision and compression
    """

    state_dict = torch.load("checkpoints/float.pth")

    motion_autoencoder = Generator(size=512, style_dim=512, motion_dim=20)
    motion_autoencoder_state_dict = {k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")}
    motion_autoencoder.load_state_dict(motion_autoencoder_state_dict)
    motion_autoencoder.cuda()
    motion_autoencoder.eval()

    with h5py.File(output_file, 'w') as f:
        # Create groups for different data types
        # s_r_group = f.create_group('s_r')
        # s_r_feats_group = f.create_group('s_r_feats')
        # r_s_lambda_group = f.create_group('r_s_lambda')
        r_s_group = f.create_group('r_s')
        audio_group = f.create_group('audio')
        metadata_group = f.create_group('metadata')

        total_samples = len(dataset)
        print(f"Processing {total_samples} samples...")

        for idx in tqdm(range(total_samples)):
            if idx % 100 == 0:
                print(f"Processing sample {idx}/{total_samples}")

            try:
                sample_data = dataset[idx]
                x = sample_data['frames']
                audio_path = sample_data['audio_path']
                audio = sample_data['audio']

                with torch.no_grad():
                    s_r, _, s_r_feats = motion_autoencoder.enc(x.cuda(), input_target=None)
                    r_s_lambda = motion_autoencoder.enc.fc(s_r)
                    r_s = motion_autoencoder.dec.direction(r_s_lambda)

                # Save to HDF5 with half precision and compression
                # sample_id = f'sample_{idx:06d}'
                subdir = dataset.subdirectories[idx]
                sample_id = f"{subdir.parent.name}_{subdir.name}"

                # Convert to half precision (50% storage reduction)
                # s_r_group.create_dataset(
                #     sample_id,
                #     data=s_r[0].cpu().numpy().astype(np.float16),
                #     compression='gzip',
                #     compression_opts=6
                # )

                # r_s_lambda_group.create_dataset(
                #     sample_id,
                #     data=r_s_lambda.cpu().numpy().astype(np.float16),
                #     compression='gzip',
                #     compression_opts=6
                # )

                r_s_group.create_dataset(
                    sample_id,
                    data=r_s.cpu().numpy().astype(np.float16),
                    compression='gzip',
                    compression_opts=6
                )

                audio_group.create_dataset(
                    sample_id,
                    data=audio.cpu().numpy().astype(np.float16),
                    compression='gzip',
                    compression_opts=6
                )

                # Save features with half precision and compression
                # feat_group = s_r_feats_group.create_group(sample_id)
                # for feat_idx, feat in enumerate(s_r_feats):
                #     feat_group.create_dataset(
                #         f'feat_{feat_idx}',
                #         data=feat[0].cpu().numpy().astype(np.float16),
                #         compression='gzip',
                #         compression_opts=6
                #     )

                # Save metadata
                meta_group = metadata_group.create_group(sample_id)
                meta_group.attrs['audio_path'] = str(audio_path)
                meta_group.attrs['num_frame'] = len(x)
                for key, value in sample_data['metadata'].items():
                    if key != 'num_frame':  # already saved above
                        meta_group.attrs[key] = value

            except Exception as e:
                print(f"Error processing sample {idx}: {e}")
                continue

        print(f"Successfully processed {total_samples} samples!")
        print(f"Saved to: {output_file}")

def load_sample_from_hdf5(hdf5_file, sample_id):
    """Load a single sample from HDF5 file"""
    with h5py.File(hdf5_file, 'r') as f:
        # Load basic data and convert back to float32
        # s_r = torch.from_numpy(f['s_r'][sample_id][:]).float()
        # r_s_lambda = torch.from_numpy(f['r_s_lambda'][sample_id][:]).float()
        r_s = torch.from_numpy(f['r_s'][sample_id][:]).float()
        audio = torch.from_numpy(f['audio'][sample_id][:]).float()
        # Load features and convert back to float32
        # s_r_feats = []
        # feat_group = f['s_r_feats'][sample_id]
        # for feat_idx in range(len(feat_group.keys())):
        #     feat = torch.from_numpy(feat_group[f'feat_{feat_idx}'][:]).float()
        #     s_r_feats.append(feat)

        # Load metadata
        meta_group = f['metadata'][sample_id]
        audio_path = meta_group.attrs['audio_path']
        num_frame = meta_group.attrs['num_frame']

        return {
            # 's_r': s_r,
            # 's_r_feats': s_r_feats,
            # 'r_s_lambda': r_s_lambda,
            'r_s': r_s,
            'audio': audio,
            'audio_path': audio_path,
            'num_frame': num_frame
        }

def test_reconstruction(hdf5_file, sample_id, output_video='test_reconstruction.mp4'):
    """Test reconstruction from compressed data"""

    # Load the motion autoencoder
    motion_autoencoder = Generator(size=512, style_dim=512, motion_dim=20)
    state_dict = torch.load("checkpoints/float.pth")
    state_dict = {k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")}
    motion_autoencoder.load_state_dict(state_dict)
    motion_autoencoder.cuda()
    motion_autoencoder.eval()

    # Load sample from HDF5
    sample = load_sample_from_hdf5(hdf5_file, sample_id)

    # s_r_load = sample['s_r'].cuda()
    r_s_load = sample['r_s'].cuda()
    # s_r_feats_load = [feat.unsqueeze(0).cuda() for feat in sample['s_r_feats']]
    audio_path_load = sample['audio_path']
    # audio_load = sample['audio']

    # s_r and s_r_feats from reference image
    # Inference sample
    if os.path.isfile("data_inference.pth"):
        data_inference = torch.load("data_inference.pth", map_location='cuda')
        s_r_load, s_r_feats_load = data_inference['s_r'], data_inference['s_r_feats']
        s_r_load = s_r_load.squeeze(0).cuda()
    else:
        raise ValueError("No inference sample found. Run tools/prepare_inference_sample.py to create it.")

    print(f"Loaded sample {sample_id}:")
    print(f"s_r: {s_r_load.shape}")
    print(f"r_s: {r_s_load.shape}")
    print(f"s_r_feats: {len(s_r_feats_load)} feature maps")
    for idx, feat in enumerate(s_r_feats_load):
        print(f"  feat[{idx}]: {feat.shape}")

    # Reconstruct video
    T = r_s_load.shape[0]
    d_hat = []
    with torch.no_grad():
        for t in range(T):
            s_r_d_t = s_r_load + r_s_load[t]
            s_r_d_t = s_r_d_t.unsqueeze(0)
            img_t, _ = motion_autoencoder.dec(s_r_d_t, alpha=None, feats=s_r_feats_load)
            d_hat.append(img_t.cpu())
        d_hat = torch.stack(d_hat, dim=1).squeeze()

    print(f"Reconstructed video shape: {d_hat.shape}")
    save_video(d_hat, output_video, audio_path_load)
    print(f"Saved reconstruction to: {output_video}")

def get_file_size_info(hdf5_file):
    """Get information about file size"""
    file_path = Path(hdf5_file)
    if file_path.exists():
        size_bytes = file_path.stat().st_size
        size_mb = size_bytes / 1024 / 1024

        with h5py.File(hdf5_file, 'r') as f:
            num_samples = len(f['r_s'].keys())

        size_per_sample = size_mb / num_samples

        print(f"File: {hdf5_file}")
        print(f"Total size: {size_mb:.2f} MB ({size_bytes:,} bytes)")
        print(f"Number of samples: {num_samples}")
        print(f"Size per sample: {size_per_sample:.2f} MB")
        print(f"Estimated size for 3000 samples: {size_per_sample * 3000 / 1024:.2f} GB")
    else:
        print(f"File {hdf5_file} does not exist")

if __name__ == "__main__":
    # Create dataset
    dataset = RAVDESSDatasetPreprocess(root_dir='/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/')
    print(f"Dataset size: {len(dataset)}")

    # Save all data to HDF5 file with optimizations
    # # output_file = 'ravdess_preprocessed_optimized.h5'
    output_file = 'ravdess_preprocessed_audio.h5'
    print(f"\nSaving all data to {output_file}...")
    save_preprocessed_data_hdf5(dataset, output_file)

    # Get file size information
    print(f"\n=== Storage Information ===")
    get_file_size_info(output_file)

    # Test loading and reconstruction
    print(f"\n=== Testing Reconstruction ===")
    sample_id = "Actor_01_01-01-01-01-01-01-01"
    test_reconstruction(output_file, sample_id=sample_id, output_video='reconstruction_test.mp4')

    print(f"\n=== Usage Instructions ===")
    print(f"To load a sample:")
    print(f"from tools.prepare_RAVDESS_optimized import load_sample_from_hdf5")
    print(f"sample = load_sample_from_hdf5('{output_file}', sample_id={sample_id})")
