from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor
from PIL import Image
import h5py
from tqdm import tqdm
from float.models.FLOAT import Generator
import numpy as np
import os

class HDTFDatasetPreprocess(Dataset):
    def __init__(
        self,
        root_dir,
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
        self.index_dataset()

    def index_dataset(self):
        # Get all subdirectories
        self.img_paths = []
        self.num_frames = {}
        for  group in ["RD", "WDA", "WRA"]:
            for video_dir in sorted((self.root_dir / group).iterdir()):
                self.num_frames[video_dir] = len(list(video_dir.glob('*.jpg')))
                for img_path in sorted(video_dir.glob('*.jpg')):
                    self.img_paths.append(img_path)

        ### for debug
        # self.img_paths = self.img_paths[:len(self.img_paths)//10]

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        frame = Image.open(img_path)
        if self.transform:
            frame = self.transform(frame)
        return frame
        
    def __len__(self):
        return len(self.img_paths)

def extract_latents(root_dir: str, output_path: str, batch_size: int = 128):
    state_dict = torch.load("checkpoints/float.pth")

    motion_autoencoder = Generator(size=512, style_dim=512, motion_dim=20)
    motion_autoencoder_state_dict = {k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")}
    motion_autoencoder.load_state_dict(motion_autoencoder_state_dict)
    motion_autoencoder.cuda()
    motion_autoencoder.eval()

    dataset = HDTFDatasetPreprocess(root_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    print(f"dataset size: {len(dataset)}")
    print(f"dataloader size: {len(dataloader)}")

    total_num_frame = 0
    r_s_list = []
    with torch.no_grad():
        for idx, frames in tqdm(enumerate(dataloader)):
            frames = frames.cuda(non_blocking=True)
            s_r, _, _ = motion_autoencoder.enc(frames, input_target=None)
            r_s_lambda = motion_autoencoder.enc.fc(s_r)
            r_s = motion_autoencoder.dec.direction(r_s_lambda)
            r_s_list.append(r_s.detach().cpu())
            total_num_frame += frames.shape[0]
            if idx % 1000 == 0:
                print(f"Processed {total_num_frame} frames")
                torch.save(torch.cat(r_s_list, dim=0), output_path)
    
    r_s = torch.cat(r_s_list, dim=0)
    print(r_s.shape)
    torch.save(torch.cat(r_s_list, dim=0), output_path)

def save_preprocessed_data_hdf5(
    root_dir: str,
    r_s_path: str,
    hdf5_path: str,
    window_size: int = 60,
    fps: int = 25,
    audio_sample_rate: int = 16000,
):
    """
    Save all preprocessed data to a single HDF5 file with half precision and compression
    """
    dataset = HDTFDatasetPreprocess(root_dir)
    imgpath_to_idx = {img_path: idx for idx, img_path in enumerate(dataset.img_paths)}
    r_s_all = torch.load(r_s_path)

    wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("checkpoints/wav2vec2-base-960h/", local_files_only=True)

    subdirs = []
    for group in ["RD", "WDA", "WRA"]:
        for video_dir in sorted((Path(root_dir) / group).iterdir()):
            if video_dir.is_dir():
                subdirs.append(video_dir)

    with h5py.File(hdf5_path, 'w') as f:
        # Create groups for different data types
        r_s_group = f.create_group('r_s')
        audio_group = f.create_group('audio')
        metadata_group = f.create_group('metadata')

        total_samples = len(dataset)
        print(f"Processing {total_samples} samples...")
        
        for subdir in tqdm(subdirs):
            print(f"Processing {subdir}")
            audio_path = subdir.parent / f'{subdir.name}.wav'
            audio, _ = torchaudio.load(audio_path)
            # Normalize before extracting audio segment
            audio = wav2vec_preprocessor(audio, sampling_rate=audio_sample_rate, return_tensors='pt').input_values[0]

            frame_list = sorted(subdir.glob('*.jpg'))
            num_frame = len(frame_list)
            assert num_frame == dataset.num_frames[subdir]
            num_chunk = num_frame // window_size # discard the last chunk
            for chunk_idx in range(num_chunk):
                frame_start = chunk_idx * window_size
                frame_end = frame_start + window_size
                # print(f"frame_start: {frame_start}, frame_end: {frame_end}, len(frame_list): {len(frame_list)}")
                chunk_rs = torch.stack([r_s_all[imgpath_to_idx[img_path]] for img_path in frame_list[frame_start:frame_end]])
                sample_id = f'{subdir.name}_{chunk_idx:04d}'

                # Extract audio segment corresponding to the video window
                start_sample = int(frame_start / fps * audio_sample_rate)
                end_sample = start_sample + int((window_size / fps) * audio_sample_rate)
                audio_chunk = audio[:, start_sample:end_sample]
                # print("start_sample: ", start_sample, "end_sample: ", end_sample, "audio_chunk.shape: ", audio_chunk.shape)

                r_s_group.create_dataset(
                    sample_id,
                    data=chunk_rs.cpu().numpy().astype(np.float16),
                    compression='gzip',
                    compression_opts=6
                )
                audio_group.create_dataset(
                    sample_id,
                    data=audio_chunk.cpu().numpy().astype(np.float16),
                    compression='gzip',
                    compression_opts=6
                )

            meta_group = metadata_group.create_group(subdir.name)
            meta_group.attrs.update({
                'num_frame': window_size,
                'group': subdir.parent.name,
                'video_id': subdir.name,
                'audio_path': str(audio_path)
            })

    print(f"Successfully processed {total_samples} samples!")
    print(f"Saved to: {hdf5_path}")


if __name__ == "__main__":

    rs_path = "hdtf_latents.pth"
    h5_path = "hdtf_preprocessed.h5"

    if not os.path.exists(rs_path):
        extract_latents(
            root_dir="/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted",
            output_path=rs_path,
        )

    save_preprocessed_data_hdf5(
        root_dir="/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted",
        r_s_path=rs_path,
        hdf5_path=h5_path,
    )