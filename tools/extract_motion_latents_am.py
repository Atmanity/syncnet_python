import os
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor
from PIL import Image
import h5py
import cv2
from float.utils import extract_latents
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
import time
from float.models.generator import Generator




class AMDatasetPreprocess(Dataset):
    def __init__(
        self,
        root_dir,
        rank=0,
        world_size=1,
    ):
        """
        This is just for the listening task.
        Args:
            root_dir (str): Root directory of the dataset
            rank (int): Current GPU rank (0-indexed)
            world_size (int): Total number of GPUs
        """
        self.root_dir = Path(root_dir)
        self.rank = rank
        self.world_size = world_size
        
        self.transform = transforms.Compose([
            transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.index_dataset()

    def index_dataset(self):
        # Get all subdirectories and collect all image paths first
        all_video_paths = []
        self.num_frames = {}
        # for batch_dir in sorted([d for d in self.root_dir.iterdir() if d.is_dir()]):
        # for video_dir in tqdm(sorted([d for d in batch_dir.iterdir() if d.is_dir()]), desc=f"Rank {self.rank}/{self.world_size}: Indexing dataset"):
        for video_dir in sorted([d for d in self.root_dir.iterdir() if d.is_dir()]):
            video_segs_listen = sorted((video_dir / "listening").glob("*.mp4"))
            video_segs_speak = sorted((video_dir / "talking").glob("*.mp4"))
            video_all_segs = video_segs_listen + video_segs_speak
            all_video_paths.extend(video_all_segs)
            for video_seg in video_all_segs:
                video = cv2.VideoCapture(video_seg)
                frame_num = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                self.num_frames[video_seg] = frame_num
                video.release()
                
        # Partition the dataset based on rank and world_size
        total_samples = len(all_video_paths)
        samples_per_rank = total_samples // self.world_size
        start_idx = self.rank * samples_per_rank
        
        if self.rank == self.world_size - 1:  # Last rank gets any remaining samples
            end_idx = total_samples
        else:
            end_idx = start_idx + samples_per_rank
        self.video_paths = all_video_paths[start_idx:end_idx]
        
        print(f"Rank {self.rank}/{self.world_size}: Processing {len(self.video_paths)} samples (indices {start_idx}:{end_idx})")
        
                
        
        # for video_dir in sorted((self.root_dir / "cropped_frames" ).iterdir()):
        #     self.num_frames[video_dir] = len(list(video_dir.glob('*.jpg')))
        #     for img_path in sorted(video_dir.glob('*.jpg')):
        #         all_img_paths.append(img_path)

        # # Partition the dataset based on rank and world_size
        # total_samples = len(all_img_paths)
        # samples_per_rank = total_samples // self.world_size
        # start_idx = self.rank * samples_per_rank
        
        # if self.rank == self.world_size - 1:  # Last rank gets any remaining samples
        #     end_idx = total_samples
        # else:
        #     end_idx = start_idx + samples_per_rank
        
        # self.img_paths = all_img_paths[start_idx:end_idx]
        
        # print(f"Rank {self.rank}/{self.world_size}: Processing {len(self.img_paths)} samples (indices {start_idx}:{end_idx})")

        ### for debug
        # self.img_paths = self.img_paths[:len(self.img_paths)//10]

    def __getitem__(self, idx):
        
        video_path = self.video_paths[idx]
        # video = cv2.VideoCapture(video_path)
        # all_frames = []
        # while True:
        #     ret, frame = video.read()
        #     if not ret:
        #         break
        #     frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        #     if self.transform:
        #         frame = self.transform(Image.fromarray(frame))
        #     all_frames.append(frame)
        # video.release()
        # return (video_path, all_frames)
        return video_path
        
    def __len__(self):
        # return len(self.img_paths)
        # total_frames = 0
        # for v in self.num_frames.values():
        #     total_frames += v
        # return total_frames
        return len(self.video_paths)

def extract_latents_AM(root_dir: str, output_path: str, batch_size: int = 128, rank: int = 0, world_size: int = 1, device: str = "cuda"):
    """Wrapper function that creates AM dataset and calls the shared extract_latents function."""
    dataset = AMDatasetPreprocess(root_dir, rank=rank, world_size=world_size)
    extract_latents_video(dataset, output_path, batch_size, rank, device, world_size)
    
    



def extract_latents_video(
    dataset, 
    output_path: str, 
    batch_size: int = 256, 
    rank: int = 0, 
    device: str = "cuda",
    world_size: int = 1):
    """
    Extract motion latents from a dataset using the FLOAT motion autoencoder.
    
    Args:
        dataset: Dataset object that yields image tensors
        output_path (str): Path to save the extracted latents
        batch_size (int): Batch size for processing
        rank (int): Current GPU rank (0-indexed)
        world_size (int): Total number of GPUs
    """
    state_dict = torch.load("checkpoints/float.pth")

    motion_autoencoder = Generator(size=512, style_dim=512, motion_dim=20)
    motion_autoencoder_state_dict = {k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")}
    motion_autoencoder.load_state_dict(motion_autoencoder_state_dict)
    motion_autoencoder.to(device)
    motion_autoencoder.eval()

    # Optimize DataLoader for better GPU utilization
    # num_workers = min(8, os.cpu_count())  # Use more workers but cap at CPU count
    # dataloader = DataLoader(
    #     dataset, 
    #     batch_size=batch_size, 
    #     shuffle=False, 
    #     num_workers=num_workers, 
    #     pin_memory=True,
    #     persistent_workers=True,  # Keep workers alive between epochs
    #     prefetch_factor=4,  # Prefetch more batches
    #     drop_last=False
    # )
    
    # print(f"Rank {rank}: dataset size: {len(dataset)}")
    # print(f"Rank {rank}: dataloader size: {len(dataloader)}")
    # print(f"Rank {rank}: using {num_workers} workers with prefetch_factor=4")

    # Modify output path to include rank
    output_base, output_ext = os.path.splitext(output_path)
    rank_output_path = f"{output_base}_rank{rank}{output_ext}"

    total_num_frame = 0
    r_s_list = []
    
    # Use autocast for potential speedup (if available)
    try:
        from torch.cuda.amp import autocast
        use_amp = True
    except ImportError:
        use_amp = False
    
    # Reduce save frequency to decrease I/O overhead
    save_interval = 2000  # Save every 2000 batches instead of 1000
    
    # Timing variables
    total_data_loading_time = 0
    total_gpu_processing_time = 0
    total_transfer_time = 0
    timing_window = 100  # Report timing every N batches
    
    with torch.no_grad():
        batch_start_time = time.time()
        
        # for idx, frames in tqdm(enumerate(dataloader), desc=f"Rank {rank}", total=len(dataloader)):
        
        # for idx, (video_path, all_frames) in enumerate(tqdm(dataset, desc=f"Rank {rank}", total=len(dataset))):
        for idx in tqdm(range(len(dataset)), desc=f"Rank {rank}"):
            
            print(f"Rank {rank}: Processing {idx} / {len(dataset)}")
            
            video_path = dataset[idx]
            video = cv2.VideoCapture(video_path)
            total_frame_num = video.get(cv2.CAP_PROP_FRAME_COUNT)
            # all_frames = []
            batch_frames, batch_frame_num = [], 0
            batch_idx = 0
            while True:
                ret, frame = video.read()
                if not ret:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = dataset.transform(Image.fromarray(frame))
                batch_frames.append(frame)
                batch_frame_num += 1
                
                if batch_frame_num % batch_size == 0:
                    print(f"Rank {rank}: Processing batch {batch_idx} / {total_frame_num // batch_size}")
                    
                    frames = torch.stack(batch_frames)
                    frames = frames.to(device, non_blocking=True)
                    
                    torch.cuda.synchronize()
                    if use_amp:
                        with autocast():
                            s_r, _, _ = motion_autoencoder.enc(frames, input_target=None)
                            r_s_lambda = motion_autoencoder.enc.fc(s_r)
                            r_s = motion_autoencoder.dec.direction(r_s_lambda)
                    else:
                        s_r, _, _ = motion_autoencoder.enc(frames, input_target=None)
                        r_s_lambda = motion_autoencoder.enc.fc(s_r)
                        r_s = motion_autoencoder.dec.direction(r_s_lambda)
                    
                    del frames
                    torch.cuda.synchronize()
                    r_s_list.append(r_s.detach().cpu())
                    
                    # Less frequent intermediate saves to reduce I/O overhead
                    if idx % save_interval == 0 and idx > 0:
                        print(f"Rank {rank}: Processed {total_num_frame} frames")
                        torch.save(torch.cat(r_s_list, dim=0), rank_output_path)
                    
                    # Memory management - clear cache periodically
                    torch.cuda.empty_cache()
                    
                    batch_frames = []
                    batch_idx += 1
                    break
            
            video.release()
            
            # video_path, all_frames = dataset[idx]
            # frame_num = len(all_frames)
            # start_index = 0
            # end_index = start_index + batch_size
            # while end_index < frame_num:
            #     frames = all_frames[start_index:end_index]
            #     frames = torch.stack(frames)
            #     # frames = frames.cuda(non_blocking=True)
            #     frames = frames.to(device, non_blocking=True)
                
                
                
                
                
            #     torch.cuda.synchronize()
            #     if use_amp:
            #         with autocast():
            #             s_r, _, _ = motion_autoencoder.enc(frames, input_target=None)
            #             r_s_lambda = motion_autoencoder.enc.fc(s_r)
            #             r_s = motion_autoencoder.dec.direction(r_s_lambda)
            #     else:
            #         s_r, _, _ = motion_autoencoder.enc(frames, input_target=None)
            #         r_s_lambda = motion_autoencoder.enc.fc(s_r)
            #         r_s = motion_autoencoder.dec.direction(r_s_lambda)
                
            #     torch.cuda.synchronize()
            #     r_s_list.append(r_s.detach().cpu())
                
            #     # Less frequent intermediate saves to reduce I/O overhead
            #     if idx % save_interval == 0 and idx > 0:
            #         print(f"Rank {rank}: Processed {total_num_frame} frames")
            #         torch.save(torch.cat(r_s_list, dim=0), rank_output_path)
                
            #     # Memory management - clear cache periodically
            #     if idx % 1000 == 0:
            #         torch.cuda.empty_cache()
                
                
                
                
                
                
            #     start_index = end_index
            #     end_index = start_index + batch_size
            #     if end_index > frame_num:
            #         end_index = frame_num


    r_s = torch.cat(r_s_list, dim=0)
    print(f"Rank {rank}: Final tensor shape: {r_s.shape}")
    torch.save(r_s, rank_output_path)
    print(f"Rank {rank}: Saved latents to {rank_output_path}")




if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract latents from AmplifyMedataset')
    parser.add_argument('--root_dir', type=str, default="/home/zliao/Data/amplify/", 
                        help='Root directory of the dataset')
    parser.add_argument('--output_path', type=str, default="am_latents.pth", 
                        help='Output path for latents')
    parser.add_argument('--batch_size', type=int, default=128, 
                        help='Batch size for processing')
    parser.add_argument('--rank', type=int, default=0, 
                        help='Current GPU rank (0-indexed)')
    parser.add_argument('--world_size', type=int, default=1, 
                        help='Total number of GPUs')
    parser.add_argument('--device', type=str, default="cuda", 
                        help='Device to use for processing')
    
    args = parser.parse_args()
    
    extract_latents_AM(
        root_dir=args.root_dir,
        output_path=args.output_path,
        batch_size=args.batch_size,
        rank=args.rank,
        world_size=args.world_size,
        device=args.device,
    )