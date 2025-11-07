import torch
import torchaudio
from torchvision import transforms
from float.data import build_dataset
import os
import random
import argparse
import tempfile
import subprocess
import torchvision
from generate import DataProcessor
from generate import InferenceOptions
from float.models.FLOAT import FLOAT
from loguru import logger

def save_video_with_audio(vid_tensor: torch.Tensor, video_path: str, audio_tensor: torch.Tensor, fps: float = 25.0, sampling_rate: int = 16000) -> str:
    """
    Save video tensor with audio tensor to a video file.

    Args:
        vid_tensor: Video tensor of shape (T, C, H, W)
        video_path: Output video path
        audio_tensor: Audio tensor
        fps: Frames per second
        sampling_rate: Audio sampling rate
    """

    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video:
        temp_video_path = temp_video.name

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
        temp_audio_path = temp_audio.name

    try:
        # Prepare video tensor: (T, C, H, W) -> (T, H, W, C)
        vid = vid_tensor.permute(0, 2, 3, 1)
        vid = vid.detach().clamp(-1, 1).cpu()
        vid = ((vid + 1) / 2 * 255).type('torch.ByteTensor')

        # Ensure output directory exists
        os.makedirs(os.path.dirname(video_path), exist_ok=True)

        # Save video (without audio first)
        torchvision.io.write_video(temp_video_path, vid, fps=fps)

        # Save audio
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)  # Add channel dimension if needed
        torchaudio.save(temp_audio_path, audio_tensor.cpu(), sampling_rate)

        # Combine video and audio using ffmpeg
        command = "ffmpeg -i {} -i {} -c:v copy -c:a aac {} -y".format(
            temp_video_path, temp_audio_path, video_path)
        print(f"ffmpeg command: {command}")

        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ffmpeg failed with return code {result.returncode}")
            print(f"Error output: {result.stderr}")
            return None

        return video_path

    finally:
        # Clean up temporary files
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)

def main(args):
    # Parse InferenceOptions with empty args to avoid conflicts
    opt = InferenceOptions().parse(args=[])
    opt.rank, opt.ngpus  = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.lia_version == "LIA_X":
        opt.dim_m = 40
        opt.dim_w = 1024
        opt.lia_path = "checkpoints/lia-x.pt"
        opt.lia_version = "LIA_X"

    print(opt)

    data_processor = DataProcessor(opt)

    model = FLOAT(opt)
    if args.lia_version == "LIA_X":
        # pretrained LIA weights are already loaded in FLOAT
        pass
    else:
        state_dict = torch.load(args.lia_path)
        model.motion_autoencoder.load_state_dict({k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")})
        logger.info(f"Loaded LIA checkpoint from {args.lia_path}")
    model.cuda()
    model.eval()

    s = data_processor.default_img_loader(args.ref_path)
    s = data_processor.process_img(s)
    s = data_processor.transform(image=s)['image'].unsqueeze(0)
    s = s.to(opt.device)

    with torch.no_grad():
        if args.lia_version == "LIA_X":
            s_r, _, s_r_feats = model.motion_autoencoder.enc(s, input_target=None)
            if args.use_relative_latent:
                r_s_lambda = model.motion_autoencoder.enc.enc_r2t(s_r)
                r_s_app_0 = model.motion_autoencoder.dec.direction(r_s_lambda)
        else:
            s_r, _, s_r_feats = model.motion_autoencoder.enc(s, input_target=None)
            if args.use_relative_latent:
                r_s_app_lambda = model.motion_autoencoder.enc.fc(s_r)
                r_s_app_0 = model.motion_autoencoder.dec.direction(r_s_app_lambda)

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    dataset = build_dataset(
        root_dir=args.root_dir,
        dataset_names=args.dataset,
        transform=transform,
        window_size=args.window_size,
        split=args.split,
        lia_version=args.lia_version,
    )
    logger.info(f"Loaded dataset from {args.root_dir}")
    # random select 5 indicies from the dataset
    print(f"dataset length: {len(dataset)}")
    if args.selection_method == "random":
        idx_list = random.sample(range(len(dataset)), 50)
    elif args.selection_method == "all":
        idx_list = list(range(len(dataset)))
    else:
        raise ValueError(f"Invalid selection method: {args.selection_method}")

    os.makedirs(args.output, exist_ok=True)
    
    # Group samples by ref_video_path
    from collections import defaultdict
    ref_video_groups = defaultdict(list)
    
    print("Grouping samples by ref_video_path...")
    for idx in idx_list:
        sample = dataset[idx]
        ref_video_path = sample['metadata']['ref_video_path']
        ref_video_groups[ref_video_path].append(idx)
    
    print(f"Found {len(ref_video_groups)} unique ref_video_paths")
    for ref_video_path, indices in ref_video_groups.items():
        print(f"  {ref_video_path}: {len(indices)} samples")
    
    # Process each group
    for group_idx, (ref_video_path, indices) in enumerate(ref_video_groups.items()):
        # Use sanitized ref_video_path as filename
        from pathlib import Path
        video_name = Path(ref_video_path).stem
        save_video_path_now = f"{args.output}/{video_name}.mp4"
        
        print(f"\nProcessing group {group_idx}: {ref_video_path} ({len(indices)} samples)")
        
        # First pass: collect metadata and sort by start_frame_idx
        samples_with_metadata = []
        for idx in indices:
            sample = dataset[idx]
            start_frame_idx = sample['metadata']['start_frame_idx']
            samples_with_metadata.append((idx, start_frame_idx, sample))
        
        # Sort by start_frame_idx for temporal order
        samples_with_metadata.sort(key=lambda x: x[1])
        
        all_frames = []
        all_audio = []
        
        for idx, start_frame_idx, sample in samples_with_metadata:
            r_s = sample['r_s']
            audio = sample['audio']
            end_frame_idx = start_frame_idx + r_s.shape[0]
            print(f"  sample {idx}: start_frame_idx: {start_frame_idx}, end_frame_idx: {end_frame_idx}")
            
            if args.use_relative_latent:
                assert 'r_s_refvid_0' in sample, f"sample {idx} does not have r_s_refvid_0"
                r_s_refvid0 = sample['r_s_refvid_0']
                
            ### Decode the latent into image
            img_recon = []
            for r_s_now in r_s:
                if args.use_relative_latent:
                    s_r_d_t = s_r + r_s_now.cuda() + r_s_app_0.cuda() - r_s_refvid0.cuda()
                else:
                    s_r_d_t = s_r + r_s_now.cuda()

                if args.lia_version == "LIA_X":
                    img_recon_now = model.motion_autoencoder.dec(s_r_d_t, alpha = None, feats = s_r_feats)
                else:
                    img_recon_now, _ = model.motion_autoencoder.dec(s_r_d_t, alpha = None, feats = s_r_feats)
                img_recon.append(img_recon_now)

            # Concatenate frames from this sample
            vid_tensor_sample = torch.cat(img_recon, dim=0).detach().clamp(-1, 1)
            all_frames.append(vid_tensor_sample)
            all_audio.append(audio)
        
        # Concatenate all frames from all samples in this group
        vid_tensor = torch.cat(all_frames, dim=0)
        
        # Check audio dimension and concatenate appropriately
        if all_audio[0].dim() == 1:
            # 1D audio: (time,)
            audio_combined = torch.cat(all_audio, dim=0)
        else:
            # 2D audio: (channels, time) or (batch, time)
            audio_combined = torch.cat(all_audio, dim=1)
        
        print(f"  Combined video shape: {vid_tensor.shape}, audio shape: {audio_combined.shape}")

        # Save video with audio
        result = save_video_with_audio(
            vid_tensor=vid_tensor,
            video_path=save_video_path_now,
            audio_tensor=audio_combined,
            fps=opt.fps,
            sampling_rate=opt.sampling_rate
        )
        if result is not None:
            print(f"Saved {save_video_path_now}")
        else:
            print(f"Failed to save {save_video_path_now}")
        
        # If ref_video_dir is provided, copy the reference video to the output directory
        # -> copy from the start_frame_idx-th frame to the end_frame_idx-th frame
        if args.ref_video_dir is not None and args.selection_method == "random":
            os.makedirs(os.path.join(args.output, 'reference_videos'), exist_ok=True)
            # Convert frame indices to seconds for ffmpeg
            start_time = start_frame_idx / opt.fps
            duration = (end_frame_idx - start_frame_idx) / opt.fps
            cmd = f"ffmpeg -i {os.path.join(args.ref_video_dir, ref_video_path)} -ss {start_time} -t {duration} -c:v libx264 -crf 0 -preset veryfast -c:a aac -b:a 48k -ar 16000 -ac 1 -avoid_negative_ts make_zero -v info {os.path.join(args.output, 'reference_videos', f'{idx:05d}.mp4')}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"ffmpeg failed with return code {result.returncode}")
                print(f"Error output: {result.stderr}")
                return None
            print(f"Saved {os.path.join(args.output, 'reference_videos', f'{idx:05d}.mp4')}")
        elif args.ref_video_dir is not None and args.selection_method == "all":
            # Make a symbolic link to the reference video
            os.makedirs(os.path.join(args.output, 'reference_videos'), exist_ok=True)
            
            # Use absolute paths for symlink
            src_path = os.path.abspath(os.path.join(args.ref_video_dir, ref_video_path))
            dst_path = os.path.abspath(os.path.join(args.output, 'reference_videos', f'{video_name}.mp4'))
            
            if not os.path.exists(dst_path):
                os.symlink(src_path, dst_path)
                print(f"Created symbolic link: {dst_path} -> {src_path}")
            else:
                print(f"Symbolic link already exists: {dst_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Validate dataset by creating a sample video')
    parser.add_argument('dataset', type=str,
                       choices=['RAVDESS', 'HDTF', 'TFHP', 'Hallo3',
                               'TheSkinDeepListening', 'TheSkinDeepTalking',
                               'PsychologyIsListening', 'PsychologyIsTalking',
                               'AmplifyMeHubListening', 'AmplifyMeHubTalking',
                               'TheWellnessTheoryListening', 'TheWellnessTheoryTalking',
                               'InterviewV1Talking', 'InterviewV1Listening',
                               'SeamlessV1Listening', 'SeamlessV2Listening', 'SeamlessV3Talking', 'SeamlessV3Listening', 'SeamlessV3TinyListening',
                               'PhilHellmuthTalking', 'PhilHellmuthListening',
                               'RealTalkListening',
                               'CatherineMccordTalking', 'ChloeTingTalking', 'ChristiLukasiakTalking',
                               'GeorgiaHassaratiTalking', 'IsabelTimermanTalking', 'JamieHessTalking',
                               'JessicaWeissTalking'
                               ],
                       help='Dataset name (RAVDESS, HDTF, TFHP, Hallo3, TheSkinDeepListening, '
                            'TheSkinDeepTalking, PsychologyIsListening, PsychologyIsTalking, '
                            'AmplifyMeHubListening, AmplifyMeHubTalking, '
                            'TheWellnessTheoryListening, TheWellnessTheoryTalking, '
                            'InterviewV1Talking, InterviewV1Listening, '
                            'SeamlessV1Listening, SeamlessV2Listening, SeamlessV3Talking, SeamlessV3Listening, SeamlessV3TinyListening, '
                            'PhilHellmuthTalking, PhilHellmuthListening, RealTalkListening, '
                            'CatherineMccordTalking, ChloeTingTalking, ChristiLukasiakTalking, '
                            'GeorgiaHassaratiTalking, IsabelTimermanTalking, JamieHessTalking, '
                            'JessicaWeissTalking)')
    parser.add_argument('--lia_version', type=str, default='highres',
                       help='LIA version (default: highres)')
    parser.add_argument('--lia_path', type=str, default="checkpoints/float.pth",
                       help='LIA checkpoint path')
    parser.add_argument('--output', type=str, default=None,
                       help='Output video path (default: ./dataset_validation/)')
    parser.add_argument('--window_size', type=int, default=60,
                       help='Number of frames in each sample (default: 60)')
    parser.add_argument('--split', type=str, choices=['train', 'val'], default='train',
                       help='Dataset split to use (default: train)')
    parser.add_argument('--root_dir', type=str, default='./data',
                       help='Root directory of the dataset')
    parser.add_argument('--ref_path', type=str, default="./assets/sam_altman.webp",
                       help='Reference image path')
    parser.add_argument('--ref_video_dir', type=str, default=None,
                       help='Reference video directory (default: None)')
    parser.add_argument('--use_relative_latent', action='store_true', default=False,
                       help='Use relative latent (default: False)')
    parser.add_argument('--selection_method', type=str, choices=['random', 'all'], default='random',
                       help='Selection method (default: random)')
    args = parser.parse_args()

    if args.output is None:
        args.output = f"./dataset_validation_{args.lia_version}/{args.dataset}/{args.split}"
        os.makedirs(args.output, exist_ok=True)

    main(args)
