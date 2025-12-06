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
from threading import Thread
from queue import Queue
import signal
import sys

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
        curr_window_size=args.curr_window_size,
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

    # Get rank and world_size from environment variables (for multi-GPU)
    rank = int(os.environ.get('GPU_RANK', 0))
    world_size = int(os.environ.get('GPU_WORLD_SIZE', 1))

    if world_size > 1:
        print(f"[GPU {rank}/{world_size}] Running in multi-GPU mode")

    # Group ALL samples by ref_video_path first (to avoid splitting same video across GPUs)
    from collections import defaultdict
    ref_video_groups = defaultdict(list)

    print("Grouping samples by ref_video_path...")

    # Fast path: use dataset's subdirs directly if available (after train/val split)
    if hasattr(dataset, 'subdirs'):
        print("Using fast path: accessing subdirs directly")
        subdirs = dataset.subdirs
        for idx in idx_list:
            # subdirs[idx] is like "V00_S0042_I00000483_P0059A_96.269_109.379/chunk_000"
            ref_video_path = subdirs[idx].split('/')[0]  # Get video ID
            ref_video_groups[ref_video_path].append(idx)
    else:
        print("Using slow path: loading each sample (this will take time...)")
        for i, idx in enumerate(idx_list):
            if i % 1000 == 0:
                print(f"  Processed {i}/{len(idx_list)} samples...")
            sample = dataset[idx]
            ref_video_path = sample['metadata']['ref_video_path']
            ref_video_groups[ref_video_path].append(idx)

    print(f"Found {len(ref_video_groups)} unique ref_video_paths")

    # Split GROUPS across GPUs using round-robin (not individual samples!)
    if world_size > 1:
        all_groups = list(ref_video_groups.items())
        my_groups = [(ref_path, indices) for i, (ref_path, indices) in enumerate(all_groups) if i % world_size == rank]
        total_samples = sum(len(indices) for _, indices in my_groups)
        print(f"[GPU {rank}/{world_size}] Assigned {len(my_groups)}/{len(all_groups)} groups ({total_samples} samples)")
        ref_video_groups = dict(my_groups)  # Only keep my groups

    # Background video saver thread
    save_queue = Queue()
    shutdown_requested = False

    def video_saver_worker():
        """Background worker to save videos"""
        while True:
            item = save_queue.get()
            if item is None:  # Poison pill to stop
                break

            vid_tensor, audio_combined, save_video_path_now, fps, sampling_rate = item
            result = save_video_with_audio(
                vid_tensor=vid_tensor,
                video_path=save_video_path_now,
                audio_tensor=audio_combined,
                fps=fps,
                sampling_rate=sampling_rate
            )
            if result is not None:
                print(f"✅ Saved {save_video_path_now}")
            else:
                print(f"❌ Failed to save {save_video_path_now}")

            save_queue.task_done()

    # Start background saver thread (not daemon for graceful shutdown)
    saver_thread = Thread(target=video_saver_worker, daemon=False)
    saver_thread.start()

    # Signal handler for graceful shutdown
    def signal_handler(signum, frame):
        nonlocal shutdown_requested
        print("\n\n⚠️  Interrupt received! Finishing current video and stopping gracefully...")
        print("⚠️  Already enqueued videos will still be saved.")
        shutdown_requested = True

    signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # kill command

    # Process each group
    for group_idx, (ref_video_path, indices) in enumerate(ref_video_groups.items()):
        # Check for shutdown request
        if shutdown_requested:
            print(f"\n⚠️  Skipping remaining groups (already processed {group_idx} groups)")
            break

        # Use ref_video_path as filename, removing .mp4 extension if present
        from pathlib import Path
        video_name = ref_video_path.replace('.mp4', '') if ref_video_path.endswith('.mp4') else ref_video_path
        save_video_path_now = f"{args.output}/{video_name}.mp4"

        # Skip if video already exists
        if os.path.exists(save_video_path_now):
            print(f"\n⏭️  Skipping group {group_idx}: {video_name}.mp4 already exists")
            continue

        print(f"\nProcessing group {group_idx}: {ref_video_path} ({len(indices)} samples)")

        # First pass: collect metadata and sort by start_frame_idx
        samples_with_metadata = []
        for idx in indices:
            sample = dataset[idx]
            start_frame_idx = sample['metadata']['start_frame_idx']
            samples_with_metadata.append((idx, start_frame_idx, sample))

        # Sort by start_frame_idx for temporal order
        samples_with_metadata.sort(key=lambda x: x[1])

        if args.selection_method == "all":
            # Verify chunks are consecutive
            has_gap = False
            for i in range(len(samples_with_metadata) - 1):
                curr_idx, curr_start, curr_sample = samples_with_metadata[i]
                next_idx, next_start, next_sample = samples_with_metadata[i + 1]
                curr_end = curr_start + curr_sample['r_s'].shape[0]

                if curr_end != next_start:
                    print(f"  ⚠️  WARNING: Gap detected between chunks!")
                    print(f"      Chunk {curr_idx}: frames {curr_start}-{curr_end}")
                    print(f"      Chunk {next_idx}: frames {next_start}-{next_start + next_sample['r_s'].shape[0]}")
                    print(f"      Gap size: {next_start - curr_end} frames")
                    has_gap = True

            if has_gap:
                print(f"  ⏭️  Skipping group {group_idx} due to non-consecutive chunks")
                continue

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

            ### Decode the latent into image (with batch processing)
            img_recon = []
            num_frames = r_s.shape[0]

            # # Debug: print shapes
            # print(f"    r_s.shape: {r_s.shape}, s_r.shape: {s_r.shape}")
            # # Debug: print shapes of r_s_app_0 and r_s_refvid0
            # if args.use_relative_latent:
            #     print(f"    r_s_app_0.shape: {r_s_app_0.shape}, r_s_refvid0.shape: {r_s_refvid0.shape}")
            # # r_s.shape: torch.Size([60, 1024]), s_r.shape: torch.Size([1, 1024])
            # # r_s_app_0.shape: torch.Size([1, 1024]), r_s_refvid0.shape: torch.Size([1024])

            # Process frames in batches
            for batch_start in range(0, num_frames, args.batch_size):
                batch_end = min(batch_start + args.batch_size, num_frames)
                batch_size_now = batch_end - batch_start
                r_s_batch = r_s[batch_start:batch_end].cuda()  # (batch_size, latent_dim)

                if args.use_relative_latent:
                    # Expand s_r to match batch size: (1, 1024) -> (batch_size, 1024)
                    s_r_batch = s_r.expand(batch_size_now, -1)
                    r_s_app_0_batch = r_s_app_0.expand(batch_size_now, -1)
                    r_s_refvid0_batch = r_s_refvid0.unsqueeze(0).expand(batch_size_now, -1).cuda()
                    s_r_d_batch = s_r_batch + r_s_batch + r_s_app_0_batch - r_s_refvid0_batch
                else:
                    # Expand s_r to match batch size: (1, 1024) -> (batch_size, 1024)
                    s_r_batch = s_r.expand(batch_size_now, -1)
                    s_r_d_batch = s_r_batch + r_s_batch

                # Expand s_r_feats to match batch size
                s_r_feats_batch = [feat.expand(batch_size_now, -1, -1, -1) for feat in s_r_feats]

                # Decode the batch
                if args.lia_version == "LIA_X":
                    img_recon_batch = model.motion_autoencoder.dec(s_r_d_batch, alpha = None, feats = s_r_feats_batch)
                else:
                    img_recon_batch, _ = model.motion_autoencoder.dec(s_r_d_batch, alpha = None, feats = s_r_feats_batch)

                img_recon.append(img_recon_batch)

                # Clean up batch memory
                del r_s_batch, s_r_batch, s_r_d_batch, img_recon_batch, s_r_feats_batch

            # Concatenate all batches and frames from this sample and move to CPU immediately
            vid_tensor_sample = torch.cat(img_recon, dim=0).detach().clamp(-1, 1).cpu()
            if args.selection_method == "all":
                all_frames.append(vid_tensor_sample)
                all_audio.append(audio)
            else:
                save_queue.put((vid_tensor_sample, audio, save_video_path_now.replace('.mp4', f'_{idx:05d}.mp4'), opt.fps, opt.sampling_rate))

            # Clean up GPU memory
            del img_recon

        if args.selection_method == "all":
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

            # Enqueue for background saving (tensors already on CPU)
            save_queue.put((vid_tensor, audio_combined, save_video_path_now, opt.fps, opt.sampling_rate))
            print(f"📤 Enqueued {save_video_path_now} for saving (GPU can continue...)")

            # Clean up
            del vid_tensor, audio_combined, all_frames, all_audio
        torch.cuda.empty_cache()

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

    # Wait for all videos to be saved
    print("\n⏳ Waiting for all videos to be saved...")
    save_queue.join()  # Wait for all tasks to complete
    save_queue.put(None)  # Send poison pill to stop worker
    saver_thread.join()  # Wait for thread to finish
    print("✅ All videos saved!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Validate dataset by creating a sample video')
    parser.add_argument('dataset', type=str,
                       choices=['RAVDESS', 'HDTF', 'TFHP', 'Hallo3',
                               'TheSkinDeepListening', 'TheSkinDeepTalking',
                               'PsychologyIsListening', 'PsychologyIsTalking',
                               'AmplifyMeHubListening', 'AmplifyMeHubTalking',
                               'TheWellnessTheoryListening', 'TheWellnessTheoryTalking',
                               'InterviewV1Talking', 'InterviewV3Talking', 'InterviewV1Listening',
                               'SeamlessV1Listening', 'SeamlessV2Listening', 
                               'SeamlessV1Talking', 'SeamlessV3Talking',
                               'SeamlessV3Listening', 'SeamlessV3TinyListening', 'SeamlessV3SmallListening',
                               'SeamlessV3SmallToSamAltmanListening', 'EurieListening',
                               'PhilHellmuthTalking', 'PhilHellmuthListening', 'AllNoSmileListening',
                               'RealTalkListening',
                               'CatherineMccordTalking', 'ChloeTingTalking', 'ChristiLukasiakTalking',
                               'GeorgiaHassaratiTalking', 'IsabelTimermanTalking', 'JamieHessTalking',
                               'JessicaWeissTalking'
                               ],
                       help='Dataset name (RAVDESS, HDTF, TFHP, Hallo3, TheSkinDeepListening, '
                            'TheSkinDeepTalking, PsychologyIsListening, PsychologyIsTalking, '
                            'AmplifyMeHubListening, AmplifyMeHubTalking, '
                            'TheWellnessTheoryListening, TheWellnessTheoryTalking, '
                            'InterviewV1Talking, InterviewV3Talking, InterviewV1Listening, '
                            'SeamlessV1Listening, SeamlessV2Listening, '
                            'SeamlessV1Talking, SeamlessV3Talking, '
                            'SeamlessV3Listening, SeamlessV3TinyListening, SeamlessV3SmallListening, '
                            'SeamlessV3SmallToSamAltmanListening, EurieListening, '
                            'PhilHellmuthTalking, PhilHellmuthListening, AllNoSmileListening, RealTalkListening, '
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
    parser.add_argument('--curr_window_size', type=int, default=50,
                       help='Number of frames in the current window (default: 50)')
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
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for decoding frames (default: 1). Increase to speed up processing if GPU memory allows.')
    args = parser.parse_args()

    if args.output is None:
        args.output = f"./dataset_validation_{args.lia_version}/{args.dataset}/{args.split}"
        os.makedirs(args.output, exist_ok=True)

    main(args)
