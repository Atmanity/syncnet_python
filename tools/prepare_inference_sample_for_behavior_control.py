# Example for the original FLOAT's LIA:
# PYTHONPATH=./ python tools/prepare_inference_sample_for_behavior_control.py
# Example for LIA_v3:
# PYTHONPATH=./ python tools/prepare_inference_sample_for_behavior_control.py --lia_version LIA_v3 --lia_path checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth
# Example for LIA_v4:
# PYTHONPATH=./ python tools/prepare_inference_sample_for_behavior_control.py --lia_version LIA_v4 --lia_path data/checkpoints/lia_v4.pth
# Example for LIA-X:
# PYTHONPATH=./ python tools/prepare_inference_sample_for_behavior_control.py --lia_version LIA_X --lia_path checkpoints/lia-x.pt


from generate import DataProcessor, InferenceOptions
import torch
from loguru import logger
import copy
import argparse
import numpy as np
import cv2
from typing import List

class VideoDataProcessor(DataProcessor):

    def default_video_loader(self, path: str) -> List[np.ndarray]:
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        cap.release()
        return frames

def main(opt):

    data_processor = VideoDataProcessor(opt)

    ### Load LIA model
    if opt.lia_version == "LIA_X":
        from float.models.LIA_X.generator import Generator
        motion_autoencoder = Generator(size = opt.input_size, motion_dim = opt.dim_m, scale=2)
        motion_autoencoder.load_state_dict(torch.load("checkpoints/lia-x.pt", weights_only=True), strict=True)
        logger.info(f"Rank {opt.rank}: Loaded LIA-X checkpoint from checkpoints/lia-x.pt")
    else:
        from float.models.generator import Generator
        motion_autoencoder = Generator(size = opt.input_size, style_dim = opt.dim_w, motion_dim = opt.dim_m)
        state_dict = torch.load(opt.lia_path)
        motion_autoencoder.load_state_dict({k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")})
        logger.info(f"Loaded LIA weights from {opt.lia_path}")
    logger.info("LIA version: " + opt.lia_version)
    motion_autoencoder.cuda()
    motion_autoencoder.eval()

    ### Prepare reference image and audio
    data, _ = data_processor.preprocess(opt.ref_img_path, opt.audio_path, no_crop=opt.no_crop)

    s = data['s'].to(opt.device)
    a = data['a']

    with torch.no_grad():
        if opt.lia_version == "LIA_X":
            s_r, _, s_r_feats = motion_autoencoder.enc(s, input_target=None)
            r_s_lambda = motion_autoencoder.enc.enc_r2t(s_r)
            r_s = motion_autoencoder.dec.direction(r_s_lambda)
        else:
            s_r, _, s_r_feats = motion_autoencoder.enc(s, input_target=None)
            r_s_lambda = motion_autoencoder.enc.fc(s_r)
            r_s = motion_autoencoder.dec.direction(r_s_lambda)

    # Phil Hellmuth example
    # s_r: torch.Size([1, 512])
    # a: torch.Size([1, 498579])
    # ref_video_0: torch.Size([150, 20])
    # ref_video_1: torch.Size([150, 20])

    logger.info(f"s_r: {s_r.shape},  a: {a.shape}, r_s: {r_s.shape}, r_s_lambda: {r_s_lambda.shape}")

    data_inference = {
        's_r': s_r.cpu(),
        's_r_feats': [f.cpu() for f in s_r_feats],
        'r_s': r_s.cpu(),
        'a': a.cpu(),
        'audio_path': opt.audio_path
    }

    def process_video(video_path, no_crop=False, max_frames=250):
        raw_frames = data_processor.default_video_loader(video_path)
        #
        processed_frames = []
        for f_index, f in enumerate(raw_frames):
            if not no_crop:
                f = data_processor.process_img(f)
            # image transform
            f_tensor = data_processor.transform(image=f)['image']  # (3, H, W)
            processed_frames.append(f_tensor)
            #
            if len(processed_frames) >= max_frames:
                break
        # (T, 3, H, W) stack and add batch dimension
        s_vid = torch.stack(processed_frames, dim=0)  # (T, 3, H, W)
        return s_vid

    ### Prepare reference videos
    for mode in ["talking", "listening"]:
        for idx, ref_vid_path in enumerate(opt.ref_vid_list[mode]):
            ref_vid = process_video(ref_vid_path, no_crop=opt.no_crop, max_frames=150).to(opt.device)  # (T, 3, H, W)
            with torch.no_grad():
                ref_vid_x_r_lambda_all = []
                for idx_batch, batch in enumerate(torch.split(ref_vid, opt.inference_batch_size, dim=0)):
                    if opt.lia_version == "LIA_X":
                        s_r, _, _ = motion_autoencoder.enc(batch, input_target=None)
                        ref_vid_x_r_lambda = motion_autoencoder.enc.enc_r2t(s_r) # (T, 40)
                    else:
                        s_r, _, _ = motion_autoencoder.enc(batch, input_target=None)
                        ref_vid_x_r_lambda = motion_autoencoder.enc.fc(s_r) # (T, 20)
                    logger.info(f"Processed batch {idx_batch} / {len(torch.split(ref_vid, opt.inference_batch_size, dim=0))}")
                    ref_vid_x_r_lambda_all.append(ref_vid_x_r_lambda)
                ref_vid_x_r_lambda_all = torch.cat(ref_vid_x_r_lambda_all, dim=0)
                data_inference[f"ref_video_{idx}"] = ref_vid_x_r_lambda_all.cpu()
                logger.info(f"ref_vid: {ref_vid.shape}, ref_vid_x_r_lambda_all: {ref_vid_x_r_lambda_all.shape}")

        save_path = f"data/behavior_control/data_inference_{mode}_{opt.lia_version}.pth"
        torch.save(data_inference, save_path)
        logger.info(f"Saved to {save_path}")

if __name__ == "__main__":

    # Create InferenceOptions and add our custom arguments
    opt_parser = InferenceOptions()
    parser = opt_parser.initialize(argparse.ArgumentParser())

    parser.add_argument("--inference_batch_size", type=int, default=16)

    # Parse arguments
    opt = parser.parse_args()

    # Set required attributes
    opt.rank, opt.ngpus = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Set reference image and audio path
    opt.ref_img_path = "data/behavior_control/influencer_v1/ref_image/PhilHellmuth/phil_512x512.png"
    opt.audio_path = "data/behavior_control/influencer_v1/audio/PhilHellmuth/happy.wav"
    opt.ref_vid_list = {
        "talking": [
            "data/behavior_control/influencer_v1/ref_video/talking/PhilHellmuth/phil_meeting_4_shot_001_008_face0_spk1_seg000_talking__02.mp4", # neutral
            "data/behavior_control/influencer_v1/ref_video/talking/PhilHellmuth/phil_meeting_4_shot_001_056_face0_spk1_seg000_talking__01.mp4", # smile
            "data/behavior_control/influencer_v1/ref_video/talking/PhilHellmuth/phil_meeting_4_shot_001_043_face0_spk1_seg000_talking.mp4", # body motion (forward <-> backward)
        ],
        "listening": [
            "data/behavior_control/influencer_v1/ref_video/listening/PhilHellmuth/phil_meeting_4_shot_001_003_face0_spk1_seg000_listening.mp4", # neutral
            "data/behavior_control/influencer_v1/ref_video/listening/PhilHellmuth/phil_meeting_4_shot_001_007_face0_spk1_seg000_listening__01.mp4", # smile
            "data/behavior_control/influencer_v1/ref_video/listening/PhilHellmuth/phil_meeting_4_shot_001_039_face0_spk1_seg000_listening.mp4", # nodding
        ]
    }
    logger.info(opt)

    main(opt)
