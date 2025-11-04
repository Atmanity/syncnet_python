# Prepare the text files for the test assets
# cd data/behavior_control/influencer_v1/; ls -1 ref_image/*/*.png > ref_image_list.txt
# cd data/behavior_control/influencer_v1/; ls -1 ref_video/*/*/*.mp4 > ref_video_list.txt
#
# Example for the original FLOAT's LIA:
# PYTHONPATH=./ python tools/prepare_test_assets.py \
#   --ref_img_list_txt data/behavior_control/influencer_v1/ref_image_list.txt \
#   --ref_vid_list_txt data/behavior_control/influencer_v1/ref_video_list.txt
# Example for LIA_v3:
# PYTHONPATH=./ python tools/prepare_test_assets.py \
#   --ref_img_list_txt data/behavior_control/influencer_v1/ref_image_list.txt \
#   --ref_vid_list_txt data/behavior_control/influencer_v1/ref_video_list.txt
#   --lia_version LIA_v3 \
#   --lia_path checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth
# Example for LIA_v4:
# PYTHONPATH=./ python tools/prepare_test_assets.py \
#   --ref_img_list_txt data/behavior_control/influencer_v1/ref_image_list.txt \
#   --ref_vid_list_txt data/behavior_control/influencer_v1/ref_video_list.txt \
#   --lia_version LIA_v4 \
#   --lia_path data/checkpoints/lia_v4.pth
# Example for LIA-X:
# PYTHONPATH=./ python tools/prepare_test_assets.py --lia_version LIA_X --lia_path checkpoints/lia-x.pt


from generate import DataProcessor, InferenceOptions
import torch
from loguru import logger
import argparse
import numpy as np
import cv2
from typing import List
from pathlib import Path
import os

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

def get_save_path(ref_path, lia_version, save_dir):
    """
    Get the save path for the test assets
    ref_path: /path/to/ref_img.png or /path/to/ref_img.jpg or /path/to/ref_vid.mp4
    save_dir: /path/to/save_dir
    """
    if save_dir is not None:
        save_path = Path(save_dir) / Path(ref_path).name.replace(".png", ".pth").replace(".jpg", ".pth").replace(".mp4", ".pth")
        return save_path
    else:
        if ref_path.endswith(".png") or ref_path.endswith(".jpg"):
            # /path/to/ref_img/{Identity name}/*.jpg or /path/to/ref_img/{Identity name}/*.png
            save_path = Path(ref_path).parent.parent.parent / f"latents_{lia_version}" / Path(ref_path).parent.parent.name/ Path(ref_path).parent.name / Path(ref_path).name.replace(".png", ".pth").replace(".jpg", ".pth")
            return save_path
        elif ref_path.endswith(".mp4"):
            # /path/to/ref_video/[listening|talking]/{Identity name}/*.mp4
            # save_path = Path(ref_path).parent.parent.parent.parent / f"latents_{lia_version}" / Path(ref_path).parent.parent.parent.name/ Path(ref_path).parent.parent.name / Path(ref_path).parent.name / Path(ref_path).name.replace(".mp4", ".pth")
            save_path = Path(f"latents_{lia_version}") / Path(ref_path).name.replace(".mp4", ".pth")
            return save_path
        else:
            raise ValueError(f"Unsupported file extension: {ref_path}")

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

    ### Prepare reference image
    dummy_audio_path = "assets/aud-sample-vs-1.wav"
    for rel_ref_img_path in opt.ref_img_list:
        # ref_img_path = os.path.join("data", "behavior_control", "influencer_v1", rel_ref_img_path)
        # ref_img_path = os.path.join("data", "behavior_control", "influencer_v1_mini", rel_ref_img_path)
        ref_img_path = os.path.join(opt.ref_img_root, rel_ref_img_path)
        save_path = get_save_path(ref_img_path, opt.lia_version, opt.save_dir)
        data, _ = data_processor.preprocess(
            ref_img_path,
            dummy_audio_path,
            no_crop=opt.no_crop
        )
        s = data['s'].to(opt.device)
        with torch.no_grad():
            if opt.lia_version == "LIA_X":
                s_r, _, s_r_feats = motion_autoencoder.enc(s, input_target=None)
                r_s_lambda = motion_autoencoder.enc.enc_r2t(s_r)
                r_s = motion_autoencoder.dec.direction(r_s_lambda)
            else:
                s_r, _, s_r_feats = motion_autoencoder.enc(s, input_target=None)
                r_s_lambda = motion_autoencoder.enc.fc(s_r)
                r_s = motion_autoencoder.dec.direction(r_s_lambda)
            data_inference = {
                's_r': s_r.cpu(), # (1, 512) or (1, 1024) if LIA_X
                's_r_feats': [f.cpu() for f in s_r_feats], # [(1, C1, H1, W1), (1, C2, H2, W2), ...]
                'r_s': r_s.cpu(), # (1, 512) or (1, 1024) if LIA_X
                'alpha': r_s_lambda.cpu() # (1, 20) or (1, 40) if LIA_X
            }
            os.makedirs(save_path.parent, exist_ok=True)
            torch.save(data_inference, save_path)
            logger.info(f"s_r: {s_r.shape}, r_s: {r_s.shape}, alpha: {r_s_lambda.shape}")
            logger.info(f"Saved latents of {ref_img_path} to {save_path}")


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
    cnt_error = 0
    for idx, rel_ref_vid_path in enumerate(opt.ref_vid_list):
        # ref_vid_path = os.path.join("data", "behavior_control", "influencer_v1", rel_ref_vid_path)
        # ref_vid_path = os.path.join("data", "behavior_control", "influencer_v1_mini", rel_ref_vid_path)
        try:
            ref_vid_path = rel_ref_vid_path
            save_path = get_save_path(ref_vid_path, opt.lia_version, opt.save_dir)
            print(f"ref_vid_path: {ref_vid_path}")
            ref_vid = process_video(
                ref_vid_path,
                no_crop=opt.no_crop,
                max_frames=150
            ).to(opt.device)  # (T, 3, H, W)
            with torch.no_grad():
                ref_vid_x_r_lambda_all = []
                r_s_all = []
                for idx_batch, batch in enumerate(torch.split(ref_vid, opt.inference_batch_size, dim=0)):
                    if opt.lia_version == "LIA_X":
                        s_r, _, _ = motion_autoencoder.enc(batch, input_target=None)
                        ref_vid_x_r_lambda = motion_autoencoder.enc.enc_r2t(s_r) # (T, 40)
                        r_s = motion_autoencoder.dec.direction(ref_vid_x_r_lambda)
                    else:
                        s_r, _, _ = motion_autoencoder.enc(batch, input_target=None)
                        ref_vid_x_r_lambda = motion_autoencoder.enc.fc(s_r) # (T, 20)
                        r_s = motion_autoencoder.dec.direction(ref_vid_x_r_lambda)
                    r_s_all.append(r_s.cpu())
                    ref_vid_x_r_lambda_all.append(ref_vid_x_r_lambda.cpu())
                    logger.info(f"Processed batch {idx_batch} / {len(torch.split(ref_vid, opt.inference_batch_size, dim=0))}")
                r_s_all = torch.cat(r_s_all, dim=0).cpu()
                ref_vid_x_r_lambda_all = torch.cat(ref_vid_x_r_lambda_all, dim=0).cpu()
                data_inference = {
                    'r_s': r_s_all,
                    'alpha': ref_vid_x_r_lambda_all
                }
                os.makedirs(save_path.parent, exist_ok=True)
                torch.save(data_inference, save_path)
                logger.info(f"ref_vid: {ref_vid.shape}, ref_vid_x_r_lambda_all: {ref_vid_x_r_lambda_all.shape}")
                logger.info(f"Saved latents of {ref_vid_path} to {save_path}")
        except Exception as e:
            logger.error(f"Error processing {ref_vid_path}: {e}")
            cnt_error += 1
            continue
    logger.info(f"Total error: {cnt_error}")

if __name__ == "__main__":

    # Create InferenceOptions and add our custom arguments
    opt_parser = InferenceOptions()
    parser = opt_parser.initialize(argparse.ArgumentParser())

    parser.add_argument("--inference_batch_size", type=int, default=16)
    parser.add_argument("--ref_img_list_txt", type=str, default=None)
    parser.add_argument("--ref_img_root", type=str, default="")
    parser.add_argument("--ref_vid_list_txt", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=None)

    # Parse arguments
    opt = parser.parse_args()

    # Set required attributes
    opt.rank, opt.ngpus = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(opt.save_dir, exist_ok=True)

    # Set reference image and audio path
    if opt.ref_img_list_txt is not None:
        opt.ref_img_list = [line.strip() for line in open(opt.ref_img_list_txt, 'r')]
    else:
        opt.ref_img_list = []

    if opt.ref_vid_list_txt is not None:
        opt.ref_vid_list = [line.strip() for line in open(opt.ref_vid_list_txt, 'r')]
    else:
        opt.ref_vid_list = []

    # opt.ref_img_list = [
    #     "data/behavior_control/influencer_v1/ref_image/PhilHellmuth/phil_512x512.png"
    # ]
    # opt.ref_vid_list = [
    #     "data/behavior_control/influencer_v1/ref_video/talking/PhilHellmuth/phil_meeting_4_shot_001_056_face0_spk1_seg000_talking__01.mp4"
    # ]

    logger.info(opt)

    main(opt)
