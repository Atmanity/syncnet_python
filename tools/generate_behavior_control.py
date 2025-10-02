# Example usage
# CUDA_VISIBLE_DEVICES=3 PYTHONPATH=./ python tools/generate_behavior_control.py \
#     --ckpt_path /home/ysuh/code/float_mingi/checkpoints/epoch_600_lr_5e-4_bs_256_HDTF_RAVDESS_Hallo3_alpha_std_speed10/600.pth \
#     --use_alpha_std --use_speed_mean --speed_mean_scale 10.0 \
#     --lia_version LIA_v3 \
#     --lia_path checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth \
#     --mode talking \
#     --exp_name tmp3

import argparse
import os
from generate import InferenceOptions, InferenceAgent, DataProcessor
from tqdm import tqdm
from float.utils import compute_alpha_stats
from pathlib import Path
import torch
import time
import random
from glob import glob
from loguru import logger

def get_latent_path(ref_path: str, lia_version: str) -> str:
    """
    Get the save path for the test assets
    ref_path: /path/to/ref_img.png or /path/to/ref_img.jpg or /path/to/ref_vid.mp4
    """
    if ref_path.endswith(".png") or ref_path.endswith(".jpg"):
        # /path/to/ref_img/{Identity name}/*.jpg or /path/to/ref_img/{Identity name}/*.png
        save_path = Path(ref_path).parent.parent.parent / f"latents_{lia_version}" / Path(ref_path).parent.parent.name/ Path(ref_path).parent.name / Path(ref_path).name.replace(".png", ".pth").replace(".jpg", ".pth")
        return save_path
    elif ref_path.endswith(".mp4"):
        # /path/to/ref_video/[listening|talking]/{Identity name}/*.mp4
        save_path = Path(ref_path).parent.parent.parent.parent / f"latents_{lia_version}" / Path(ref_path).parent.parent.parent.name/ Path(ref_path).parent.parent.name / Path(ref_path).parent.name / Path(ref_path).name.replace(".mp4", ".pth")
        return save_path
    else:
        raise ValueError(f"Unsupported file extension: {ref_path}")

def get_audio_list_ref_img_list_ref_vid_list(opt, influencer: str, mode: str) -> tuple:
    audio_list = sorted(glob(str(Path(opt.test_asset_root) / "audio" / influencer / "*.wav")))
    ref_img_list = sorted(glob(str(Path(opt.test_asset_root) / "ref_image" / influencer / "*.png"))) + sorted(glob(str(Path(opt.test_asset_root) / "ref_image" / influencer / "*.jpg")))
    ref_vid_list = sorted(glob(str(Path(opt.test_asset_root) / "ref_video" / mode / influencer / "*.mp4")))
    return audio_list, ref_img_list, ref_vid_list

class BehaviorControlInferenceAgent(InferenceAgent):

    @torch.no_grad()
    def run_inference_from_latent(
        self,
        res_video_path: str,
        data_inference: dict,
        a_cfg_scale: float    = 2.0,
        r_cfg_scale: float    = 1.0,
        e_cfg_scale: float    = 1.0,
        emo: str             = 'S2E',
        nfe: int            = 10,
        seed: int            = 25,
        verbose: bool         = False,
        save_latent: bool     = False,
        alpha_dict: dict = None
    ) -> str:

        if verbose: print(f"> [Done] Preprocess.")

        # inference
        torch.cuda.synchronize()
        start_time = time.time()
        output = self.G.inference_from_latent(
            data         = data_inference,
            a_cfg_scale = a_cfg_scale,
            r_cfg_scale = r_cfg_scale,
            e_cfg_scale = e_cfg_scale,
            emo         = emo,
            nfe         = nfe,
            seed        = seed,
            alpha_dict  = alpha_dict
        )
        d_hat = output['d_hat']
        if save_latent:
            r_d = output['r_d']
        torch.cuda.synchronize()
        print(f"inference took: {time.time() - start_time} sec", flush=True)

        res_video_path = self.save_video(d_hat, res_video_path, data_inference['audio_path'], None, None)
        if save_latent:
            latent_path = res_video_path.replace(".mp4", "_latent.pt")
            torch.save(r_d.cpu(), latent_path)
        if verbose:
            print(f"> [Done] result saved at {res_video_path}")
            if save_latent:
                print(f"> [Done] latent saved at {latent_path}")
        return res_video_path

if __name__ == '__main__':

    # Create InferenceOptions and add our custom arguments
    opt_parser = InferenceOptions()
    parser = opt_parser.initialize(argparse.ArgumentParser())

    # Add batch processing arguments
    parser.add_argument("--test_asset_root", type=str, default="data/behavior_control/influencer_v1",
                        help="Root directory of the test assets")
    parser.add_argument("--exp_name", type=str, required=True, help="Experiment name to save the results")
    # Parse arguments
    opt = parser.parse_args()

    # Set required attributes
    opt.rank, opt.ngpus = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    opt.res_dir = Path("results") / "behavior_control" / Path(opt.test_asset_root).stem / opt.exp_name / opt.mode
    logger.info(f"Overwriting results directory to {opt.res_dir}")

    # Create output directory if it doesn't exist
    os.makedirs(opt.res_dir, exist_ok=True)

    # Initialize the inference agent
    agent = BehaviorControlInferenceAgent(opt)

    influencer_list = [
        "CatherineMccord",
        "ChloeTing",
        "ChristiLukasiak",
        "GeorgiaHassarati",
        "IsabelTimerman",
        "JamieHess",
        "JessicaWeiss",
        "PhilHellmuth",
        "EyebrowsMan",
    ]
    logger.info(f"test_asset_root: {opt.test_asset_root}")
    logger.info(f"Running inference for {opt.exp_name} with {opt.mode} mode")
    logger.info(f"Results will be saved to {opt.res_dir}")
    logger.info("=" * 50)

    # Process each video ID
    successful = 0
    failed = 0

    for influencer in influencer_list:
        # Get audio, reference image, and reference video lists for the influencer
        audio_list, ref_img_list, ref_vid_list = get_audio_list_ref_img_list_ref_vid_list(opt, influencer, opt.mode)

        # logger.info(f"audio_list: {audio_list}")
        # logger.info(f"ref_img_list: {ref_img_list}")
        # logger.info(f"ref_vid_list: {ref_vid_list}")

        # All combinations of audio, reference image, and reference video
        cnt = 0
        for audio_path in audio_list:
            a = agent.data_processor.default_aud_loader(audio_path).unsqueeze(0)
            for ref_img_path in ref_img_list:
                # Get data inference from reference image
                latent_path = get_latent_path(ref_img_path, opt.lia_version)
                data_inference = torch.load(latent_path)
                data_inference['a'] = a.to(opt.device)
                data_inference['s_r'] = data_inference['s_r'].to(opt.device)
                data_inference['r_s'] = data_inference['r_s'].to(opt.device)
                data_inference['s_r_feats'] = [f.to(opt.device) for f in data_inference['s_r_feats']]
                data_inference['audio_path'] = audio_path
                for ref_vid_path in ref_vid_list:

                    # Generate output video path
                    res_video_path = str(Path(opt.res_dir) / influencer / Path(ref_img_path).stem / Path(audio_path).stem / Path(ref_vid_path).stem) + ".mp4"
                    os.makedirs(Path(res_video_path).parent, exist_ok=True)
                    logger.info(f"res_video_path: {res_video_path}")

                    # Get alpha_dict from reference video
                    latent_path = get_latent_path(ref_vid_path, opt.lia_version)
                    latents = torch.load(latent_path)
                    alpha_dict = compute_alpha_stats(latents['alpha'], device=opt.device)
                    # logger.info("alpha dict:")
                    # for key, value in alpha_dict.items():
                    #     logger.info(f"  {key}: {value.shape}")
                    logger.info(f"\n[{cnt + 1}/{len(audio_list) * len(ref_img_list) * len(ref_vid_list)}] Processing audio ID: {audio_path}")

                    logger.info(f"  Reference: {ref_img_path}")
                    logger.info(f"  Audio: {audio_path}")
                    logger.info(f"  Output: {res_video_path}")
                    logger.info("-" * 50)
                    cnt += 1

                    try:
                        # Run inference for this combination
                        agent.run_inference_from_latent(
                            res_video_path,
                            data_inference,
                            a_cfg_scale = opt.a_cfg_scale,
                            r_cfg_scale = opt.r_cfg_scale,
                            e_cfg_scale = opt.e_cfg_scale,
                            emo         = opt.emo,
                            nfe         = opt.nfe,
                            seed        = opt.seed,
                            verbose     = True,
                            save_latent = opt.save_latent,
                            alpha_dict = alpha_dict
                        )
                        logger.info(f"  ✓ Successfully generated: {res_video_path}")
                        successful += 1
                    except Exception as e:
                        logger.info(f"  ✗ Error processing {ref_vid_path}: {str(e)}")
                        failed += 1
                        continue
                
                # null reference video    
                try:
                    # Generate output video path
                    res_video_path = str(Path(opt.res_dir) / influencer / Path(ref_img_path).stem / Path(audio_path).stem / "null.mp4")
                    os.makedirs(Path(res_video_path).parent, exist_ok=True)
                    logger.info(f"res_video_path: {res_video_path}")

                    # Run inference
                    agent.run_inference_from_latent(
                        res_video_path,
                        data_inference,
                        a_cfg_scale = opt.a_cfg_scale,
                        r_cfg_scale = opt.r_cfg_scale,
                        e_cfg_scale = opt.e_cfg_scale,
                        emo         = opt.emo,
                        nfe         = opt.nfe,
                        seed        = opt.seed,
                        verbose     = True,
                        save_latent = opt.save_latent,
                        alpha_dict = None
                    )
                    logger.info(f"  ✓ Successfully generated: {res_video_path}")
                    successful += 1
                except Exception as e:
                    logger.info(f"  ✗ Error processing null reference video: {str(e)}")
                    failed += 1
                    continue

    logger.info(f"\n" + "=" * 50)
    logger.info("Batch processing completed!")
    logger.info(f"Successfully processed: {successful}")
    logger.info(f"Failed: {failed}")
