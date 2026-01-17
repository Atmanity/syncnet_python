import os
import sys
import argparse
import pandas as pd
import torch
import yaml
from tqdm import tqdm
from types import SimpleNamespace
import cv2
import time
from pathlib import Path

# Add root to path to import generate.py
sys.path.append(os.getcwd())

from generate import DataProcessor, InferenceAgent, InferenceOptions

class InfereAgentForEval(InferenceAgent):
    def __init__(
        self,
        opt: InferenceOptions
    ):
        super().__init__(opt)

    def run_inference_over_combinations(
        self,
        input_csv: str,
        # data_root: str,
        video_index: pd.DataFrame = None,
        all_latents: torch.Tensor = None,
        smirk_feats_root: str = None,
        no_crop: bool = False,
    ) -> None:
        df = pd.read_csv(input_csv)
        # Iterate over combinations, grouped by reference image
        for ref_img_path, group in tqdm(df.groupby('RefImagePath'), total=len(df)):
            print(f"Processing reference image: {ref_img_path}")
            # s = self.data_processor.default_img_loader(os.path.join(data_root, ref_img_path))
            s = self.data_processor.default_img_loader(ref_img_path)
            if not no_crop:
                s = self.data_processor.process_img(s)
                # s = self.process_img_insightface(s, use_padding=False)  # same as training data
            s = self.data_processor.transform(image=s)['image'].unsqueeze(0)

            for idx, row in tqdm(group.iterrows(), total=len(group)):
                print("=" * 50)
                print("Ref Image Path: ", row['RefImagePath'])
                print("Ref Video Path: ", row['RefVideoPath'])
                print("Audio Path: ", row['AudioPath'])
                print("Output Video Path: ", row['OutputVideoPath'])
                print("=" * 50)

                dataset = row['Dataset']
                audio_path = row['AudioPath']
                ref_vid_path = row['RefVideoPath']
                # ref_vid_path = row['RefVideoPath'].split(dataset)[1][1:]  # relative path to dataset to match with video_index
                output_video_path = row['OutputVideoPath']

                a = self.data_processor.default_aud_loader(audio_path).unsqueeze(0)

                if self.opt.num_ref_frames > 0:
                    start_idx, end_idx = video_index[video_index['VideoPath'] == ref_vid_path]['StartIdx'].values[0], video_index[video_index['VideoPath'] == ref_vid_path]['EndIdx'].values[0]
                    ref_r_s_lia = all_latents[start_idx:end_idx]
                    ref_r_s_lia = ref_r_s_lia[:self.opt.num_ref_frames, :].unsqueeze(0) # (1, num_ref_frames, 512)

                    smirk_feats_path = Path(smirk_feats_root) / (Path(ref_vid_path).stem + '_smirk_feats.pth')
                    ref_r_s_3d = self.data_processor.process_3d_feats(smirk_feats_path)
                    if ref_r_s_3d.ndim == 2:
                        ref_r_s_3d = ref_r_s_3d.unsqueeze(0)
                    ref_r_s_3d = ref_r_s_3d[:, :self.opt.num_ref_frames]  # (1, num_ref_frames, 56)

                    if self.opt.use_3d_feats == 'none':
                        ref_r_s = ref_r_s_lia
                    elif self.opt.use_3d_feats == 'replace':
                        ref_r_s = ref_r_s_3d
                    elif self.opt.use_3d_feats == 'concat':
                        ref_r_s = torch.cat([ref_r_s_lia, ref_r_s_3d], dim=-1)
                    else:
                        raise ValueError(f"Invalid use_3d_feats: {self.opt.use_3d_feats}")
                else:
                    ref_r_s = None

                torch.cuda.synchronize()
                start_time = time.time()
                output = self.G.inference(
                    data         = {
                        's': s,
                        'a': a,
                        'ref_r_s': ref_r_s,
                    },
                    a_cfg_scale = self.opt.a_cfg_scale,
                    r_cfg_scale = self.opt.r_cfg_scale,
                    e_cfg_scale = self.opt.e_cfg_scale,
                    ref_cfg_scale = self.opt.ref_cfg_scale,
                    emo         = None,
                    nfe         = self.opt.nfe,
                    seed        = self.opt.seed
                )
                d_hat = output['d_hat']
                torch.cuda.synchronize()
                print(f"inference took: {time.time() - start_time} sec", flush=True)

                os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
                # res_video_path = self.save_video(d_hat, output_video_path, os.path.join(data_root, audio_path), None, None)
                res_video_path = self.save_video(d_hat, output_video_path, audio_path, None, None)
                print(f"Saved video to {res_video_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_csv', type=str, required=True, help='Path to combination CSV')
    parser.add_argument('--latents_path', type=str, required=True, help='Path to consolidated latents .pth file')
    parser.add_argument('--latents_index_csv', type=str, required=True, help='Path to latents index CSV file')
    parser.add_argument('--smirk_feats_root', type=str, help='Path to smirk feats root')
    parser.add_argument('--use_3d_feats', type=str, default='none', choices=['replace', 'concat', 'none'], help='how to use 3dmm features')
    parser.add_argument('--norm_3d_feats', action='store_true', help='normalize 3dmm features')
    # parser.add_argument('--data_root', type=str, default=None, help='Root directory where data is stored')
    parser.add_argument('--ckpt_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--model_config', type=str, default=None, help='Path to model config (optional)')
    parser.add_argument('--output_dir', type=str, default='results', help='Global output directory')
    # Inference parameters
    parser.add_argument('--wav2vec_sec', type=float, default=3.0)
    parser.add_argument('--num_ref_frames', type=int, default=125)
    parser.add_argument('--a_cfg_scale', type=float, default=2.0)
    parser.add_argument('--r_cfg_scale', type=float, default=1.0)
    parser.add_argument('--e_cfg_scale', type=float, default=1.0)
    parser.add_argument('--ref_cfg_scale', type=float, default=1.0)
    parser.add_argument('--no_crop', action='store_true', help='Disable cropping')
    parser.add_argument('--nfe', type=int, default=10)
    parser.add_argument('--seed', type=int, default=25)
    parser.add_argument('--gpu', type=int, default=0, help='GPU index')
    args = parser.parse_args()

    # Setup Options
    opt = InferenceOptions().parse([])
    opt.ckpt_path = args.ckpt_path
    opt.a_cfg_scale = args.a_cfg_scale
    opt.r_cfg_scale = args.r_cfg_scale
    opt.e_cfg_scale = args.e_cfg_scale
    opt.ref_cfg_scale = args.ref_cfg_scale
    opt.wav2vec_sec = args.wav2vec_sec
    opt.num_ref_frames = args.num_ref_frames
    opt.nfe = args.nfe
    opt.seed = args.seed
    opt.res_dir = args.output_dir
    opt.rank = args.gpu
    opt.no_crop = args.no_crop
    opt.use_3d_feats = args.use_3d_feats
    opt.norm_3d_feats = args.norm_3d_feats
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Initialize Agent
    print(f"Loading model from {opt.ckpt_path} on GPU {opt.rank}...")
    agent = InfereAgentForEval(opt)

    if opt.num_ref_frames > 0:
        # Load Latents
        print(f"Loading latents from {args.latents_path}...")
        all_latents = torch.load(args.latents_path, map_location='cpu')
        print(f"Loaded latents shape: {all_latents.shape}")
        # Load Index
        video_index = pd.read_csv(args.latents_index_csv)
    else:
        all_latents = None
        video_index = None
    # Run Inference
    # agent.run_inference_over_combinations(args.input_csv, args.data_root, video_index, all_latents, args.smirk_feats_root, opt.no_crop)
    agent.run_inference_over_combinations(args.input_csv, video_index, all_latents, args.smirk_feats_root, opt.no_crop)


if __name__ == "__main__":
    main()
