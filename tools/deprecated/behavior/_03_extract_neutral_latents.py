import torch
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import os
from glob import glob
from generate import DataProcessor, InferenceOptions
from float.models.generator import Generator
from tools.deprecated.behavior.common_paths import (
    lia_path as LIA_PATH,
    neutral_pose_csv as NEUTRAL_POSE_CSV,
    neutral_pose_frames_dir as NEUTRAL_POSE_FRAMES_DIR,
    shapes_dir as SHAPES_DIR,
)

def extract_neutral_latents():
    opt = InferenceOptions().parse()
    data_processor = DataProcessor(opt)
    dummy_audio = "assets/aud-sample-vs-1.wav"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state_dict = torch.load(LIA_PATH)
    mae = Generator(size=512, style_dim=512, motion_dim=20)
    mae.load_state_dict({k.replace("motion_autoencoder.", ""): v
                         for k, v in state_dict.items()
                         if k.startswith("motion_autoencoder.")})
    mae.to(device).eval()

    # df = pd.read_csv(NEUTRAL_POSE_CSV)
    ref_img_list = sorted(glob(str(NEUTRAL_POSE_FRAMES_DIR / "nanobanana_cropped" / "*.png")))
    os.makedirs(SHAPES_DIR, exist_ok=True)

    # for _, row in tqdm(df.iterrows(), total=len(df)):
    #     ref_img = row["image_path"]
    for ref_img in tqdm(ref_img_list):
        print(ref_img)
        save_path = Path(SHAPES_DIR) / f"{Path(ref_img).stem}.pth"
        data, _ = data_processor.preprocess(ref_img, dummy_audio, no_crop=True)
        s = data["s"].to(device)
        with torch.no_grad():
            s_r, _, s_r_feats = mae.enc(s, input_target=None)
            r_s_lambda = mae.enc.fc(s_r)
            r_s = mae.dec.direction(r_s_lambda)
            data_inf = {
                "s_r": s_r.cpu(),
                "s_r_feats": [f.cpu() for f in s_r_feats],
                "r_s": r_s.cpu(),
                "alpha": r_s_lambda.cpu()
            }
            torch.save(data_inf, save_path)
    print(f"Saved neutral latents to {SHAPES_DIR}")

if __name__ == "__main__":
    extract_neutral_latents()