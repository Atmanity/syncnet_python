import os, shutil
import torch
import torch.nn.functional as F
import pandas as pd
from glob import glob
from pathlib import Path
from tools.deprecated.behavior.common_paths import (
    lia_version as LIA_VERSION,
    REF_IMAGE_DIR as REF_IMAGE_DIR,
    neutral_pose_csv as NEUTRAL_POSE_CSV,
    shapes_dir as SHAPES_DIR,
    similarity_dir as SIMILARITY_DIR,
)

def load_shapes(shape_dir):
    shape_paths = sorted(glob(f"{shape_dir}/*.pth"))
    return {Path(p).stem: torch.load(p)["r_s"].mean(0) for p in shape_paths}

def analyze_similarity():
    df = pd.read_csv(NEUTRAL_POSE_CSV)
    pid_to_image = dict(zip(df["participant_id"], df["image_path"]))
    shapes = load_shapes(SHAPES_DIR)
    influencer_list = [
        "PhilHellmuth",
        "JamieHess",
        "ChristiLukasiak",
        "JessicaWeiss",
        "GeorgiaHassarati",
        "IsabelTimerman",
        "CatherineMccord",
    ]

    for avatar in influencer_list:
        ref_latent_files = sorted((REF_IMAGE_DIR / avatar).glob("*.pth"))
        if not ref_latent_files:
            print(f"[WARN] no latent for {avatar}")
            continue

        ref_path = ref_latent_files[-1]
        ref_latent = torch.load(ref_path)["r_s"].mean(0)
        cosine_dict = {
            pid: F.cosine_similarity(ref_latent, shape, dim=0).item()
            for pid, shape in shapes.items()
        }
        sorted_keys = sorted(cosine_dict, key=cosine_dict.get, reverse=True)
        num_sample = 20
        # Option 1: Uniformly sample from the sorted keys to explore the effect of face shape similarity
        # sampled_keys = sorted_keys[::max(1, len(sorted_keys)//num_sample)]
        # Option 2: Sample the num_sample keys with the highest similarity scores
        sampled_keys = sorted_keys[:num_sample]

        dst_root = SIMILARITY_DIR
        dst_dir = dst_root / avatar
        shutil.rmtree(dst_dir, ignore_errors=True)
        os.makedirs(dst_dir, exist_ok=True)

        for i, pid in enumerate(sampled_keys):
            img_path = pid_to_image.get(pid)
            if not img_path or not Path(img_path).exists():
                continue
            score = cosine_dict[pid]
            save_path = dst_dir / f"{i:02d}_{pid}_{score:.4f}.png"
            shutil.copy(img_path, save_path)

        ref_img_path = ref_path.with_suffix(".png").as_posix().replace(f"latents_{LIA_VERSION}/", "")
        if Path(ref_img_path).exists():
            shutil.copy(ref_img_path, dst_dir / f"{avatar}.png")
        print(f"[{avatar}] saved {len(sampled_keys)} samples → {dst_dir}")

if __name__ == "__main__":
    analyze_similarity()