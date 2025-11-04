import torch
from collections import defaultdict
import os
from typing import List
from glob import glob
from pathlib import Path

def get_alpha_dict(latents, Q):
    """
    Compute motion behavior statistics from latent representations.

    Arguments:
        latents: (num_frame, 512) - motion latent vectors
        Q: (512, 20) - orthogonal transformation matrix
    Returns:
        dict: statistics including mean, std for alpha and speed
    """
    alpha = torch.matmul(latents, Q) # (num_frame, 20)
    alpha_speed = (alpha[1:,:] - alpha[:-1,:])
    alpha_dict = {
        "alpha_mean": alpha.mean(dim=0),
        "alpha_std": alpha.std(dim=0, unbiased=False),
        "speed_mean": alpha_speed.abs().mean(dim=0),
        "speed_std": alpha_speed.abs().std(dim=0, unbiased=False),
    }
    return alpha_dict

def get_ref_behaviors(
    Q: torch.tensor,
    motion_latents_list: torch.tensor = None,
):
    """
    Process one (identity, mode)-pair at a time to compute reference behavior statistics.

    This function takes N reference motions for a single (identity, mode)-pair and
    returns the aggregated behavior statistics for that specific pair.
    motion_latents_list is a list of motion latents for the target (identity, mode) pair.

    Arguments:
        Q: (512, 20) - orthogonal transformation matrix
        motion_latents_list: list of motion latents for one specific (identity, mode) pair,
                            where mode is "listening" or "talking", each (num_frame, 512)
    Returns:
        dict: behavior statistics where each row corresponds to one reference motion:
            - alpha_mean_list: (num_ref, 20) mean alpha values
            - alpha_std_list: (num_ref, 20) std alpha values
            - speed_mean_list: (num_ref, 20) mean alpha speeds
            - speed_std_list: (num_ref, 20) std alpha speeds
    """
    alpha_mean_list, alpha_std_list, speed_mean_list, speed_std_list = [], [], [], []
    for motion_latents in motion_latents_list:
        alpha_dict = get_alpha_dict(motion_latents, Q)
        alpha_mean_list.append(alpha_dict['alpha_mean'])
        alpha_std_list.append(alpha_dict['alpha_std'])
        speed_mean_list.append(alpha_dict['speed_mean'])
        speed_std_list.append(alpha_dict['speed_std'])
    ref_behavior = {
        "alpha_mean_list": torch.stack(alpha_mean_list, dim=0),  # (num_ref, 20)
        "alpha_std_list": torch.stack(alpha_std_list, dim=0),    # (num_ref, 20)
        "speed_mean_list": torch.stack(speed_mean_list, dim=0),  # (num_ref, 20)
        "speed_std_list": torch.stack(speed_std_list, dim=0),    # (num_ref, 20)
    }
    return ref_behavior

def convert_video_to_latent_path(video_path, lia_version):
    """
    Convert video file path to corresponding pre-computed latent file path.

    The latent files are already computed and contain 'r_s' key with
    raw motion latents of shape (num_frame, 512).
    """
    return video_path.replace(
        "data/behavior_control/influencer_v1/ref_video/",
        f"data/behavior_control/influencer_v1/latents_{lia_version}/ref_video/"
    ).replace(".mp4", ".pth")

def get_Q_from_lia(lia_path):
    """Extract orthogonal matrix Q from LIA checkpoint."""
    checkpoint = torch.load(lia_path, map_location='cpu')
    Q, _ = torch.linalg.qr(checkpoint['motion_autoencoder.dec.direction.weight'])
    return Q

lia_version = "LIA_v4"
lia_path = "data/checkpoints/lia_v4.pth"
Q = get_Q_from_lia(lia_path)

if __name__ == "__main__":
    ### 7 influencers
    # for avatar_name in [
    #     "PhilHellmuth",
    #     "JamieHess",
    #     "ChloeTing",
    #     "ChristiLukasiak",
    #     "JessicaWeiss",
    #     "GeorgiaHassarati",
    #     "IsabelTimerman",
    #     "CatherineMccord",
    # ]:
    #     for mode in ["talking", "listening"]:
    #         video_dir = f"data/behavior_control/influencer_v1/ref_video/{mode}/{avatar_name}"
    #         video_path_list = sorted(glob(str(Path(video_dir) / "*.mp4")))
    #         latent_path_list = [convert_video_to_latent_path(path, lia_version) for path in video_path_list]
    #         motion_latents_list = [torch.load(path)['r_s'] for path in latent_path_list]

    #         ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    #         save_path = f"data/behavior_control/ref_behavior/{lia_version}/{mode}/{avatar_name}.pth"
    #         os.makedirs(os.path.dirname(save_path), exist_ok=True)
    #         torch.save(ref_behavior, save_path)

    ### Seamless v3 from Yi-Lun
    # latent_path_list = [f"seamless_v3_dev/latents_LIA_v4/videos/{i}.pth" for i in range(0, 10) ]
    # print(latent_path_list)
    # motion_latents_list = [torch.load(path)['r_s'] for path in latent_path_list]
    # ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    # save_path = "seamless_v3_dev/seamless_v3_dev.pth"
    # os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # torch.save(ref_behavior, save_path)

    ### Seameless v3 reference video test random 1000 -- Seamless_v3_listening_1000
    # latent_path_list = sorted(glob(f"latents_LIA_v4/*.pth"))
    # motion_latents_list = [torch.load(path)['r_s'] for path in latent_path_list]
    # ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    # save_path = "Seamless_v3_listening_1000.pth"
    # torch.save(ref_behavior, save_path)

    ### Seameless v2 reference video test random 1000, from filtered self-reconstruction psnr >= 30dB -- Seamless_v2_over30dB_listening_1000.txt
    # latent_path_list = sorted(glob(f"latents_LIA_v4/*.pth"))
    # motion_latents_list = [torch.load(path)['r_s'] for path in latent_path_list]
    # ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    # save_path = "Seamless_v2_over30dB_listening_1000.pth"
    # torch.save(ref_behavior, save_path)

    ### GeorgiaHassarati reference video test random 1000, from filtered self-reconstruction psnr >= 30dB -- GeorgiaHassarati_over30dB_listening_1000.txt
    latent_path_list = sorted(glob(f"data/behavior_analysis/LIA_v4/Seamless_v2_listening/ref_video/listening/GeorgiaHassarati/*.pth"))
    motion_latents_list = [torch.load(path)['r_s'] for path in latent_path_list]
    ref_behavior = get_ref_behaviors(Q, motion_latents_list)
    save_path = "data/behavior_analysis/LIA_v4/Seamless_v2_listening/generated_videos/listening/GeorgiaHassarati_over30dB_listening_20.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(ref_behavior, save_path)
