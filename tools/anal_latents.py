import torch
import os
from generate import InferenceOptions
from float.models.generator import Generator
from generate import DataProcessor
from torchvision.utils import save_image

# ref_img_path_1 = "data/behavior_control/influencer_v1/ref_image/CatherineMccord/input_512x512_v7.png"
# ref_img_path_2 = "data/behavior_control/influencer_v1/ref_image/CatherineMccord/input_512x512_v5.png"
ref_img_path_1 = "data/behavior_control/influencer_v1/ref_image/hallo3_0001f2bb9ca6a3a8e21e8c8d37f35700/frame_00033.png"
ref_img_path_2 = "data/behavior_control/influencer_v1/ref_image/hallo3_0001f2bb9ca6a3a8e21e8c8d37f35700/frame_00051.png"
tgt_img_path_3 = "data/behavior_control/influencer_v1/ref_image/GeorgiaHassarati/input_512x512_v2.png"
#
ref_img_path_0 = "data/behavior_control/influencer_v1/ref_image/hallo3_0001f2bb9ca6a3a8e21e8c8d37f35700/frame_00033.png"
tgt_img_path_0 = "data/behavior_control/influencer_v1/ref_image/GeorgiaHassarati/input_512x512_v6.png"

### Load moel
opt = InferenceOptions().parse(args=[])
opt.rank, opt.ngpus  = 0, 1
opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load("checkpoints/float.pth")

motion_autoencoder = Generator(size=512, style_dim=512, motion_dim=20)
motion_autoencoder_state_dict = {k.replace("motion_autoencoder.", ""): v for k, v in checkpoint.items() if k.startswith("motion_autoencoder.")}
motion_autoencoder.load_state_dict(motion_autoencoder_state_dict)
motion_autoencoder.to(opt.device)
motion_autoencoder.eval()

### Extract latents
data_processor = DataProcessor(opt)
dummy_audio = "assets/aud-sample-vs-1.wav"

def save_image_from_tensor(tensor, path):
    tensor = tensor.detach().clamp(-1, 1).cpu()
    tensor = (tensor + 1) / 2
    save_image(tensor, path)

def extract_latents(img_path):
    data, _ = data_processor.preprocess(img_path, dummy_audio, no_crop=True)
    s = data["s"].to(opt.device)
    with torch.no_grad():
        s_r, _, s_r_feats = motion_autoencoder.enc(s, input_target=None)
        r_s_lambda = motion_autoencoder.enc.fc(s_r)
        r_s = motion_autoencoder.dec.direction(r_s_lambda)
    return s_r, s_r_feats, r_s, r_s_lambda

ref_1_to_r, ref_1_feats, _, ref_r_to_1_lambda = extract_latents(ref_img_path_1)
ref_2_to_r, ref_2_feats, _, ref_r_to_2_lambda = extract_latents(ref_img_path_2)
_, _, tgt_r_to_3, tgt_r_to_3_lambda = extract_latents(tgt_img_path_3)
_, _, ref_r_to_0, ref_r_to_0_lambda = extract_latents(ref_img_path_0)
_, _, tgt_r_to_0, tgt_r_to_0_lambda = extract_latents(tgt_img_path_0)

with torch.no_grad():
    img_recon_abs_1, flow = motion_autoencoder.dec(ref_1_to_r + tgt_r_to_3, None, ref_1_feats) # absolute inference
    img_recon_rel_1, flow = motion_autoencoder.dec(ref_1_to_r + tgt_r_to_3 - tgt_r_to_0 + ref_r_to_0, None, ref_1_feats) # relative inference
    img_recon_abs_2, flow = motion_autoencoder.dec(ref_2_to_r + tgt_r_to_3, None, ref_2_feats) # absolute inference
    img_recon_rel_2, flow = motion_autoencoder.dec(ref_2_to_r + tgt_r_to_3 - tgt_r_to_0 + ref_r_to_0, None, ref_2_feats) # relative inference

os.makedirs("behavior_analysis_results", exist_ok=True)
save_image_from_tensor(img_recon_abs_1, "behavior_analysis_results/img_recon_abs_1.png")
save_image_from_tensor(img_recon_rel_1, "behavior_analysis_results/img_recon_rel_1.png")
save_image_from_tensor(img_recon_abs_2, "behavior_analysis_results/img_recon_abs_2.png")
save_image_from_tensor(img_recon_rel_2, "behavior_analysis_results/img_recon_rel_2.png")

img_recon_abs_multi, flow = motion_autoencoder.dec.multiref_inference(
    torch.cat([ref_1_to_r + tgt_r_to_3,
                ref_2_to_r + tgt_r_to_3], dim=0),
    [torch.cat([f1, f2]) for f1, f2 in zip(ref_1_feats, ref_2_feats)]
) # absolute inference
img_recon_rel_multi, flow = motion_autoencoder.dec.multiref_inference(
    torch.cat([ref_1_to_r + tgt_r_to_3 - tgt_r_to_0 + ref_r_to_0,
                ref_2_to_r + tgt_r_to_3 - tgt_r_to_0 + ref_r_to_0], dim=0),
    [torch.cat([f1, f2]) for f1, f2 in zip(ref_1_feats, ref_2_feats)]
) # relative inference

save_image_from_tensor(img_recon_abs_multi, "behavior_analysis_results/img_recon_abs_multi.png")
save_image_from_tensor(img_recon_rel_multi, "behavior_analysis_results/img_recon_rel_multi.png")