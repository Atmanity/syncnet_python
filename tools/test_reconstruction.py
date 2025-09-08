"""
Test FLOAT's motion autoencoder reconstruction capabilities.

This script evaluates the model's ability to reconstruct facial images through:
1. Same-identity reconstruction: Encodes and decodes the same person's face
2. Cross-identity reconstruction: Applies one person's motion to another's appearance

The script processes a batch of input images and generates both types of reconstructions,
using Sam Altman as the fixed cross-identity target for comparison.

Example:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./ python tools/test_reconstruction.py \
        --input_img_list_text reconstruction_test.txt \
        --save_dir reconstruction_results \
        --lia_path checkpoints/float.pth \
        --ref_path assets/sam_altman.webp

Arguments:
    --input_img_list_text: Text file with input image paths (one per line)
    --save_dir: Output directory for reconstructed images
    --lia_path: Path to the trained FLOAT checkpoint. The code uses the LIA version of the checkpoint.
    --ref_path: Path to the reference image for cross-identity reconstruction.

Output:
    For each input 'image.jpg':
    - image.jpg: Same-identity reconstruction  
    - image_cross_identity.jpg: Cross-identity with Sam Altman's appearance
"""

from generate import DataProcessor
from generate import InferenceOptions
from float.models.FLOAT import FLOAT
import torch
from torchvision.utils import save_image
import os
import torch.nn.functional as F
import argparse
from pathlib import Path
from float.utils import read_txt

def main():

    # Create InferenceOptions and add our custom arguments
    opt_parser = InferenceOptions()
    parser = opt_parser.initialize(argparse.ArgumentParser())
    
    # Add batch processing arguments
    parser.add_argument("--input_img_list_text", type=str, required=True, help="Text file containing input images")
    parser.add_argument("--save_dir", type=str, default="reconstruction_results", help="Directory containing saved images")
    
    opt = parser.parse_args()
    opt.rank, opt.ngpus  = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if opt.ref_path is None:
        opt.ref_path = 'assets/sam_altman.webp'

    print(opt)

    os.makedirs(opt.save_dir, exist_ok=True)

    data_processor = DataProcessor(opt)

    model = FLOAT(opt)
    state_dict = torch.load(opt.lia_path)
    model.motion_autoencoder.load_state_dict({k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")})
    model.cuda()
    model.eval()

    ### For cross-identity test
    s_cross_identity = data_processor.default_img_loader(opt.ref_path)
    s_cross_identity = data_processor.process_img(s_cross_identity)
    s_cross_identity = data_processor.transform(image=s_cross_identity)['image'].unsqueeze(0)
    s_cross_identity = s_cross_identity.to(opt.device)
    s_r_cross_identity, _, s_r_feats_cross_identity = model.motion_autoencoder.enc(s_cross_identity, input_target=None)

    input_img_list = read_txt(opt.input_img_list_text)
    for idx, ref_path in enumerate(input_img_list):
        save_img_path = os.path.join(opt.save_dir, f"{Path(ref_path).stem}.jpg")
        save_img_path_cross_identity = os.path.join(opt.save_dir, f"{Path(ref_path).stem}_cross_identity.jpg")
        Path(save_img_path).parent.mkdir(parents=True, exist_ok=True)
        s = data_processor.default_img_loader(ref_path)
        s = data_processor.process_img(s)
        s = data_processor.transform(image=s)['image'].unsqueeze(0)
        s = s.to(opt.device)

        with torch.no_grad():
            ### Encode the image into latent
            s_r, _, s_r_feats = model.motion_autoencoder.enc(s, input_target=None)
            r_s_lambda = model.motion_autoencoder.enc.fc(s_r)
            r_s = model.motion_autoencoder.dec.direction(r_s_lambda)
            ### Decode the latent into image
            s_r_d_t = s_r + r_s
            img_recon, _ = model.motion_autoencoder.dec(s_r_d_t, alpha = None, feats = s_r_feats)
            vid = img_recon.detach().clamp(-1, 1).cpu()[0]
            vid_normalized = (vid + 1) / 2
            save_image(vid_normalized, save_img_path)

            ### Cross-identity test
            s_r_d_t = s_r_cross_identity + r_s
            img_recon_cross_identity, _ = model.motion_autoencoder.dec(s_r_d_t, alpha = None, feats = s_r_feats_cross_identity)
            vid_cross_identity = img_recon_cross_identity.detach().clamp(-1, 1).cpu()[0]
            vid_cross_identity_normalized = (vid_cross_identity + 1) / 2
            save_image(vid_cross_identity_normalized, save_img_path_cross_identity)

if __name__ == "__main__":
    main()