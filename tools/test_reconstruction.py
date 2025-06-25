from generate import DataProcessor
from generate import InferenceOptions
from float.models.FLOAT import FLOAT
import torch
from torchvision.utils import save_image
import os
import torch.nn.functional as F

def main():
    opt = InferenceOptions().parse()
    opt.rank, opt.ngpus  = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(opt)

    data_processor = DataProcessor(opt)

    model = FLOAT(opt)
    state_dict = torch.load("checkpoints/float.pth")
    model.motion_autoencoder.load_state_dict({k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")})
    model.cuda()
    model.eval()

    os.makedirs("reconstruction_results", exist_ok=True)

    ref_paths = [
        "./assets/sam_altman.webp",
        "/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted/RD/RD_Radio1_000/00001.jpg",
        "/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted/WDA/WDA_ZoeLofgren_000/00001.jpg",
        "/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted/WRA/WRA_VickyHartzler_000/00001.jpg",
    ]
    image_ids = [
        "sam_altman_1",
        "RD_Radio1_000_00001",
        "WDA_ZoeLofgren_000_00001",
        "WRA_VickyHartzler_000_00001",
    ]
    save_img_paths = [f"reconstruction_results/{image_id}.png" for image_id in image_ids]

    r_s_drive = {}
    for idx, (ref_path, save_img_path) in enumerate(zip(ref_paths, save_img_paths)):
        s = data_processor.default_img_loader(ref_path)
        s = data_processor.process_img(s)
        s = data_processor.transform(image=s)['image'].unsqueeze(0)
        s = s.to(opt.device)
        for size_mult in [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
            print(f"Reconstructing {ref_path} with size_mult={size_mult}...")
            save_img_path_now = save_img_path.replace(".png", f"_{size_mult}.png")
            s_now = s.clone()
            # pad the image uniformly (top, bottom, left, right), and resize back to original size, so that the image is reduced by size_mult
            h, w = s_now.shape[2], s_now.shape[3]
            new_h = int(h * size_mult)
            new_w = int(w * size_mult)
            pad_top = (new_h - h) // 2  
            pad_bottom = new_h - h - pad_top
            pad_left = (new_w - w) // 2
            pad_right = new_w - w - pad_left
            s_now = F.pad(s_now, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)
            s_now = F.interpolate(s_now, size=(h, w), mode='bilinear', align_corners=False)

            with torch.no_grad():
                ### Encode the image into latent
                s_r, _, s_r_feats = model.motion_autoencoder.enc(s_now, input_target=None)
                r_s_lambda = model.motion_autoencoder.enc.fc(s_r)
                r_s = model.motion_autoencoder.dec.direction(r_s_lambda)
                ### Decode the latent into image
                s_r_d_t = s_r + r_s
                img_recon, _ = model.motion_autoencoder.dec(s_r_d_t, alpha = None, feats = s_r_feats)
                if idx > 0:
                    img_recon_drive, _ = model.motion_autoencoder.dec(s_r + r_s_drive[size_mult], alpha = None, feats = s_r_feats)
                    img_recon_drive = img_recon_drive.detach().clamp(-1, 1).cpu()[0]
                    img_recon_drive_normalized = (img_recon_drive + 1) / 2
                    save_image(img_recon_drive_normalized, save_img_path_now.replace(".png", f"_{size_mult}_drive.png"))

            vid = img_recon.detach().clamp(-1, 1).cpu()[0]
            vid_normalized = (vid + 1) / 2
            save_image(vid_normalized, save_img_path_now)

            if idx == 0:
                r_s_drive[size_mult] = r_s.detach().clone()

if __name__ == "__main__":
    main()