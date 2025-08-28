import torch
from float.models.FLOAT import FLOAT
from float.utils import save_video
from generate import InferenceOptions
import matplotlib.pyplot as plt
import os
import matplotlib

def coeff_to_latent(Q, coeff):
    # Q: (512, 20)
    # coeff: (num_sample, 20)
    # output: (num_sample, 512)
    input_diag = torch.diag_embed(coeff)  # alpha, diagonal matrix
    out = torch.matmul(input_diag, Q.T)
    out = torch.sum(out, dim=1)
    return out

checkpoint = torch.load("checkpoints/float.pth")
hdtf_r_s = torch.load("data/hdtf5_highres/RAVDESS_talking_preprocessed.pth")

### Load model
opt = InferenceOptions().parse(args=[])
opt.rank, opt.ngpus  = 0, 1
opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = FLOAT(opt)
model.motion_autoencoder.load_state_dict({k.replace("motion_autoencoder.", ""): v for k, v in checkpoint.items() if k.startswith("motion_autoencoder.")})
model.to(opt.device)
model.eval()

### Load reference data
data_inference = torch.load("data/data_inference_highres.pth", map_location=opt.device)

### Q: Basis of motion latent space (512, 20)
Q, _ = torch.linalg.qr(checkpoint['motion_autoencoder.dec.direction.weight'])
print(f"{Q.shape} # basis (512, 20)")
print(f"{Q.max()} {Q.min()} {Q.mean()} {Q.std()}")

### Extract coefficients
a = torch.matmul(hdtf_r_s, Q) # (num_sample, 20)

### Visualize the coefficients
matplotlib.use('Agg')  # Use non-interactive backend for headless environments

### Visualize the correlation between basis
corr = torch.matmul(Q.t(), Q)
plt.figure()
plt.imshow(corr.cpu().numpy())
plt.colorbar()
os.makedirs("coeff_vis", exist_ok=True)
plt.savefig("coeff_vis/corr.png")
plt.close()

### Visualize the histogram of each coefficient
for i in range(20):
    ai = a[:,i]
    print(f"{i}-th column. {ai.shape}")
    plt.figure()
    plt.hist(ai.cpu().numpy(), bins=100)
    plt.savefig(f"coeff_vis/hist_{i:02d}.png")
    plt.close()

### Visualize the video of each coefficient
for i in range(20):
    ai = a[:,i]
    ai_std = ai.std()
    e_plus = a.mean(dim=0)
    e_plus[i] += 2 * ai_std
    e_minus = a.mean(dim=0)
    e_minus[i] -= 2 * ai_std
    
    # Create n_frame uniformly sampled points between e_minus and e_plus
    a_video = []
    for j in range(100):
        t = j / (100 - 1)  # Linear interpolation parameter
        interpolated_coeff = e_minus + t * (e_plus - e_minus)
        a_video.append(interpolated_coeff)

    a_video = torch.stack(a_video, dim=0)
    motion_latent = coeff_to_latent(Q, a_video)

    ### Decode the latent into image
    with torch.no_grad():
        target_recon = model.decode_latent_into_image(
            data_inference['r_s'].to(opt.device),
            [f.to(opt.device) for f in data_inference['s_r_feats']],
            motion_latent.t().to(opt.device) # (512, n_frame)
        )['d_hat']
        
        os.makedirs("./coeff_video", exist_ok=True)
        save_video_path_now = f"./coeff_video/{i:02d}.mp4"
        save_video(
            vid_target_recon=target_recon,
            video_path=save_video_path_now,
            audio_path=None,
            fps=25
        )