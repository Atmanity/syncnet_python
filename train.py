from float.models.FLOAT import FLOAT
from float.data.dataset import RAVDESSDataset
from float.options.train_options import TrainOptions
from torch.utils.data import DataLoader
from torchvision import transforms
import torch
import wandb

def main():
    opt = TrainOptions().parse()
    opt.rank, opt.ngpus  = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ###
    opt.epochs = 2
    opt.batch_size = 2
    ###
    print(f"opt: {opt}")

    # Wandb
    wandb.init(project="float", name=f"float_{opt.exp_name}")
    # wandb.init(project="debug", name=f"float_{opt.exp_name}")

    # Data
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    print(f"window_size: {int(opt.wav2vec_sec * opt.fps + opt.num_prev_frames)}")
    dataset = RAVDESSDataset(
        root_dir='/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/',
        window_size=int(opt.wav2vec_sec * opt.fps + opt.num_prev_frames),
        transform=transform,
        audio_transform=None,
        audio_sample_rate=16000,
        fps=25,
    )
    dataloader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True)
    print(f"len(dataset): {len(dataset)}")

    # Model
    model = FLOAT(opt)
    state_dict = torch.load("checkpoints/float.pth")
    state_dict = {k.replace("motion_autoencoder.",""): v for k, v in state_dict.items() if "motion_autoencoder." in k}
    model.motion_autoencoder.load_state_dict(state_dict)
    model.fmt.train()
    model.audio_encoder.train()
    model.emotion_encoder.train()
    model.to(opt.device)
    model.fmt.initialize_weights()
    model.motion_autoencoder.requires_grad_(False)
    model.emotion_encoder.requires_grad_(False)

    # Optimizer
    # Combine FMT parameters and audio projection parameters
    optimizer_params = list(model.fmt.parameters()) + list(model.audio_encoder.audio_projection.parameters())

    if opt.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(optimizer_params, lr=opt.lr, weight_decay=opt.weight_decay)
    elif opt.optimizer == "Adam":
        optimizer = torch.optim.Adam(optimizer_params, lr=opt.lr)
    else:
        raise ValueError(f"Invalid optimizer: {opt.optimizer}")

    global_step = 0
    for epoch in range(opt.epochs):
        print(f"Epoch {epoch+1}/{opt.epochs}")
        for batch in dataloader:
            frames, audio, metadata = batch['frames'], batch['audio'], batch['metadata']
            frames = frames.to(opt.device)
            audio = audio.to(opt.device)

            loss = model(frames, audio)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Log step-level metrics
            wandb.log({"step": global_step})
            global_step += 1

        # Log epoch-level metrics
        wandb.log({"epoch": epoch + 1})

if __name__ == "__main__":
    main()
