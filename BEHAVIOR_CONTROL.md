# Running Inference with the Behavior Control Model

## Preparing the test assets
Gather the reference images, reference videos, and audio files, and organize them according to the directory structure shown below.
```bash
{Test Asset ID}/
├── ref_image_list.txt # list of reference image paths, relative to {Test Asset ID}/
├── ref_video_list.txt # list of reference video paths, relative to {Test Asset ID}/
├── audio
│   ├── {Identity name 1}
│   │   ├── audio_1.wav
│   │   └── ...
│   └── ...
├── ref_image
│   ├── {Identity name 1}
│   │   ├── ref_img_1.png
│   │   ├── ref_img_2.jpg
│   │   └── ...
│   └── ...
└── ref_video
    ├── listening
    │   ├── {Identity name 1}
    │   │   ├── video_1.mp4
    │   │   ├── video_2.mp4
    │   │   └── ...
    │   ├── ...
    │   └── {Identity name N}
    │       └── ...
    └── talking
        ├── {Identity name 1}
        │   ├── video_1.mp4
        │   ├── video_2.mp4
        │   └── ...
        ├── ...
        └── {Identity name N}
            └── ...
```

## How to preprocess the test assets
Extract the appearance and motion latents from the reference images and videos, and save them as files.
```bash
PYTHONPATH=./ python tools/prepare_test_assets.py \
    --ref_img_list_txt data/behavior_control/influencer_v1/ref_image_list.txt \
    --ref_vid_list_txt data/behavior_control/influencer_v1/ref_video_list.txt \
    --lia_version LIA_v3 \
    --lia_path checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth
```
This process will create a new folder named `latents_{LIA_VERSION}` that mirrors the directory structure of the original reference images and videos.
```bash
{Test Asset ID}/
├── latents_{LIA_VERSION}
│   ├── ref_image
│   │   ├── {Identity name 1}
│   │   │   ├── ref_img_1.pth
│   │   │   ├── ref_img_2.pth
│   │   │   └── ...
│   │   └── ...
│   └── ref_video
│       ├── listening
│       │   ├── {Identity name 1}
│       │   │   ├── video_1.pth
│       │   │   ├── video_2.pth
│       │   │   └── ...
│       │   ├── ...
│       │   └── {Identity name N}
│       │       └── ...
│       └── talking
│           ├── {Identity name 1}
│           │   ├── video_1.pth
│           │   ├── video_2.pth
│           │   └── ...
│           ├── ...
│           └── {Identity name N}
│               └── ...
```
Each `.pth` file uses the same filename as its corresponding reference image or video. For video files, the appearance latents (`s_r` and `s_r_feats`) are extracted from the first frame of the video.
```python
{
    "s_r": torch.tensor, # (1, 512), only for the reference images
    "s_r_feats": list of tensors # [(C1, H1, W1), (C2, H2, W2), ...], only for the reference images
    "r_s": torch.tensor, # (T, 512)
    "alpha": torch.tensor # (T, 20)
}
```

## How to run inference
1. To perform inference, execute the following command as an example:
```bash
PYTHONPATH=./ python tools/generate_behavior_control.py \
    --reference_video_root /path/to/{Test Asset ID}/ \
    --output_dir /path/to/output/folder/
```
2. This will generate videos organized in a directory structure that mirrors the input folder.
```bash
├── listening
│   ├── {Identity name 1}
│   │   ├── {Reference image ID 1}
│   │   │   ├── {Audio ID 1}
│   │   │   │   ├── video_1.mp4
│   │   │   │   ├── video_2.mp4
│   │   │   │   └── ...
│   │   │   └── {Audio ID 2}
│   │   │       └── ...
│   │   ├── {Reference image ID 2}
│   │   └── ...
│   ├── ...
│   │
│   └── {Identity name N}
│       └── ...
└── talking
    └── ...
```

## Test Asset Zoo
### influencer_v1
- Root directory: `/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/behavior_control/` on server a1
- Contains the following 9 identities:
```
CatherineMccord
ChloeTing
ChristiLukasiak
GeorgiaHassarati
IsabelTimerman
JamieHess
JessicaWeiss
PhilHellmuth
EyebrowsMan
```
- The directory structure is organized as follows:
```bash
influencer_v1/
├── audio
│   ├── CatherineMccord
│   │   ├── happy.wav
│   │   └── travel.wav
│   └── ...
├── ref_image
│   ├── CatherineMccord
│   │   ├── input_512x512_v1.png
│   │   ├── input_512x512_v2.png
│   │   └── ...
│   └── ...
├── ref_video
│   ├── listening
│   │   ├── CatherineMccord
│   │   │   ├── video_1.mp4
│   │   │   └── ...
│   │   └── ...
│   └── talking
│       └── ...
├── latents_{LIA_VERSION}
│   ├── ref_image
│   │   ├── CatherineMccord
│   │   │   ├── input_512x512_v1.pth
│   │   │   └── ...
│   │   └── ...
│   └── ref_video
│       ├── listening
│       │   └── ...
│       └── talking
│           └── ...
```


# Setting up test assets for intermediate inference during training

The main goal is to provide a quick and convenient way to monitor training progress. To do this, create a `data/behavior_control/data_inference_{LIA_VERSION}.pth` file containing: one reference image, one audio sample, and two reference videos—all from the same identity.
```python
{
    "s_r": torch.tensor, # appearance latent: (1, 512)
    "s_r_feats": list of tensors, # [(1, C1, H1, W1), (1, C2, H2, W2), ...]
    "r_s": torch.tensor, # motion latent: (1, 512)
    "a": torch.tensor, # audio feature
    "audio_path": /path/to/audio.wav,
    "ref_video_1": torch.tensor, # motion latents: (T1, 20)
    "ref_video_2": torch.tensor # motion latents: (T2, 20)
}
```
- Sample script to prepare test assets
```bash

```
- Sample script to prepare intermediate inference during training
```bash
PYTHONPATH=./ python tools/prepare_inference_sample_for_behavior_control.py \
    --lia_version LIA_X \
    --lia_path /path/to/lia.pth
```


## TODOs
- [x] explain about `latents_` -> separate pth files
- [x] File structure for reference images and audios to use for generation
- [x] Paths in a1 for the processed test assets
- [x] Organize the test assets
- [x] intermediate inference data preparation
- [x] preprocess test assets
- [x] explain about `video_list.txt`
- [ ] Write the inference code
- [ ] Monitor the inference runtime
- [ ] intermediate inference during training
- [ ] Add audio feature sizes