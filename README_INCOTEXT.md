# In-Context Video Generation

## Overview

This repository implements an in-context video generation model with improved data preprocessing and motion conditioning.

### Data Preprocessing (current implemenation)

Each video clip is divided into three segments: `[prev_frames | curr_frames | ref_frames]`

The Flow Matching Transformer (FMT) receives inputs in the order: `[ref_frames | prev_frames | curr_frames]`

**Note:** This approach uses a simple sequential split. Future improvements may include combining multiple reference clips for better motion style coverage. 

## Training

### Key Parameters

The following parameters control the training behavior:

- `--num_ref_frames`: Number of reference frames to use from the reference video [default: 125]
  - These frames provide motion style information for the generation
  
- `--num_prev_frames`: Number of history frames for smooth temporal transitions [default: 10]
  - These frames ensure continuity between generated segments
  
- `--wav2vec_sec`: Duration of the video generation chunk in seconds [default: 3]
  - Controls the length of each audio-conditioned generation chunk

### Example

See `scripts/train_multigpu.sh` for a complete training example.

## Inference

### Key Parameters

In addition to the training parameters (`--num_ref_frames`, `--num_prev_frames`, `--wav2vec_sec`), you need to specify:

- `--ref_r_s_path`: Path to a Torch tensor file containing motion latents from the reference video
  - Shape: `(T, 512)` where T is the number of frames
  - This tensor provides motion conditioning from the reference video

### Example

See `scripts/generate.sh` and `scripts/generate_incontext_influencers.sh` for complete inference examples.

## Test Assets Zoo

Location: `/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/in-context/test_assets/` (on a1 server)

Each subfolder corresponds to one identity and contains relevant assets including reference images, reference videos, and audio files:

```bash
data/in-context/test_assets/
    ├── PhilHellmuth
    ├── JessicaWeiss
    └── ChloeTing
```

## How to Prepare Test Assets from reference video
```bash
bash scripts/prepare_in-context_test_assets.sh [video_path]
```

This will extract and save the motion latents as `${video_root}/${video_name}.pth`, which can be used as the `--ref_r_s_path` parameter during inference.