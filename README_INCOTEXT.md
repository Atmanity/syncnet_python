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

### Prepare for generating intermediate results

1. [In smirk environment] Extract the 3DMM latent representation by running the `generate_float_infer_data.py` in `smirk_code` folder. Please see the `smirk_code/README_SMIRK.md` for more details. 
2. [In FLOAT environment] Then modify the path in `prepare_inference_sample_w_refvid.py` and run it to get the `data_inference_*.pth` file for generating intermediate results.
3. create `test_assets/` folder and put `data_inference_*.pth` created previously in it.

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
in-context/test_assets/
    ├── PhilHellmuth
    ├── JessicaWeiss
    └── ChloeTing
```

## How to Prepare Test Assets from reference video
```bash
bash scripts/prepare_in-context_test_assets.sh [video_path]
```

This will extract and save the motion latents as `${video_root}/${video_name}.pth`, which can be used as the `--ref_r_s_path` parameter during inference.

## Evaluation & Visualization

### Env Setup
To run the SMIRK model, an compatible Conda env is needed, so create a Conda env first and use this new env for the rest of the steps.
```bash
conda create -n FLOAT_SMIRK python=3.11.13
conda activate FLOAT_SMIRK
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements_FLOAT_SMIRK.txt
```

### Prepare SMIRK Checkpoints
Download the pre-trained SMIRK model weight from this [link](https://drive.google.com/file/d/1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE/view) provided by the official [SMIRK GitHub repo](https://github.com/georgeretsi/smirk) and put it in `smirk_code/pretrained_models/`.


### Configuration

Create a YAML configuration file specifying avatars, reference images, reference videos, and audio files for evaluation:

```yaml
# eval_config.yaml
data_root: "/path/to/test_assets"
eval_root: "/path/to/eval_output"

avatars:
  - name: "PhilHellmuth"
    # Glob patterns and lists are supported
    ref_images:
      - "PhilHellmuth/phil_asym_background.png"
      - "PhilHellmuth/phil_sym_background.jpg"
    ref_videos:
      - "PhilHellmuth/phil_asym.mp4"
      - "PhilHellmuth/phil_happy.mp4"
      - "PhilHellmuth/phil_smile.mp4"
      - "PhilHellmuth/phil_neutral.mp4"
      - "PhilHellmuth/phil_nodding.mp4"
    audio_files: "PhilHellmuth/phil_meeting_4_*.wav"
  
  - name: "AnotherPerson"
    ref_images: "AnotherPerson/images/*.png"  # Glob pattern
    ref_videos: "AnotherPerson/videos/*.mp4"
    audio_files: "AnotherPerson/audio/*.wav"
```

The pipeline generates all combinations of `(ref_image, ref_video, audio)` for each avatar.

### Running the Evaluation Pipeline
- **Note:** Change `--use_3d_feats` or remove `--norm_3d_feats` in Step 6 according to how 3DMM features are used in the trained model.
```bash
# Usage: bash scripts/eval/run_eval_pipeline.sh <config_yaml> <ckpt_path> [gpu_id]
bash scripts/eval/run_eval_pipeline.sh eval_config.yaml checkpoints/float_incontext.pth 0
```

The pipeline automatically:
1. **Prepares test combinations** - Generates CSV with all `(ref_image, ref_video, audio)` combinations
2. **Detects faces** - Runs face detection on reference videos
3. **Crops videos** - Crops and resizes videos to 512x512
4. **Extracts motion latents** - Extracts motion latent representations from cropped videos
5. **Generates evaluation videos** - Runs inference for both in-context model and baseline

Results are saved to:
- `<eval_root>/results/` - In-context model outputs
- `<eval_root>/baseline/results/` - Baseline model outputs (without motion conditioning)

### Visualization

#### Interactive Web App

Launch a local Flask server to browse and compare results:

```bash
# Change the paths to your own paths
PYTHONPATH=./ python tools/vis_app/app.py \
    --result_root /home/yhlai/audio-to-avatar-v2/results/ \
    --csv_path /home/yhlai/audio-to-avatar-v2/results/in-context/test_combinations.csv \
    --baseline_csv_path /home/yhlai/audio-to-avatar-v2/results/in-context/test_combinations_baseline.csv \
    --data_root /home/yhlai/audio-to-avatar-v2/data/in-context/test_assets \
    --port 5000
```

Then open `http://localhost:5000` in your browser, or `http://a2:5000` if running on the `a2` server.

#### Export to Static HTML

Export results to a self-contained HTML file (useful for sharing):

```bash
PYTHONPATH=./ python tools/vis_app/app.py \
    --csv_path eval_output/test_combinations.csv \
    --data_root /path/to/test_assets \
    --export eval_results.html
```

This creates a single HTML file with all videos embedded as base64 data URIs.