# Avatar Model Evaluation Pipeline

Automated pipeline for generating and evaluating avatar videos.

## Prerequisites

**Conda Environments**
- `FLOAT`: For video generation [conda env installation](https://github.com/Atmanity/audio-to-avatar-v2/tree/main?tab=readme-ov-file#requirements)
- `FLOAT_SMIRK`: For feature extraction [conda env installation](https://github.com/Atmanity/audio-to-avatar-v2/blob/feat/in-context-3dmmref/smirk_code/README_SMIRK.md#preparation)
- For metric evaluation, you can use `FLOAT` conda environment directly, but may need to install additional libraries
```bash
# install libraries
pip install scenedetect==0.6.7.1 opencv-contrib-python==4.12.0.88 python_speech_features==0.6 decord einops

# download the model for SyncNet
cd evals/lse/syncnet_python
sh download_model.sh

cd /evals/hyperiqa
python download.py
```

**Environment setup details of the repo**
- [Syncnet](https://github.com/joonson/syncnet_python/tree/master?tab=readme-ov-file#dependencies)
- [Wav2lip](https://github.com/Rudrabha/Wav2Lip/blob/master/evaluation/README.md)

**Required Data Structure**
- The prepared database is on a1:`/mnt/disk/avatar_evaluation_data/in_context_talking`
- If you are not on a1, copy the database to the machine you'd like to run the evaluation, and specify the path at ```data_root``` in ```config_yaml```

```
DATA_ROOT/
├── latent_feature/
│   ├── latents.pth              # Existing motion latents
│   ├── latent_index.csv         # Latent index mapping
│   └── smirk_features/          # Existing SMIRK 3D features
│       └── *_smirk_feats.pth
└── <dataset_name>/              # e.g., test_assets_5, test_assets_7
    └── <avatar_name>/           # e.g., Celebrity/donald_trump/trump_0
        ├── *.png                # Reference images
        ├── *.mp4                # Reference videos
        └── *.wav                # Audio files
```
- To expand the database 
    - Preprocess the data (audio, cropped reference image, cropped reference video)
    - Put the additional data to the database in the same format
    - See [Prepare test case](#prepare-test-case-optional-if-adding-new-test-data) for instructions

## Usage

```bash
bash scripts/eval/run_eval_metric_pipeline.sh <config_yaml> <checkpoint_path> [gpu_id]
```

**Arguments:**
- `config_yaml`: Path to evaluation configuration YAML file, containing data root, eval root, and data list
- `checkpoint_path`: Path to model checkpoint file
- `gpu_id`: GPU ID (default: "0")

**Example:**
```bash
bash scripts/eval/run_eval_metric_pipeline.sh \
    scripts/eval/configs/eval_pipeline_config_dataset.yaml \
    checkpoints/model.pth \
    3
```



**Configuration Format**

```yaml
data_root: "/path/to/data/root"
eval_root: "/path/to/evaluation/output"

avatars:
  - name: "Celebrity/donald_trump/trump_0"
    dataset: "test_assets_5"
    ref_images: "*.png"              # or list: ["img1.png", "img2.png"]
    ref_videos: "*.mp4"              # or list: ["vid1.mp4"]
    audio_files: "*.wav"             # or list: ["audio1.wav"]
```

**Notes:**
- `name` is used as prefix for file patterns (e.g., `"*.png"` → `"name/*.png"`)
- Lists allow explicit file selection

## Pipeline Steps

### Step 1: Prepare CSV and Video List
- Generates test combinations CSV from config
- Output: `{eval_root}/test_combinations.csv`, `{eval_root}/raw_video_list.txt`

### Step 2: Extract Missing Latents/Features
- Checks for missing motion latents and SMIRK features
- Extracts missing latents and generates missing SMIRK features if needed
- Merges new features with feature directory

### Step 3: Generate Evaluation Videos
- Generates videos for all combinations in CSV with extracted latents and SMIRK features
- Output saved at `{eval_root}/results/`

### Step 4: Quantitative Evaluation
- Runs metric evaluation (lip-sync, pixel quality, head motion, etc.)
- Output saved at `{eval_root}/eval_results/`

## Output Structure
The result and metric are saved under ```{eval_root}/```
- (Step 3) Inference results are under ```results/``` 
- (Step 4) Evaluation results are placed at ```eval_results/```

```
{eval_root}/
├── test_combinations.csv          # All test combinations
├── raw_video_list.txt             # List of reference videos
├── latents.pth                    # Merged latents (if missing data found)
├── latent_index.csv               # Merged index (if missing data found)
├── final_latent_paths.txt         # Paths to final latents/index
├── results/                       # Generated videos
│   └── {dataset}/{avatar}/{audio}/{ref_img}/{ref_vid}.mp4
└── eval_results/                 # Evaluation metrics
```

## Notes

- (Step 3) Pipeline automatically handles missing latents/features
- (Step 3) Existing feature directory is updated with new features
- (Step 4) Evaluation uses absolute paths to avoid path issues


## Metrics
- Lipsync score is the av offset, the lower the more aligned.
- Pixel quality includes Brisque and Sharpness
    - Brisque estimates visual quality by measuring distortions like blur, noise, and compression artifacts. The lower the better.
    - For the sharpeness, the higher the sharper the image is.
    - HyperIQA, the higher the better.
- Head motion is measured by optical flow, the higher score represents more pixel motions, resulting in more lively avatar.

| Metric | Baseline (FLOAT) | Our Model |
|--------|----------|-----------|
| Lipsync (original) ↓ | -1.328 | -0.144 |
| Lipsync (absolute) ↓ | computing | 1.003 |
| Brisque ↓ | 38.450 | 44.903 |
| Sharpness ↑ | 110.978 | 105.720 |
| Motion ↑ | 1.764 | 1.208 |


## Prepare test case (optional, if adding new test data)

### Step 1: Prepare data
```bash
python prepare_data.py \
  --list_file /path/to/test/list.txt \
  --output_root /path/to/output/folder
```
### Step 2: Generate evaluation config
```bash
python generate_config.py \
    --data_root /path/to/data/root \
    --dataset dataset1 dataset2 dataset3 \ 
    --output /path/to/output/config.yaml
```
### Example
```bash
cd scripts/eval

# on a1
python prepare_data.py \
    --list_file test_data_list/InterviewV3TalkingDataset_seed42_ratio0.9_val_video_paths.txt \
    --output_root /mnt/disk/avatar_evaluation_data/in_context_talking/InterviewV3

python generate_config.py \
    --data_root /mnt/disk/avatar_evaluation_data/in_context_talking \
    --dataset test_assets_5 test_assets_7 HDTF Hallo3 Seamless InterviewV3 \
    --output configs/eval_pipeline_config_dataset.yaml
```
