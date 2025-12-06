## Getting Started
### Requirements

#### 1. Create Conda Environment
```bash
conda create -n FLOAT python=3.8.5
conda activate FLOAT
```

#### 2. Install PyTorch and Dependencies
```bash
# Using the provided environment script (recommended)
sh environments.sh

# or manual installation
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

#### 3. Setup LIA-X Support
```bash
conda install -c nvidia/label/cuda-11.8.0 -y cuda-toolkit cudnn
conda install -y -c conda-forge ninja

# Setup CUDA environment hooks
bash scripts/setup_cuda_hooks.sh

# ⚠️  Important: Deactivate and re-activate your conda environment after running the script above
# conda deactivate && conda activate FLOAT

# Verify CUDA installation matches PyTorch CUDA version
conda list | grep cuda
```

#### 4. Optional: Create Environment for Data Preparation
Since face detection requires different cuda version, make a separate conda environment *for Step 1: Face Detection & Step 2: Video Cropping in [Dataset Preprocessing Scripts](#dataset-preprocessing-scripts)*
```bash
conda create -n FLOAT_detect python=3.10
conda activate FLOAT_detect
pip install -U insightface
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install onnxruntime-gpu==1.22.0
conda install -c conda-forge "ffmpeg>=6,<7" "libstdcxx-ng>=13" "ncurses>=6.4"
pip install loguru tqdm opencv-python
pip install decord face_alignment # for comparison
```

### Preparing checkpoints

#### 1. Download Checkpoints

- Download checkpoints manually from this [google-drive](https://drive.google.com/file/d/1rvWuM12cyvNvBQNCLmG4Fr2L1rpjQBF0/view?usp=sharing).
- Download LIA-X checkpoint from [huggingface](https://huggingface.co/YaohuiW/LIA-X/tree/main)

#### 2. Checkpoint Organization

The checkpoints should be organized as follows:
```bash
./checkpoints/
├── checkpoints_here
├── float.pth                                       # 🎯 main model
├── lia-x.pt                                        # LIA-X pretrained weights
├── wav2vec2-base-960h/                             # 🎵 audio encoder
│   ├── .gitattributes
│   ├── config.json
│   ├── feature_extractor_config.json
│   ├── model.safetensors
│   ├── preprocessor_config.json
│   ├── pytorch_model.bin
│   ├── README.md
│   ├── special_tokens_map.json
│   ├── tf_model.h5
│   ├── tokenizer_config.json
│   └── vocab.json
├── wav2vec-english-speech-emotion-recognition/     # 😊 emotion encoder
│   ├── .gitattributes
│   ├── config.json
│   ├── preprocessor_config.json
│   ├── pytorch_model.bin
│   ├── README.md
│   └── training_args.bin
└── auxiliary/koniq_pretrained.pkl                  # Optional for video quality evaluation
```


### Preparing Datasets

#### Dataset Source
The preprocessed datasets are available on the a1 server. You have two options:

**Option 1: Copy files locally**
```bash
# Copy preprocessed datasets to your local machine
cp -r a1:/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/ ./data/
```

**Option 2: Create symbolic link (recommended if using a1)**
```bash
# Create a symbolic link to the server data (faster, no copying required)
ln -s /mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/ data
```

#### Data Folder Structure
```bash
./data/
|-- data_inference_{LIA_version}.pth 
|-- hdf5_{LIA_version}/                                # 64M - inference data
|   |-- HDTF_talking_preprocessed.h5                   # 3.2G
|   |-- RAVDESS_talking_preprocessed.h5                # 354M
|   |-- Hallo3_talking_preprocessed.h5                 # 20.0G
|   |-- PsychologyIs_listening_preprocessed.h5         # 2.2G
|   |-- AmplifyMeHub_listening_preprocessed.h5         # 1.1G
|   |-- TheWellnessTheory_listening_preprocessed.h5    # 318M
|   |-- RealTalk_listening_preprocessed.h5             # 7.0G
|   |-- Seamless_v3_talking_preprocessed.h5            # 23G
|   `-- Seamless_v3_listening_preprocessed.h5          # 65G
|-- csvs_iqa50/
|   |-- Hallo3_visual_quality.csv
|   |-- RealTalk_visual_quality.csv
|   |-- PsychologyIs_visual_quality.csv
|   |-- AmplifyMeHub_visual_quality.csv
|   `-- TheWellnessTheory_visual_quality.csv
|-- csvs_iqa40/
|-- more_than_one_speakers/
|   |-- AmplifyMeHub.txt
|   |-- PsychologyIs.txt
|   |-- TheWellnessTheory.txt
`-- neutral_pose
    |-- Seamless_v3_listening/
    |   |-- v1/                                       # neutral pose version
    |   |   |-- pid_list.txt
    |   |   |-- images/
    |   |   |   |-- {pid_000}.png
    |   |   |   |-- {pid_001}.png
    |   |   |   `-- ...
    |   |   |-- latents_{lia_version}.pth             # Dictionary of {pid: (512,)-dimensional tensor}
```
#### LIA Version Options
Choose the appropriate LIA version based on your requirements:

- **`highres`**: Original LIA model - baseline version with standard quality
- **`LIA_v3`**: LIA model fine-tuned on multiple datasets including:
  - HDTF, RAVDESS, Hallo3, VFHQ
  - RealTalkListening, PsychologyIsListening, AmplifyMeHubListening
- **`LIA_X`**: Latest LIA-X model ([Hugging Face](https://huggingface.co/YaohuiW/LIA-X))

#### The hdf5 file structure

**Common Structure:**
All datasets share the same high-level HDF5 structure:

```bash
./data/hdf5_{LIA_version}/{dataset}_{mode}_preprocessed.h5
├── r_s/                        # 🎯 Motion representations/latents (dataset-specific organization)
├── audio/                      # 🎵 Normalized audio data (same structure as r_s)
├── scores/                     # 🎵 Optional speak scores extracted from [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) (same structure as r_s)
└── metadata/                   # 📊 Metadata for each sample (same structure as r_s)
    └── */                     # Groups containing metadata attributes
        ├── num_frame          # Number of frames in the video chunk (Unused)
        ├── ref_video_path     # Relative path to the reference video file; may vary by server/data root location
        └── start_frame_idx    # Index of the starting frame
```

**Dataset-Specific r_s/ Organization:**

| Dataset | Structure | r_s/ Organization Example |
|---------|-----------|---------------------------|
| **RAVDESS** | Nested (video → chunks) | `Actor_01_01-01-01-01-01-01-01/chunk_000` <br> `Actor_01_01-01-01-01-01-02-01/chunk_001` |
| **HDTF** | Nested (video → chunks) | `RD_Radio10_000/chunk_000` <br> `RD_Radio10_000/chunk_001` |
| **The Skin Deep** | Nested (video → chunks) | `sample_id_1/chunk_000` <br> `sample_id_1/chunk_001` |
| **Psychology Is** | Nested (video → chunks) | `sample_id_1/chunk_000` <br> `sample_id_1/chunk_001` |
| **AmplifyMe Hub** | Nested (video → chunks) | `sample_id_1/chunk_000` <br> `sample_id_1/chunk_001` |
| **The Wellness Theory** | Nested (video → chunks) | `sample_id_1/chunk_000` <br> `sample_id_1/chunk_001` |
| **Hallo3** | Flat | `sample_id_1` <br> `sample_id_2` |

### Notes
- **Storage:** All data is stored in half precision (float16) with gzip compression
- **Audio:** Sample rate: 16kHz, processed through wav2vec2 feature extractor
- **Motion latents:** Shape varies by dataset structure:
  - Flat datasets: `[num_frames, motion_dim]` 
  - Chunked datasets: `[60, motion_dim]` per chunk

### Dataset Preprocessing Scripts
> **Note:** You may need to modify paths in these scripts according to your specific setup

#### Step 1: Face Detection
```bash
conda activate FLOAT_detect
PYTHONPATH=./ python tools/detect_faces_video.py
```

Detect faces in video files using a face detector. This is necessary to make the crop ratio consistent over the training set. It uses a different detector than the current main data preprocessing pipeline.

#### Step 2: Video Cropping
```bash
conda activate FLOAT_detect
PYTHONPATH=./ python tools/crop_video.py
```

Crop videos around detected faces using the detection results from Step 1.

#### Step 3: Motion Latent Extraction
**Script:** `scripts/parallel_preprocess_video.sh`

```bash
conda activate FLOAT
```

This step extracts motion latents from cropped videos and saves the processed data to HDF5 files.

**Prerequisites:**
1. Prepare a text file containing video paths, where each line is the relative file path with respect to `DATASET_ROOT_DIR`
2. Name the file following the convention: `{DATASET_NAME}_{MODE}_video_paths.txt`
   - Example: `AmplifyMeHub_listening_video_paths.txt`, `TheSkinDeep_talking_video_paths.txt`

**Usage:**
```bash
bash ./scripts/parallel_preprocess_video.sh 1,2,3 {DATASET_NAME} talking 128 checkpoints/path/to/your/float.pth
```

**Parameters:**
- `1,2,3` - GPU IDs to use for parallel processing
- `{DATASET_NAME}` - Dataset identifier (HDTF, RAVDESS, RealTalkListening, TheSkinDeep, PsychologyIs, AmplifyMeHub, TheWellnessTheory)
- `talking` - Processing mode (talking/listening)
- `128` - Batch size for processing
- `checkpoints/path/to/your/float.pth` - Path to FLOAT model checkpoint

## Training

### 1. Configure Training Parameters
Edit `scripts/train_multigpu.sh` to set your training configuration:

| Parameter | Description | Example |
|-----------|-------------|---------|
| `gpus` | GPU IDs to use | `gpus=0,1` or `gpus=3,4` |
| `epoch` | Number of training epochs | `epoch=350` |
| `batch_size` | Batch size per GPU (total batchsize will be multiplied by the number of GPUs) | `batch_size=128` |
| `lr` | Learning rate | `lr=1e-3` |
| `gc` | Gradient clipping threshold | `gc=1.0` |
| `data_root_dir` | Path to your data folder | `/path/to/your/data/` |

### 2. Start Training
```bash
bash scripts/train_multigpu.sh
```
Training will save the following results to `./checkpoints/{exp_id}/`:

- **Model Checkpoints**: `{epoch}.pth` - Contains model weights and optimizer states
- **Inference Results**: `results/*.mp4` - Intermediate validation videos generated during training
- **Training Logs**: `training.log` - Detailed training progress and metrics
- **Experiment Tracking**: Wandb logs (if enabled) - Real-time training visualization

## Inference

### Basic Usage
```bash
python generate.py \
    --ref_path assets/sam_altman.webp \
    --aud_path assets/aud-sample-vs-1.wav \
    --seed 15 \
    --a_cfg_scale 2 \
    --e_cfg_scale 1 \
    --ckpt_path ./checkpoints/float.pth
```

**Expected Output**: The script will generate a talking head video combining the reference face with the input audio, saved as an MP4 file.

### Parameters
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--ref_path` | Path to reference image | Required |
| `--aud_path` | Path to audio file | Required |
| `--seed` | Random seed for reproducibility | `42` |
| `--a_cfg_scale` | Audio classifier-free guidance scale | `2` |
| `--e_cfg_scale` | Emotion classifier-free guidance scale | `1` |
| `--ckpt_path` | Path to model checkpoint | Required |


### Failure Detection
To enable failure detection during the inference, simply add the ```--detect_failure_case``` flag.

For quality analysis and failure detection of generated videos, see [Failure Detection Documentation](run_failure_detection.md).


## Tools

We keep utility scripts in the `tools/` directory. 

> **Note:** You may need to modify paths in these scripts according to your specific setup.

### Dataset Tools

| Tool | Description | Command |
|------|-------------|---------|
| **Test Datasets** | Validate dataset loading and structure | `PYTHONPATH=./ python tools/test_datasets.py` |
| **Visualize Datasets** | Validate and visualize dataset contents | `PYTHONPATH=./ python tools/validate_dataset.py [DATASET]` |
| **Prepare clean dataset** | | |

**Dataset Visualization Examples:**
```bash
# Validate individual datasets
PYTHONPATH=./ python tools/validate_dataset.py RAVDESS
PYTHONPATH=./ python tools/validate_dataset.py HDTF
PYTHONPATH=./ python tools/validate_dataset.py TFHP
PYTHONPATH=./ python tools/validate_dataset.py Hallo3
PYTHONPATH=./ python tools/validate_dataset.py TheSkinDeepListening
PYTHONPATH=./ python tools/validate_dataset.py TheSkinDeepTalking
PYTHONPATH=./ python tools/validate_dataset.py PsychologyIsListening
PYTHONPATH=./ python tools/validate_dataset.py PsychologyIsTalking
PYTHONPATH=./ python tools/validate_dataset.py AmplifyMeHubListening
PYTHONPATH=./ python tools/validate_dataset.py AmplifyMeHubTalking
PYTHONPATH=./ python tools/validate_dataset.py TheWellnessTheoryListening
PYTHONPATH=./ python tools/validate_dataset.py TheWellnessTheoryTalking
```

If you are using your own LIA or LIA-X, set the `--lia_path`, `--lia_version` and `--output` parameters accordingly. Here's an example: 
```bash
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=1 python tools/validate_dataset.py TheWellnessTheoryListening \
--lia_version LIA_v3 \
--lia_path checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth \
--output dataset_validation_LIA_v3/TheWellnessTheoryListening
```

Example for different sample durations:
```bash
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=1 python tools/validate_dataset.py HDTF \
--window_size 125 \
--curr_window_size 75 \
--output dataset_validation_highres/HDTF_5sec
```

Example for LIA-X:
```bash
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=1 python tools/validate_dataset.py RAVDESS \
--lia_version LIA_X \
--output dataset_validation_LIA-X/RAVDESS
```

Example for using the `relative` option & save the reference videos:
```bash
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=2 python tools/validate_dataset.py SeamlessV3TinyListening \
--lia_version LIA_X \
--ref_path assets/sam_altman_neutral.png \
--ref_video_dir /data/Seamless/v3/ \
--use_relative_latent \
--output data/motion_transfer/SeamlessV3TinyListening/v1/SamAltman/ \
--selection_method random
```

### Model Tools

| Tool | Description | Command |
|------|-------------|---------|
| **Test Reconstruction** | Test motion autoencoder reconstruction quality | `PYTHONPATH=./ python tools/test_reconstruction.py` |
| **Prepare Inference Data** | Prepare data for intermediate visualization during training | See examples below |

#### Prepare Inference Data Examples

**Example 1: Original FLOAT with LIA**
```bash
PYTHONPATH=./ python tools/prepare_inference_sample.py
```

**Example 2: LIA-X**
```bash
PYTHONPATH=./ python tools/prepare_inference_sample.py --lia_version LIA_X --dim_m 40
```

### Training on Cloud Service
Check [README_GCP_SkyPilot.md](README_GCP_SkyPilot.md) for training on Google Cloud Platform (GCP) with SkyPilot.

## Ongoing Future Work
Check **LeanVAE + FLOAT** with this [link](https://github.com/Atmanity/audio-to-avatar-v2/tree/feat/LeanVAE-FLOAT)!