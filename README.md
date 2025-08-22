## Getting Started
### Requirements
```bash
### 1. Create Conda Environment
conda create -n FLOAT python=3.8.5
conda activate FLOAT

### 2. Install torch and requirements
sh environments.sh

# or manual installation
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

### 3. For LIA-X
conda install -y -c nvidia cuda-toolkit=11.8
conda install -c nvidia/label/cuda-11.8.0 -y cudnn
conda install -y -c conda-forge ninja

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export CPLUS_INCLUDE_PATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPLUS_INCLUDE_PATH
export LIBRARY_PATH=$CONDA_PREFIX/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
conda list | grep cuda # Check this result to make sure that the cuda version matches the cuda version of torch

### 4. For detection (optional)
pip install onnxruntime-gpu==1.18.0

# Install CUDA runtime
conda install -c nvidia cuda-runtime=11.8

# Setup CUDA environment
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
echo 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' \
     >  "$CONDA_PREFIX/etc/conda/activate.d/cuda-libs.sh"
chmod +x "$CONDA_PREFIX/etc/conda/activate.d/cuda-libs.sh"

# Install cuDNN
conda install -c anaconda cudnn=9.1.1.17
```

### Preparing checkpoints

#### 1. Download Checkpoints

- Download checkpoints manually from this [google-drive](https://drive.google.com/file/d/1rvWuM12cyvNvBQNCLmG4Fr2L1rpjQBF0/view?usp=sharing).
- Download LIA-X checkpoint from [huggingface][https://huggingface.co/YaohuiW/LIA-X/tree/main]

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
└── wav2vec-english-speech-emotion-recognition/     # 😊 emotion encoder
    ├── .gitattributes
    ├── config.json
    ├── preprocessor_config.json
    ├── pytorch_model.bin
    ├── README.md
    └── training_args.bin
```


### Preparing datasets
Copy the preprocessed dataset files from `a1:/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/` to your data folder.

#### Data Folder Structure
```bash
./data/
|-- data_inference.pth                      # 64M - inference data
|-- hallo3_preprocessed.h5                  # 23G - Hallo3 dataset
|-- hallo3_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.7.csv # 221K - Hallo3 list of pseudo-labeled clean video ids 
|-- hdtf_preprocessed.h5                    # 3.1G - HDTF dataset (deprecated)
|-- ravdess_preprocessed.h5                 # 415M - RAVDESS dataset (deprecated)
|-- tfhp_preprocessed.h5                    # 2.1G - TFHP dataset
|-- the-skin-deep_listening_preprocessed.h5 # 4.0G - The Skin Deep Listening dataset (deprecated)
|-- the-skin-deep_talking_preprocessed.h5   # 5.7G - The Skin Deep Talking dataset
|-- TheSkinDeep_listening_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv # ~30% of the whole data
|-- TheSkinDeep_talking_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- psychology-is_listening_preprocessed.h5     # 2.2G (deprecated)
|-- psychology-is_talking_preprocessed.h5       #
|-- PsychologyIs_listening_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- PsychologyIs_talking_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- amplify-me-hub_listening_preprocessed.h5    # 1.3G (deprecated)
|-- amplify-me-hub_talking_preprocessed.h5      # 1.7G
|-- AmplifyMeHub_listening_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
'-- AmplifyMeHub_talking_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- the-wellness-theory_listening_preprocessed.h5 # 318M (deprecated)
|-- TheWellnessTheory_listening_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- TheWellnessTheory_talking_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- real-talk_listening_preprocessed.h5         # 7.0G
|-- hdf5_highres/HDTF_preprocessed.h5                           # 3.2G (higher resolution)
|-- hdf5_highres/RAVDESS_preprocessed.h5                        # 534M (higher resolution)
|-- hdf5_highres/TheSkinDeep_listening_preprocessed.h5          # 4.0G (higher resolution)
|-- hdf5_highres/PsychologyIs_listening_preprocessed.h5         # 2.2G (higher resolution)
|-- hdf5_highres/AmplifyMeHub_listening_preprocessed.h5         # 2.4G (higher resolution)
|-- hdf5_highres/TheWellnessTheory_listening_preprocessed.h5    # 318M (higher resolution)
|-- csvs_iqa50/Hallo3_visual_quality.csv
|-- csvs_iqa50/RealTalk_visual_quality.csv
|-- csvs_iqa50/PsychologyIs_visual_quality.csv
|-- csvs_iqa50/AmplifyMeHub_visual_quality.csv
|-- csvs_iqa50/TheWellnessTheory_visual_quality.csv
'-- 
```

#### Dataset Sizes
| Dataset | File Size | Description |
|---------|-----------|-------------|
| **Hallo3** | 23G | Hallo3 dataset |
| **HDTF** | 3.2G | High-Definition Talking Face dataset (higher resolution) |
| **RAVDESS** | 534M | Ryerson Audio-Visual Database of Emotional Speech and Song (higher resolution) |
| **TFHP** | 2.1G | Talking Face with Head Poses dataset |
| **TheSkinDeepListening** | 4.0G | The Skin Deep conversation dataset (listening-only, higher resolution) |
| **TheSkinDeepTalking** | 5.6G | The Skin Deep conversation dataset (talking-only) |
| **PsychologyIsListening** | 2.2G | Psychology Is conversation dataset (listening-only, higher resolution) |
| **AmplifyMeHubListening** | 2.4G | AmplifyMe Hub conversation dataset (listening-only, higher resolution) |
| **TheWellnessTheoryListening** | 318M | The Wellness Theory conversation dataset (listening-only, higher resolution) |
| **RealTalkListening** | 7.0G | Real Talk conversation dataset (listening-only) |

#### The hdf5 file structure

**Common Structure:**
All datasets share the same high-level HDF5 structure:

```bash
./data/hdf5_highres/{dataset}_preprocessed.h5
├── r_s/                        # 🎯 Motion representations/latents (dataset-specific organization)
├── audio/                      # 🎵 Normalized audio data (same structure as r_s)
├── scores/                     # 🎵 Optional speak scores extracted from [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) (same structure as r_s)
└── metadata/                   # 📊 Metadata for each sample (same structure as r_s)
    └── */                     # Groups containing metadata attributes
        └── num_frame          # Number of frames in the video chunk (Unused)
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
| **TFHP** | Nested (video → subdir → chunks) | `video_id1/subdir_1/chunk_000` <br> `video_id1/subdir_1/chunk_001` |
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
**Script:** `tools/detect_faces_video.py`

Detect faces in video files using a face detector. This is necessary to make the crop ratio consistent over the training set. It uses a different detector than the current main data preprocessing pipeline.

#### Step 2: Video Cropping
**Script:** `tools/crop_video.py`

Crop videos around detected faces using the detection results from Step 1.

#### Step 3: Motion Latent Extraction
**Script:** `scripts/parallel_preprocess_video.sh`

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


#### Step 4: LIA-Friendly Filtering (Optional)
**Script:** `tools/filter_LIA_friendly_only.py`

Filter for LIA-friendly samples and generate a CSV file with clean video IDs.

**Prerequisites:**
- Update the script to include only necessary datasets (modify line 201 in `tools/filter_LIA_friendly_only.py`)
- Define appropriate dataset classes before running
- Ensure you have the classifier files:
  - `hallo3_labler_train_ratio_0.9_val_ratio_0.1.npy`
  - `hallo3_labler_scaler_stats_train_ratio_0.9_val_ratio_0.1.npz`
  
**Classifier Location:** Available at `/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/filtering_tools/` on a1 server.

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

### Parameters
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--ref_path` | Path to reference image | Required |
| `--aud_path` | Path to audio file | Required |
| `--seed` | Random seed for reproducibility | `42` |
| `--a_cfg_scale` | Audio classifier-free guidance scale | `2` |
| `--e_cfg_scale` | Emotion classifier-free guidance scale | `1` |
| `--ckpt_path` | Path to model checkpoint | Required |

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

If you are using your own LIA, set the `--lia_path`, `--root_dir`, and `--output` parameters accordingly. Here's an example: 
```bash
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=1 python tools/validate_dataset.py TheWellnessTheoryListening \
--lia_path checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth \
--root_dir ./data_LIA_v3 \
--output dataset_validation_LIA_v3/TheWellnessTheoryListening
```

If you are using LIA-X, set `--LIA-X`, `--root-dir`, and `--output` parameters accordingly. Here's an example:
```bash
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=1 python tools/validate_dataset.py RAVDESS \
--LIA-X \
--output dataset_validation_LIA-X \
--root_dir ./data_LIA_X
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

**Example 2: LIA-X with Custom Dimensions**
```bash
PYTHONPATH=./ python tools/prepare_inference_sample.py --LIA-X --dim_m 40
```
