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

### 3. For detection (optional)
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

Download checkpoints manually from this [google-drive](https://drive.google.com/file/d/1rvWuM12cyvNvBQNCLmG4Fr2L1rpjQBF0/view?usp=sharing).

#### 2. Checkpoint Organization

The checkpoints should be organized as follows:
```bash
./checkpoints/
├── checkpoints_here
├── float.pth                                       # 🎯 main model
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
|-- data_inference.pth            # 64M - inference data
|-- hallo3_preprocessed.h5        # 23G - Hallo3 dataset
|-- hallo3_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.7.csv # 221K - Hallo3 list of pseudo-labeled clean video ids 
|-- hdtf_preprocessed.h5          # 3.1G - HDTF dataset
|-- ravdess_preprocessed.h5       # 415M - RAVDESS dataset
|-- tfhp_preprocessed.h5          # 2.1G - TFHP dataset
|-- the-skin-deep_listening_preprocessed.h5 # 4.0G - The Skin Deep Listening dataset
|-- the-skin-deep_talking_preprocessed.h5   # 5.7G - The Skin Deep Talking dataset
|-- TheSkinDeep_listening_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv # ~30% of the whole data
|-- TheSkinDeep_talking_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- psychology-is_listening_preprocessed.h5 # 2.2G
|-- psychology-is_talking_preprocessed.h5   #
|-- PsychologyIs_listening_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- PsychologyIs_talking_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
|-- amplify-me-hub_listening_preprocessed.h5  # 1.3G
|-- amplify-me-hub-is_talking_preprocessed.h5 #
|-- AmplifyMeHub_listening_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
'-- AmplifyMeHub_talking_labler_pseudo_labels_train_ratio_0.9_val_ratio_0.1_POS_TH_0.06.csv #
```

#### Dataset Sizes
| Dataset | File Size | Description |
|---------|-----------|-------------|
| **Inference Data** | 64M | Pre-processed inference samples |
| **Hallo3** | 25G | Hallo3 dataset |
| **HDTF** | 2.6G | High-Definition Talking Face dataset |
| **RAVDESS** | 415M | Ryerson Audio-Visual Database of Emotional Speech and Song |
| **The Skin Deep Listening** | 4.0G | The Skin Deep conversation dataset (listening-only) |
| **The Skin Deep Talking** | 5.7G | The Skin Deep conversation dataset (talking-only) |
| **TFHP** | 2.1G | Talking Face with Head Poses dataset |

The hdf5 file structure:
Each hdf5 file contains the following main groups:
```bash
./data/{dataset}_preprocessed.h5
├── r_s/                        # Motion representations/latents
│   ├── RAVDESS (flat):
│   │   ├── Actor_01_01-01-01-01-01-01-01    # Motion latents (shape: [num_frames, motion_dim])
│   │   ├── Actor_01_01-01-01-01-01-02-01
│   │   └── ...
│   ├── HDTF (nested by actor):
│   │   ├── RD_Radio10_000/
│   │   │   ├── chunk_000       # Motion latents (shape: [60, motion_dim])
│   │   │   ├── chunk_001
│   │   │   └── ...
│   │   └── RD_Radio11_000/
│   │       └── ...
│   ├── The Skin Deep (nested by video):
│   │   ├── video_000/
│   │   │   ├── listener_8      # Motion latents (shape: [num_frames, motion_dim])
│   │   │   │   ├── chunk_000   # Motion latents (shape: [60, motion_dim])
│   │   │   │   ├── chunk_001
│   │   │   │   └── ...
│   │   │   ├── listener_9
│   │   │   └── ...
│   │   └── video_001/
│   │       ├── listener_1
│   │       └── ...
│   │
│   ├── TFHP (nested by sample/subdir):
│   │   ├── video_id1/
│   │   │   ├── subdir_1/
│   │   │   │   ├── chunk_000   # Motion latents (shape: [60, motion_dim])
│   │   │   │   ├── chunk_001
│   │   │   │   └── ...
│   │   │   └── subdir_2/
│   │   │       └── ...
│   │   └── video_id2/
│   │       └── ...
│   │
│   └── Hallo3 (flat):
│       ├── sample_id_1         # Motion latents (shape: [num_frames, motion_dim])
│       ├── sample_id_2
│       └── ...
│
├── audio/                      # 🎵 Normalized audio data (same structure as r_s)
│                               # Audio shape: [num_audio_samples] for full sequences, [audio_samples_per_chunk] for chunks
└── metadata/                   # Metadata for each sample (same structure as r_s)
    └── */                     # Groups containing metadata attributes
        └── num_frame          # Number of frames in the video chunk (Unused)
```

### Notes
- **Storage:** All data is stored in half precision (float16) with gzip compression
- **Audio:** Sample rate: 16kHz, processed through wav2vec2 feature extractor

### Sample ID Formats
| Dataset | Structure | Sample ID Format |
|---------|-----------|------------------|
| **RAVDESS** | Flat | `Actor_XX_video-name` |
| **HDTF** | Nested (video_id → chunks) | `video_id/chunk_XXX` |
| **The Skin Deep** | Nested (video → listener → chunks) | `video_XXX/listener_XXX/chunk_XXX` |
| **TFHP** | Nested (sample → subdir → chunks) | `video_id/subdir/chunk_XXX` |
| **Hallo3** | Flat | `sample_id` |

### Dataset Preprocessing Scripts
> **Note:** You may need to modify paths in these scripts according to your specific setup

| Dataset | Preprocessing Script |
|---------|---------------------|
| **RAVDESS** | `bash scripts/parallel_preprocess_RAVDESS.sh` |
| **HDTF** | `bash scripts/parallel_preprocess_HDTF.sh` |
| **The Skin Deep** | `bash scripts/parallel_preprocess_the-skin-deep.sh` |
| **Hallo3** | `bash scripts/parallel_preprocess_hallo3.sh` |

## Training

### 1. Configure Training Parameters
Edit `scripts/train_multigpu.sh` to set your training configuration:

| Parameter | Description | Example |
|-----------|-------------|---------|
| `gpus` | GPU IDs to use | `gpus=0,1` or `gpus=3,4` |
| `epoch` | Number of training epochs | `epoch=350` |
| `batch_size` | Total batch size (will be divided by the number of GPUs) | `batch_size=128` |
| `lr` | Learning rate | `lr=1e-4` |
| `gc` | Gradient clipping threshold | `gc=1.0` |
| `data_root_dir` | Path to your data folder | `/path/to/your/data/` |

### 2. Start Training
```bash
bash scripts/train_multigpu.sh
```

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
PYTHONPATH=./ python tools/validate_dataset.py Hallo3
PYTHONPATH=./ python tools/validate_dataset.py TFHP
PYTHONPATH=./ python tools/validate_dataset.py TheSkinDeepListening
PYTHONPATH=./ python tools/validate_dataset.py TheSkinDeepTalking
PYTHONPATH=./ python tools/validate_dataset.py PsychologyIsListening
PYTHONPATH=./ python tools/validate_dataset.py PsychologyIsTalking
PYTHONPATH=./ python tools/validate_dataset.py AmplifyMeHubListening
PYTHONPATH=./ python tools/validate_dataset.py AmplifyMeHubTalking
```

### Model Tools

| Tool | Description | Command |
|------|-------------|---------|
| **Test Reconstruction** | Test motion autoencoder reconstruction quality | `PYTHONPATH=./ python tools/test_reconstruction.py` |
| **Prepare Inference Data** | Prepare data for intermediate visualization during training | `PYTHONPATH=./ python tools/prepare_inference_sample.py` |
