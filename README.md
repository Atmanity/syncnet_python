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
conda install -c nvidia cuda-runtime=11.8
#
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
echo 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' \
     >  "$CONDA_PREFIX/etc/conda/activate.d/cuda-libs.sh"
chmod +x "$CONDA_PREFIX/etc/conda/activate.d/cuda-libs.sh"
#
conda install -c anaconda cudnn=9.1.1.17
```

### Preparing checkpoints

1. Download checkpoints

    Download checkpoints manually from this [google-drive](https://drive.google.com/file/d/1rvWuM12cyvNvBQNCLmG4Fr2L1rpjQBF0/view?usp=sharing).

2. The checkpoints should be organized as follows:
    ```bash
    ./checkpoints
    |-- checkpoints_here
    |-- float.pth                                       # main model
    |-- wav2vec2-base-960h/                             # audio encoder
    |   |-- .gitattributes
    |   |-- config.json
    |   |-- feature_extractor_config.json
    |   |-- model.safetensors
    |   |-- preprocessor_config.json
    |   |-- pytorch_model.bin
    |   |-- README.md
    |   |-- special_tokens_map.json
    |   |-- tf_model.h5
    |   |-- tokenizer_config.json
    |   '-- vocab.json
    '-- wav2vec-english-speech-emotion-recognition/     # emotion encoder
        |-- .gitattributes
        |-- config.json
        |-- preprocessor_config.json
        |-- pytorch_model.bin
        |-- README.md
        '-- training_args.bin
    ```
   - W2V based models could be found in the links: [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) and [wav2vec-english-speech-emotion-recognition](https://huggingface.co/r-f/wav2vec-english-speech-emotion-recognition).


### Preparing datasets
Copy the preprocessed dataset files from `a1:/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/` to your data folder.

The data folder should be organized as follows:
```bash
./data/
|-- data_inference.pth            # 64M - inference data
|-- hdtf_preprocessed.h5          # 2.6G - HDTF dataset
|-- ravdess_preprocessed.h5       # 415M - RAVDESS dataset
|-- the-skin-deep_preprocessed.h5 # 1.9G - The Skin Deep dataset
'-- tfhp_preprocessed.h5          # 2.1G - TFHP dataset
```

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
│   │   │   ├── chunk_000     # Motion latents (shape: [60, motion_dim])
│   │   │   ├── chunk_001
│   │   │   └── ...
│   │   └── RD_Radio11_000/
│   │       └── ...
│   ├── The Skin Deep (nested by video):
│   │   ├── video_000/
│   │   │   ├── listener_8     # Motion latents (shape: [num_frames, motion_dim])
│   │   │   │   ├── chunk_000  # Motion latents (shape: [60, motion_dim])
│   │   │   │   ├── chunk_001
│   │   │   │   └── ...
│   │   │   ├── listener_9
│   │   │   └── ...
│   │   └── video_001/
│   │       ├── listener_1
│   │       └── ...
│   └── TFHP (nested by sample/subdir):
│       ├── video_id1/
│       │   ├── subdir_1/
│       │   │   ├── chunk_000  # Motion latents (shape: [60, motion_dim])
│       │   │   ├── chunk_001
│       │   │   └── ...
│       │   └── subdir_2/
│       │       └── ...
│       └── video_id2/
│           └── ...
├── audio/                      # Normalized audio data (same structure as r_s)
│                               # Audio shape: [num_audio_samples] for full sequences, [audio_samples_per_chunk] for chunks
└── metadata/                   # Metadata for each sample (same structure as r_s)
    └── */                     # Groups containing metadata attributes
        └── num_frame          # Number of frames in the video chunk (Unused)
```

**Notes:**
- All data is stored in half precision (float16) with gzip compression
- RAVDESS: sample_id format is `Actor_XX_video-name` (flat structure)
- HDTF: sample_id format is `video_id/chunk_XXX` (nested: actor → chunks)
- The Skin Deep: sample_id format is `video_XXX/listener_XXX/chunk_XXX` (nested: video_listener → chunks)
- TFHP: sample_id format is `video_id/subdir/chunk_XXX` (nested: sample → subdir → chunks)
- Audio sample rate: 16kHz, processed through wav2vec2 feature extractor

We used following scripts to prepare the hdf5 files. (Note that you may need to modify the paths in these scripts according to your specific setup)

- RAVDESS dataset
```bash
bash scripts/parallel_preprocess_RAVDESS.sh
```

- HDTF dataset
```bash
```

- The Skin Deep dataset
```bash
bash scripts/parallel_preprocess_the-skin-deep.sh
```

- Hallo3 dataset

## Training
1. Configure your training parameters in `scripts/train_multigpu.sh`:
   - Set `gpus` to specify which GPUs to use (e.g., `gpus=0,1` or `gpus=3,4`)
   - Adjust `epoch`, `batch_size`, `lr`, `gamma`, and `gc` as needed
   - Update the `data_root_dir` to your local data folder location

2. Run the training script:
```
bash scripts/train_multigpu.sh
```

## Inference
```bash
python generate.py \
    --ref_path assets/sam_altman.webp \ 
    --aud_path assets/aud-sample-vs-1.wav \
    --seed  15 \ 
    --a_cfg_scale 2 \
    --e_cfg_scale 1 \
    --ckpt_path ./checkpoints/float.pth
```

## Tools
We keep utility scripts in the `tools/` directory. Note that you may need to modify the paths in these scripts according to your specific setup.

- Test datasets
```bash
PYTHONPATH=./ python tools/test_datasets.py
```

- Visualize datasets
```bash
PYTHONPATH=./ python tools/validate_dataset.py RAVDESS
PYTHONPATH=./ python tools/validate_dataset.py HDTF
PYTHONPATH=./ python tools/validate_dataset.py TFHP
```

- Test reconstruction quality of the motion autoencoder
```bash
PYTHONPATH=./ python tools/test_reconstruction.py
```

- Prepare inference data for intermediate visualization during training
```bash
PYTHONPATH=./ python tools/prepare_inference_sample.py
```
