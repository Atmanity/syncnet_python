## Getting Started
### Requirements
```bash
# 1. Create Conda Environment
conda create -n FLOAT python=3.8.5
conda activate FLOAT

# 2. Install torch and requirements
sh environments.sh

# or manual installation
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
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
Copy the preprocessed dataset files from `a1:/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/` to your data folder

### Training
1. Configure your training parameters in `scripts/train_multigpu.sh`:
   - Set `gpus` to specify which GPUs to use (e.g., `gpus=0,1` or `gpus=3,4`)
   - Adjust `epoch`, `batch_size`, `lr`, `gamma`, and `gc` as needed
   - Update the `data_root_dir` to your local data folder location

2. Run the training script:
```
bash scripts/train_multigpu.sh
```

### Inference
```bash
python generate.py \
    --ref_path assets/sam_altman.webp \ 
    --aud_path assets/aud-sample-vs-1.wav \
    --seed  15 \ 
    --a_cfg_scale 2 \
    --e_cfg_scale 1 \
    --ckpt_path ./checkpoints/float.pth
```

### Tools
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