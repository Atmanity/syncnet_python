- Prepare HDTF dataset
```
# Process clipped videos and save the cropped videos
bash scripts/prepare_HDTF.sh
# Process clipped & cropped videos and save the frames and audios
bash scripts/extract_frames_HDTF.sh

# Extract motion latents and save to h5 file
PYTHONPATH=./ python tools/prepare_HDTF_h5.py

```

- Test datasets
```
PYTHONPATH=./ python tools/test_datasets.py
```

- Visualize dataset
```
PYTHONPATH=./ python tools/validate_dataset.py RAVDESS
PYTHONPATH=./ python tools/validate_dataset.py HDTF
PYTHONPATH=./ python tools/validate_dataset.py TFHP
```

- Test reconstruction quality of the motion autoencoder
```
PYTHONPATH=./ python tools/test_reconstruction.py
```

- Train
```
# Prepare inference data
PYTHONPATH=./ python tools/prepare_inference_sample.py

# Run training using a single GPU
bash scripts/train.sh

# To run training using multiple GPUs, see example
bash scripts/train_multigpu.sh
```
