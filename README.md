- Prepare HDTF dataset
```
# Process clipped videos and save the cropped videos
bash scripts/prepare_HDTF.sh
# Process clipped & cropped videos and save the frames and audios
bash scripts/extract_frames_HDTF.sh
```

- Test datasets
```
PYTHONPATH=./ python tools/test_datasets.py
```

- Visualize dataset
```
PYTHONPATH=./ python tools/validate_dataset.py RAVDESS
PYTHONPATH=./ python tools/validate_dataset.py HDTF
```

- Train
```
bash scripts/train.sh
```