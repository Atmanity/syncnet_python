# SMIRK Feature Extraction
These files are not usable in this repo or in FLOAT conda env. Please use them in SMIRK repo and env.

## Preparation
Follow the instructions in the SMIRK repository to prepare the environment and install the dependencies.
**Note**: If you encounter an error when running the command `pip install -r requirements.txt`, follow the instructions below:
1. Comment out `chumpy==0.70` in `requirements.txt`
2. Run `pip install -r requirements.txt`
3. Run `pip install chumpy --no-build-isolation`

The packages and dependencies should be installed successfully.

Then, move all the files in this directory to SMIRK's directory. The file structure should look like follow:
```bash
smirk/
├── assets/
├── configs/
├── (other smirk files & directories)...
├── generate_float_infer_data.py
├── generate_video_dataset_landmarks.py
├── parallel_preprocess_video.sh
└── prepare_video_dataset.py
```

## Run

### Reference Video Feature Generation
Generate the SMIRK features for a reference video for FLOAT inference

```bash
python generate_float_infer_data.py --input_path <Path to the reference video in mp4 format> --output_dir <Path to the directory you want to save the features>
```

E.g. The command below will generate SMIRK features for the reference video and save them as `phil_happy_smirk_feats.pth` in `ref_3d_feats/`
```bash
python generate_float_infer_data.py --input_path data/in-context/test_assets/PhilHellmuth/phil_happy.mp4 --output_dir ref_3d_feats/
```

### Video Dataset Feature Extraction
Generate the SMIRK features for all videos in a video dataset, e.g., HDTF, Hallo3, Interview_v3
```bash
bash parallel_preprocess_video.sh
```