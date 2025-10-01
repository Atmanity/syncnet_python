# Failure Detection Feature

## Introduction

The `--detect_failure_case` feature is a diagnostic tool that analyzes the quality and consistency of generated avatar videos by comparing the original motion latent representations with the reconstructed ones.

This feature helps identify three types of potential issues in the generated videos:
1. **Broken**: Overall reconstruction quality is completely failed or flickering
2. **Ghost Effect**: Frame-by-frame inconsistencies that may cause sudden blurriness/artifacts. Usually happens when the audio value is very low.
3. **Weird Motion**: Unusual motion patterns that deviate from expected behavior

The detection system uses various metrics including Frobenius norm error, explained variance, cosine similarity, and statistical analysis to identify these failure cases.

## How to Use

### Command Line Usage

To enable failure detection during the inference, when running `generate.py`, simply add the `--detect_failure_case` flag to your command:

```bash
python generate.py \
    --ref_path /path/to/reference/image.png \
    --aud_path /path/to/audio/file.wav \
    --seed 15 \
    --a_cfg_scale 2 \
    --e_cfg_scale 1 \
    --ckpt_path /path/to/checkpoint.pth \
    --detect_failure_case \
```
Note that to reproduce the ghost effect, you need to manually set the audio value to zero at [here](https://github.com/Atmanity/audio-to-avatar-v2/blob/feat/failure_case_detection/generate.py#L242).

## Output Result Structure

When `--detect_failure_case` is enabled, the system creates a timestamped directory in the results folder containing the following files:

### Directory Structure
```
results/
└── failure_case_YYYY-MM-DDTHH-MM-SS/
  ├── detect_result.pkl # Detailed analysis results (pickle format)
  ├── detect_result.json # Summary results (JSON format)
  ├── std_length_diff_steps.png # Visualization plot
  └── video_result.mp4 # Copy of the generated video
```


### JSON Output (`detect_result.json`)

The JSON file contains a summary of the analysis with the following structure:

```json
{
  "average_over_frames": {
    "avg_frob_err": 0.0234,
    "avg_explained_var": 0.9876,
    "avg_cos": 0.9234,
    "avg_std_all_frames_ori": 0.1234,
    "avg_std_all_frames_recon": 0.1200,
    "avg_length_all_frames_ori": 1.2345,
    "avg_length_all_frames_recon": 1.2300
  },
  "failure_flag": {
    "broken_flag": false,
    "ghost_flag": false,
    "weird_motion_flag": false,
    "error_msg": ""
  },
  "changepoints": {
    "changepoints_std": [45, 78, 120],
    "changepoints_length": [46, 79, 121],
    "change_frequency_std": 0.12,
    "change_frequency_length": 0.13
  },
  "image": "/path/to/reference/image.png",
  "audio": "/path/to/audio/file.wav",
  "model": "/path/to/checkpoint.pth",
  "video_result": "/path/to/generated/video.mp4",
  "use_fake_silence": false
}
```

### Key Metrics Explained

#### Average Over Frames
- **`avg_frob_err`**: Average Frobenius norm error (lower is better, threshold: 0.05)
- **`avg_explained_var`**: Average explained variance (higher is better, threshold: 0.9)
- **`avg_cos`**: Average cosine similarity (higher is better, threshold: 0.9)
- **`avg_std_all_frames_ori/recon`**: Average standard deviation of original/reconstructed frames
- **`avg_length_all_frames_ori/recon`**: Average vector length of original/reconstructed frames

#### Failure Flags
- **`broken_flag`**: Indicates overall reconstruction quality issues
- **`ghost_flag`**: Indicates frame-by-frame inconsistencies (flickering/artifacts)
- **`weird_motion_flag`**: Indicates unusual motion patterns
- **`error_msg`**: Detailed error messages explaining detected issues

#### Change Points
- **`changepoints_std/length`**: Frame indices where significant changes in std/length are detected
- **`change_frequency_*`**: Frequency of detected changes (0.0 to 1.0)

### Visualization

The `std_length_diff_steps.png` file contains plots showing:
- Standard deviation differences between original and reconstructed frames over time
- Length differences between original and reconstructed frames over time
- Vertical lines marking detected change points
- Time axis in seconds for easy interpretation

### Pickle Output (`detect_result.pkl`)

The `detect_result.pkl` contains the complete analysis data including:
- Per-frame metrics for detailed analysis
- Original and reconstructed motion latent tensors
- All intermediate calculations
- Full changepoint detection results

```pickle
{
  "per_frame": {
    "sample_ori": {
      "mean": [0.123, 0.124, 0.125, ...],      # Per-frame mean values
      "std": [0.456, 0.457, 0.458, ...],       # Per-frame std values
      "length": [1.234, 1.235, 1.236, ...]     # Per-frame vector lengths
    },
    "sample_recon": {
      "mean": [0.122, 0.123, 0.124, ...],      # Reconstructed per-frame means
      "std": [0.455, 0.456, 0.457, ...],       # Reconstructed per-frame stds
      "length": [1.233, 1.234, 1.235, ...]     # Reconstructed per-frame lengths
    },
    "frob_err": [0.012, 0.013, 0.014, ...],    # Per-frame Frobenius errors
    "cos": [0.923, 0.924, 0.925, ...]          # Per-frame cosine similarities
  },
  "average_over_frames": {
    "avg_frob_err": 0.0234,
    "avg_explained_var": 0.9876,
    "avg_cos": 0.9234,
    "avg_std_all_frames_ori": 0.1234,
    "avg_std_all_frames_recon": 0.1200,
    "avg_length_all_frames_ori": 1.2345,
    "avg_length_all_frames_recon": 1.2300
  },
  "changepoints": {
    "changepoints_std": [45, 78, 120],
    "changepoints_length": [46, 79, 121],
    "change_frequency_std": 0.12,
    "change_frequency_length": 0.13
  },
  "failure_flag": {
    "broken_flag": false,
    "ghost_flag": false,
    "weird_motion_flag": false,
    "error_msg": ""
  },
  "sample_ori": numpy_array,        # Original motion latent (512, T)
  "sample_recon": numpy_array,      # Reconstructed motion latent (512, T)
  "image": "/path/to/reference/image.png",
  "audio": "/path/to/audio/file.wav",
  "audio_wav2vec_feature": numpy_array,
  "model": "/path/to/checkpoint.pth",
  "video_result": "/path/to/generated/video.mp4"
}
```



## Detection Thresholds

The system uses the following thresholds to identify failure cases:

- **Frobenius Error**: > 0.05
- **Explained Variance**: < 0.9
- **Cosine Similarity**: < 0.9
- **Standard Deviation Difference**: < 1e-4 (for ghost detection)


## Example Output

When a failure is detected, you might see output like:
```Detect result saved at ./results/failure_case_2024-01-15T14-30-25
Plot saved at ./results/failure_case_2024-01-15T14-30-25/std_length_diff_steps.png
{
"failure_flag": {
"broken_flag": true,
"ghost_flag": false,
"weird_motion_flag": false,
"error_msg": "frob_err is too large (> 0.0500): 0.0678 \n"
}
}
```
This indicates that the generated video has reconstruction quality issues that exceed the acceptable threshold.






