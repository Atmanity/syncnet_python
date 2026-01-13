##### (All codes are tested on A1 server using corresponding environments.)

## Run the quantitative evaluation
```shell
python eval.py --gt_vid /path/to/real/vid --gen_vid /path/to/generated/vid
```
**Required Arguments**:
- `--gt_vid`: Path to ground truth video file
- `--gen_vid`: Path to generated video file

**Optional Arguments**:
- `--config`: Configuration file path (default: `config.yaml`)
- `--output_dir`: Override output directory from config
- `--device`: Override device from config (cuda/cpu)

**Note**
If running in the FLOAT conda environment, FVD requires additional libraries. See [FVD section](https://github.com/Atmanity/audio-to-avatar-v2/blob/feat/quantitative_eval/evals/README.md#2-fvd-16-frame-frechet-video-distance) below (option 2).

### Output
- Default Results Path: `./eval_results/quant_eval_YYYY-MM-DDTHH-MM-SS/metrics.json`
- JSON Output Structure:
```json
{
    "gt_vid": "/path/to/ground_truth.mp4",
    "gen_vid": "/path/to/generated.mp4",
    "config": "config.yaml",
    "fid": 45.2341,
    "fvd": 123.45,
    "csim": {
        "mean": 0.8234,
        "std": 0.1234,
        "count": 150
    },
    "lse": {
        "offset": 2.3456,
        "confidence": 0.8765,
        "distance": 1.2345
    }
}
```

## Run the metric individually
### **1. FID (Frechet Inception Distance)**

Simply run the following code with the float environment:

```shell
conda activate float

python fid.py --gt-vid /your/path/to/the/real/vid --gen-vid /your/path/to/the/generated/vid
```

<u>For FID, The lower, the better. (Best / Worst results in paper for HDTF: 21.100 / 71.952)</u>

---

### **2. FVD (16-frame Frechet Video Distance)**

**Need to install a separate enviroment with EXACTLY what `requirements.txt` says.**

```shell
# (option 1) create a new conda env for FVD
conda create -n fvd python=3.9

conda activate fvd

pip install -r requirements.txt

# (option 2) just install the missing TensorFlow dependencies in FLOAT env
pip install tensorflow==2.11.0
pip install tensorflow-estimator==2.11.0
pip install tensorflow-gan==2.1.0
pip install tensorflow-hub==0.12.0
pip install tensorflow-probability==0.16.0
pip install six tqdm

# run the script
python fvd_run.py --gt_vid /your/path/to/the/real/vid --gen_vid /your/path/to/the/generated/vid
```

<u>For FVD, The lower, the better. (Best / Worst results in paper for HDTF: 162.052 / 339.058)</u>

---


### **3. CSIM (Cosine Similarity of Identity Embedding)**

* Make sure you have clone the [`arcface_torch` PyTorch repo](https://github.com/dominhhieu1019/arcface_torch#) and download the ResNet-100-based backbone weight file `backbone.pth`.

* Can use the float environment to run this.

```shell
conda activate float

python csim.py --gt-vid /your/path/to/the/real/vid --gen-vid /your/path/to/the/generated/vid
```

<u>For CSIM, The higher, the better. (Best / Worst results in paper for HDTF: 0.869 / 0.626)</u>

---


### **4. LSE-C / LSE-D (Lip-Sync Error Confidence / Distance)**

* Make sure you have clone the [`Wav2Lip`](https://github.com/Rudrabha/Wav2Lip/tree/master) and [`syncnet_python`](https://github.com/joonson/syncnet_python#) repos, and strictly follow the instructions in `Wav2Lip/evaluation/README.md` to prepare the files.

* Can use the float environment to run this.

* After cloning `syncnet_python`, if the issue of missing model happens, in `lse/syncnet_python/detectors/s3fd/__init__.py`,

    ```python
    # replace
    PATH_WEIGHT = './detectors/s3fd/weights/sfd_face.pth'

    # with below lines
    import os
    PATH_WEIGHT = os.path.join(os.path.dirname(__file__), 'weights', 'sfd_face.pth')
    ```

<u>For LSE-D, The lower, the better. (Best / Worst results in paper for HDTF: 7.290 / 8.903)</u>

<u>For LSE-C, The higher, the better. (Best / Worst results in paper for HDTF: 8.222 / 6.242)</u>

---


```shell
conda activate float

python lse-dc.py --vid /your/path/to/the/generated/vid
```

### **5. Expression / Pose FID (E-FID / P-FID)**

Due to lack of implementation details, these two metrics were not reproduced.

### **6. STREAM**

* STREAM-T quantifies temporal realism by correlating the power-law skewness of Fourier-amplitude spectra from generated videos with that of real videos.

```python
from stream.stream import STREAM

num_frame = 40 # evaluate using first 40 frames of each video
real_dir = '/path/to/GT_videos' # contains *.mp4 files
fake_dir = '/path/to/generated_videos' # contains *.mp4 files

stream = STREAM(num_frame=num_frame, model='dinov2')
real_skewness, real_mean_signal = stream.calculate_skewness(real_dir, 'cuda', batch_size=4)
fake_skewness, fake_mean_signal = stream.calculate_skewness(fake_dir, 'cuda', batch_size=4)

stream_T = stream.stream_T(real_skewness, fake_skewness)
print('STREAM-T:', stream_T)
```