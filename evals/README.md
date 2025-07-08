##### (All codes are tested on A1 server using corresponding environments.)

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
conda create -n fvd python=3.9

conda activate fvd

pip install -r requirements.txt

python fvd_run.py --gt_vid /your/path/to/the/real/vid --gen_vid /your/path/to/the/generated/vid
```

<u>For FVD, The lower, the better. (Best / Worst results in paper for HDTF: 162.052 / 339.058)</u>

---


### **3. CSIM (Cosine Similarity of Identity Embedding)**

* Make sure you have clone the `arcface_torch` PyTorch repo and download the ResNet-100-based backbone weight file `backbone.pth`.

* Can use the float environment to run this.

```shell
conda activate float

python csim.py --gt-vid /your/path/to/the/real/vid --gen-vid /your/path/to/the/generated/vid
```

<u>For CSIM, The higher, the better. (Best / Worst results in paper for HDTF: 0.869 / 0.626)</u>

---


### **4. LSE-C / LSE-D (Lip-Sync Error Confidence / Distance)**

* Make sure you have clone the `Wav2Lip` and `syncnet_python` repos, and strictly follow the instructions in `Wav2Lip/evaluation/README.md` to prepare the files.

* Can use the float environment to run this.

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