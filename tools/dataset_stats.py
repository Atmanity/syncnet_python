import h5py
import statistics
import argparse
import matplotlib.pyplot as plt
import os
from pathlib import Path
from loguru import logger

def get_dataset_stats(args):

    h5_file = args.h5_file
    min_duration_list = args.min_duration_list
    fps = args.fps
    output_dir = args.output_dir
    dataset_name = Path(h5_file).stem

    num_frame_list = []
    with h5py.File(h5_file, 'r') as f:
        for sample_id in f['r_s'].keys():
            chunks = f['r_s'][sample_id].keys()
            num_frame = 0
            for chunk in chunks:
                num_frame_of_this_chunk = f['r_s'][sample_id][chunk].shape[0]
                num_frame += num_frame_of_this_chunk
            num_frame_list.append(num_frame)
    
    # Save histogram of the number of frames per clip
    os.makedirs(output_dir, exist_ok=True)
    durations = [f / fps for f in num_frame_list]
    max_duration = max(durations)
    bins = range(0, int(max_duration) + 2, 1)  # 1 second bins
    plt.figure(figsize=(10, 6))
    plt.hist(durations, bins=bins, color='steelblue', edgecolor='black')
    plt.xlabel("Duration (seconds)", fontsize=11)
    plt.ylabel("Number of clips", fontsize=11)
    plt.title(f"Histogram of the duration of clips in {dataset_name}", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{dataset_name}_duration_per_clip.png", dpi=100)
    plt.close()
    logger.info(f"Saved histogram of the duration of clips to {output_dir}/{dataset_name}_duration_per_clip.png")
    
    print(f"Number of clips: {len(num_frame_list)}")
    print(f"Min number of frames per clip: {min(num_frame_list)}")
    print(f"Max number of frames per clip: {max(num_frame_list)}")
    print(f"Average number of frames per clip: {sum(num_frame_list) / len(num_frame_list)}")
    print(f"Median number of frames per clip: {statistics.median(num_frame_list)}")
    
    # Loop through each min_duration value
    for min_duration in min_duration_list:
        print("--------------------------------------------------------")
        above_min_duration_list = [nf for nf in num_frame_list if nf >= min_duration * fps]
        print(f"Number of clips above {min_duration} seconds: {len(above_min_duration_list)} / {len(num_frame_list)}")
        
        if len(above_min_duration_list) > 0:
            print(f"Ratio of #clips above {min_duration} seconds: {len(above_min_duration_list) / len(num_frame_list):.2f}")
            print(f"Ratio of duration above {min_duration} seconds: {sum(above_min_duration_list) / fps / 3600:.2f} hours / {sum(num_frame_list) / fps / 3600:.2f} hours = {sum(above_min_duration_list) / fps / 3600 / (sum(num_frame_list) / fps / 3600):.2f}")
            print(f"Total duration of clips above {min_duration} seconds: {sum(above_min_duration_list) / fps / 3600:.2f} hours")
            print(f"Min number of frames per clip above {min_duration} seconds: {min(above_min_duration_list)}")
            print(f"Max number of frames per clip above {min_duration} seconds: {max(above_min_duration_list)}")
            print(f"Average number of frames per clip above {min_duration} seconds: {sum(above_min_duration_list) / len(above_min_duration_list):.2f}")
            print(f"Median number of frames per clip above {min_duration} seconds: {statistics.median(above_min_duration_list)}")
        else:
            print(f"No clips found with duration above {min_duration} seconds")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Get dataset stats")
    parser.add_argument("h5_file", type=str, default='./data/hdf5_highres/Hallo3_talking_preprocessed.h5',
                        help="Path to the h5 file")
    parser.add_argument("--min_duration_list", type=float, nargs='+', default=[5, 10, 15, 20],
                        help="List of minimum durations to test (in seconds). Example: --min_duration_list 2.4 4.0 5.0")
    parser.add_argument("--fps", type=int, default=25,
                        help="Frames per second of the video")
    parser.add_argument("--output_dir", type=str, default="dataset_stats",
                        help="Directory to save the output")
    args = parser.parse_args()

    get_dataset_stats(args)

# python tools/dataset_stats.py data/hdf5_highres/HDTF_talking_preprocessed.h5 --min_duration_list 4.0 5.0 10.0
# python tools/dataset_stats.py data/hdf5_highres/RAVDESS_talking_preprocessed.h5 --min_duration_list 4.0 5.0
# python tools/dataset_stats.py data/hdf5_LIA_v4/Hallo3_talking_preprocessed.h5 --min_duration_list 4.0 5.0 6.0
# python tools/dataset_stats.py data/hdf5_highres/Interview_v3_talking_preprocessed.h5 --min_duration_list 5.0

### HDTF
# Number of clips: 423
# Min number of frames per clip: 240
# Max number of frames per clip: 12480
# Average number of frames per clip: 3457.304964539007
# Median number of frames per clip: 2460
# --------------------------------------------------------
# Number of clips above 20 seconds: 387 / 423
# Ratio of #clips above 20 seconds: 0.91
# Ratio of duration above 20 seconds: 16.10 hours / 16.25 hours = 0.99
# Total duration of clips above 20 seconds: 16.10 hours
# Min number of frames per clip above 20 seconds: 540
# Max number of frames per clip above 20 seconds: 12480
# Average number of frames per clip above 20 seconds: 3743.88
# Median number of frames per clip above 20 seconds: 2940

### RAVDESS
# Ratio of #clips above 4.0 seconds: 324 / 2452 = 0.13
# Ratio of duration above 4.0 seconds: 0.43 hours / 1.85 hours = 0.23
# Number of clips above 4.0 seconds: 324
# Total duration of clips above 4.0 seconds: 0.43 hours
# Min number of frames per clip above 4.0 seconds: 120
# Max number of frames per clip above 4.0 seconds: 120
# Average number of frames per clip above 4.0 seconds: 120.00
# Median number of frames per clip above 4.0 seconds: 120.0

### Hallo3
# Number of clips: 76800
# Min number of frames per clip: 60
# Max number of frames per clip: 480
# Average number of frames per clip: 116.63125
# Median number of frames per clip: 60.0
# --------------------------------------------------------
# Number of clips above 5 seconds: 15842 / 76800
# Ratio of #clips above 5 seconds: 0.21
# Ratio of duration above 5 seconds: 52.44 hours / 99.53 hours = 0.53
# Total duration of clips above 5 seconds: 52.44 hours
# Min number of frames per clip above 5 seconds: 180
# Max number of frames per clip above 5 seconds: 480
# Average number of frames per clip above 5 seconds: 297.90
# Median number of frames per clip above 5 seconds: 300.0
# --------------------------------------------------------
# Number of clips above 10 seconds: 8886 / 76800
# Ratio of #clips above 10 seconds: 0.12
# Ratio of duration above 10 seconds: 36.19 hours / 99.53 hours = 0.36
# Total duration of clips above 10 seconds: 36.19 hours
# Min number of frames per clip above 10 seconds: 300
# Max number of frames per clip above 10 seconds: 480
# Average number of frames per clip above 10 seconds: 366.52
# Median number of frames per clip above 10 seconds: 360.0
# --------------------------------------------------------
# Number of clips above 15 seconds: 3219 / 76800
# Ratio of #clips above 15 seconds: 0.04
# Ratio of duration above 15 seconds: 15.49 hours / 99.53 hours = 0.16
# Total duration of clips above 15 seconds: 15.49 hours
# Min number of frames per clip above 15 seconds: 420
# Max number of frames per clip above 15 seconds: 480
# Average number of frames per clip above 15 seconds: 433.10
# Median number of frames per clip above 15 seconds: 420
# --------------------------------------------------------
# Number of clips above 20 seconds: 0 / 76800
# No clips found with duration above 20 seconds

### Interview v3 talking
# Number of clips: 18304
# Min number of frames per clip: 60
# Max number of frames per clip: 240
# Average number of frames per clip: 165.92111013986013
# Median number of frames per clip: 180.0
# --------------------------------------------------------
# Number of clips above 5 seconds: 10429 / 18304
# Ratio of #clips above 5 seconds: 0.57
# Ratio of duration above 5 seconds: 25.96 hours / 33.74 hours = 0.77
# Total duration of clips above 5 seconds: 25.96 hours
# Min number of frames per clip above 5 seconds: 180
# Max number of frames per clip above 5 seconds: 240
# Average number of frames per clip above 5 seconds: 224.00
# Median number of frames per clip above 5 seconds: 240
# --------------------------------------------------------
# Number of clips above 10 seconds: 0 / 18304
# No clips found with duration above 10 seconds