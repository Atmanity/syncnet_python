import h5py
import statistics
import argparse

def get_dataset_stats(h5_file, min_duration, fps=25):
    num_frame_list = []
    above_min_duration_list = []
    with h5py.File(h5_file, 'r') as f:
        for sample_id in f['r_s'].keys():
            chunks = f['r_s'][sample_id].keys()
            num_frame = 0
            for chunk in chunks:
                num_frame_of_this_chunk = f['r_s'][sample_id][chunk].shape[0]
                num_frame += num_frame_of_this_chunk
            num_frame_list.append(num_frame)
            if num_frame >= min_duration * fps:
                above_min_duration_list.append(num_frame)
    print(f"Number of clips: {len(num_frame_list)}")
    print(f"Min number of frames per clip: {min(num_frame_list)}")
    print(f"Max number of frames per clip: {max(num_frame_list)}")
    print(f"Average number of frames per clip: {sum(num_frame_list) / len(num_frame_list)}")
    print(f"Median number of frames per clip: {statistics.median(num_frame_list)}")
    print("--------------------------------------------------------")
    print(f"Ratio of #clips above {min_duration} seconds: {len(above_min_duration_list)} / {len(num_frame_list)} = {len(above_min_duration_list) / len(num_frame_list):.2f}")
    print(f"Ratio of duration above {min_duration} seconds: {sum(above_min_duration_list) / fps / 3600:.2f} hours / {sum(num_frame_list) / fps / 3600:.2f} hours = {sum(above_min_duration_list) / fps / 3600 / (sum(num_frame_list) / fps / 3600):.2f}")
    print(f"Number of clips above {min_duration} seconds: {len(above_min_duration_list)}")
    print(f"Total duration of clips above {min_duration} seconds: {sum(above_min_duration_list) / fps / 3600:.2f} hours")
    print(f"Min number of frames per clip above {min_duration} seconds: {min(above_min_duration_list)}")
    print(f"Max number of frames per clip above {min_duration} seconds: {max(above_min_duration_list)}")
    print(f"Average number of frames per clip above {min_duration} seconds: {sum(above_min_duration_list) / len(above_min_duration_list):.2f}")
    print(f"Median number of frames per clip above {min_duration} seconds: {statistics.median(above_min_duration_list)}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Get dataset stats")
    parser.add_argument("h5_file", type=str, default='./data/hdf5_highres/Hallo3_talking_preprocessed.h5',
                        help="Path to the h5 file")
    parser.add_argument("--min_duration", type=float, default=2.4,
                        help="Minimum duration of the video in seconds")
    parser.add_argument("--fps", type=int, default=25,
                        help="Frames per second of the video")
    args = parser.parse_args()

    get_dataset_stats(args.h5_file, args.min_duration, args.fps)

# python tools/dataset_stats.py data/hdf5_highres/HDTF_talking_preprocessed.h5 --min_duration 4
# python tools/dataset_stats.py data/hdf5_highres/RAVDESS_talking_preprocessed.h5 --min_duration 4
# python tools/dataset_stats.py data/hdf5_LIA_v4/Hallo3_talking_preprocessed.h5 --min_duration 4

### HDTF
# Ratio of #clips above 4.0 seconds: 423 / 423 = 1.00
# Ratio of duration above 4.0 seconds: 16.25 hours / 16.25 hours = 1.00
# Number of clips above 4.0 seconds: 423
# Total duration of clips above 4.0 seconds: 16.25 hours
# Min number of frames per clip above 4.0 seconds: 240
# Max number of frames per clip above 4.0 seconds: 12480
# Average number of frames per clip above 4.0 seconds: 3457.30
# Median number of frames per clip above 4.0 seconds: 2460
#
# Ratio of #clips above 10.0 seconds: 415 / 423 = 0.98
# Ratio of duration above 10.0 seconds: 16.23 hours / 16.25 hours = 1.00
# Number of clips above 10.0 seconds: 415
# Total duration of clips above 10.0 seconds: 16.23 hours
# Min number of frames per clip above 10.0 seconds: 300
# Max number of frames per clip above 10.0 seconds: 12480
# Average number of frames per clip above 10.0 seconds: 3519.33
# Median number of frames per clip above 10.0 seconds: 2460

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
# Ratio of #clips above 4.0 seconds: 25516 / 76800 = 0.33
# Ratio of duration above 4.0 seconds: 65.34 hours / 99.53 hours = 0.66
# Number of clips above 4.0 seconds: 25516
# Total duration of clips above 4.0 seconds: 65.34 hours
# Min number of frames per clip above 4.0 seconds: 120
# Max number of frames per clip above 4.0 seconds: 480
# Average number of frames per clip above 4.0 seconds: 230.45
# Median number of frames per clip above 4.0 seconds: 180.0
#
# Ratio of #clips above 5.0 seconds: 15842 / 76800 = 0.21
# Ratio of duration above 5.0 seconds: 52.44 hours / 99.53 hours = 0.53
# Number of clips above 5.0 seconds: 15842
# Total duration of clips above 5.0 seconds: 52.44 hours
# Min number of frames per clip above 5.0 seconds: 180
# Max number of frames per clip above 5.0 seconds: 480
# Average number of frames per clip above 5.0 seconds: 297.90
# Median number of frames per clip above 5.0 seconds: 300.0
#
# Ratio of #clips above 6.0 seconds: 15842 / 76800 = 0.21
# Ratio of duration above 6.0 seconds: 52.44 hours / 99.53 hours = 0.53
# Number of clips above 6.0 seconds: 15842
# Total duration of clips above 6.0 seconds: 52.44 hours
# Min number of frames per clip above 6.0 seconds: 180
# Max number of frames per clip above 6.0 seconds: 480
# Average number of frames per clip above 6.0 seconds: 297.90
# Median number of frames per clip above 6.0 seconds: 300.0

### Interview v3 talking
# Ratio of #clips above 5.0 seconds: 10429 / 18304 = 0.57
# Ratio of duration above 5.0 seconds: 25.96 hours / 33.74 hours = 0.77
# Number of clips above 5.0 seconds: 10429
# Total duration of clips above 5.0 seconds: 25.96 hours
# Min number of frames per clip above 5.0 seconds: 180
# Max number of frames per clip above 5.0 seconds: 240
# Average number of frames per clip above 5.0 seconds: 224.00
# Median number of frames per clip above 5.0 seconds: 240
