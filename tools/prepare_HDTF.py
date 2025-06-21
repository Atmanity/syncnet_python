"""
This script processes and crops video clips from the HDTF dataset. It takes pre-downloaded & clippedvideo clips
and applies the appropriate cropping based on metadata files to extract around face regions.

The script processes clips from three subsets: RD (Read), WDA (Weak Head Pose), and WRA (Wide Range of Head Pose).
Some clips may be discarded for the following reasons:
- they do not contain valid cropping information in the metadata
- the video resolution doesn't match the expected format
- cropping operations fail due to file corruption or format issues

Usage:
```
$ python prepare_HDTF.py --metadata_dir HDTF_dataset --clip_dir HDTF_dataset/clips --output_dir /tmp/data/hdtf_processed --num_workers 8
```

Requirements:
- ffmpeg and ffprobe must be installed and available in PATH
- tqdm library for progress tracking
- Input video clips should already be downloaded and organized in the clip_dir
"""


import os
import argparse
from typing import List, Dict
from multiprocessing import Pool
import subprocess
from subprocess import Popen, PIPE
from urllib import parse

from tqdm import tqdm


subsets = ["RD", "WDA", "WRA"]


def process_hdtf(
    metadata_dir: os.PathLike,
    clip_dir: os.PathLike,
    output_dir: os.PathLike,
    num_workers: int,
    **process_video_kwargs
):
    os.makedirs(output_dir, exist_ok=True)
    for subset in subsets:
        os.makedirs(os.path.join(output_dir, subset), exist_ok=True)

    process_queue = construct_process_queue(metadata_dir)
    task_kwargs = [dict(
        video_data=vd,
        clip_dir=clip_dir,
        output_dir=output_dir,
        **process_video_kwargs,
     ) for vd in process_queue]
    pool = Pool(processes=num_workers)
    tqdm_kwargs = dict(total=len(task_kwargs), desc=f'Downloading videos into {output_dir} (note: without sound)')

    for _ in tqdm(pool.imap_unordered(task_proxy, task_kwargs), **tqdm_kwargs):
        pass

    print('Download is finished, you can now (optionally) delete the following directories, since they are not needed anymore and occupy a lot of space:')
    print(' -', os.path.join(output_dir, '_videos_raw'))


def construct_process_queue(metadata_dir: os.PathLike) -> List[Dict]:
    process_queue = []

    for subset in subsets:
        video_urls = read_file_as_space_separated_data(os.path.join(metadata_dir, f'{subset}_video_url.txt'))
        crops = read_file_as_space_separated_data(os.path.join(metadata_dir, f'{subset}_crop_wh.txt'))
        intervals = read_file_as_space_separated_data(os.path.join(metadata_dir, f'{subset}_annotion_time.txt'))
        resolutions = read_file_as_space_separated_data(os.path.join(metadata_dir, f'{subset}_resolution.txt'))

        for video_name, (video_url,) in video_urls.items():
            if not f'{video_name}.mp4' in intervals:
                print(f'Entire {subset}/{video_name} does not contain any clip intervals, hence is broken. Discarding it.')
                continue

            if not f'{video_name}.mp4' in resolutions or len(resolutions[f'{video_name}.mp4']) > 1:
                print(f'Entire {subset}/{video_name} does not contain the resolution (or it is in a bad format), hence is broken. Discarding it.')
                continue

            all_clips_intervals = [x.split('-') for x in intervals[f'{video_name}.mp4']]
            clips_crops = []
            clips_intervals = []

            for clip_idx, clip_interval in enumerate(all_clips_intervals):
                clip_name = f'{video_name}_{clip_idx}.mp4'
                if not clip_name in crops:
                    print(f'Clip {subset}/{clip_name} is not present in crops, hence is broken. Discarding it.')
                    continue
                clips_crops.append(crops[clip_name])
                clips_intervals.append(clip_interval)

            clips_crops = [list(map(int, cs)) for cs in clips_crops]

            if len(clips_crops) == 0:
                print(f'Entire {subset}/{video_name} does not contain any crops, hence is broken. Discarding it.')
                continue

            assert len(clips_intervals) == len(clips_crops)
            assert set([len(vi) for vi in clips_intervals]) == {2}, f"Broken time interval, {clips_intervals}"
            assert set([len(vc) for vc in clips_crops]) == {4}, f"Broken crops, {clips_crops}"
            assert all([vc[1] == vc[3] for vc in clips_crops]), f'Some crops are not square, {clips_crops}'

            process_queue.append({
                'name': f'{subset}_{video_name}',
                'id': parse.parse_qs(parse.urlparse(video_url).query)['v'][0],
                'intervals': clips_intervals,
                'crops': clips_crops,
                'resolution': int(resolutions[f'{video_name}.mp4'][0])
            })

    return process_queue


def task_proxy(kwargs):
    return process_video(**kwargs)


def process_video(video_data: Dict, clip_dir: str, output_dir: str):
    """
    Downloads the video and cuts/crops it into several ones according to the provided time intervals
    """
    for clip_idx in range(len(video_data['intervals'])):
        group = video_data['name'].split('_')[0]
        clip_name = f'{video_data["name"]}_{clip_idx:03d}'
        clip_path = os.path.join(clip_dir, group, clip_name + '.mp4')
        output_path = os.path.join(output_dir, group, clip_name + '.mp4')

        video_resolution = get_video_resolution(clip_path)
        if video_resolution != video_data['resolution']:
            # print(f"Downloaded resolution is not correct for {video_data['name']}: {video_resolution} vs {video_data['resolution']}. Discarding this video.")
            print(f"crop: {video_data['crops'][clip_idx]}")
            assert video_data["resolution"] % video_resolution == 0, f"Resolution is not divisible by {video_resolution}"
            x_new = int(video_data['crops'][clip_idx][0] * video_resolution / video_data['resolution'])
            w_new = int(video_data['crops'][clip_idx][1] * video_resolution / video_data['resolution'])
            y_new = int(video_data['crops'][clip_idx][2] * video_resolution / video_data['resolution'])
            h_new = int(video_data['crops'][clip_idx][3] * video_resolution / video_data['resolution'])
            video_data['crops'][clip_idx] = [x_new, w_new, y_new, h_new]
            print(f"crop updated: {video_data['crops'][clip_idx]}")
        else:
            print(f"Downloaded resolution is correct for {video_data['name']}: {video_resolution} vs {video_data['resolution']}.")

        crop_success = crop_video(clip_path, output_path, video_data['crops'][clip_idx])

        if not crop_success:
            print(f'Failed to crop clip #{clip_idx}', video_data)
            continue


def read_file_as_space_separated_data(filepath: os.PathLike) -> Dict:
    """
    Reads a file as a space-separated dataframe, where the first column is the index
    """
    with open(filepath, 'r') as f:
        lines = f.read().splitlines()
        lines = [[v.strip() for v in l.strip().split(' ')] for l in lines]
        data = {l[0]: l[1:] for l in lines}

    return data


def get_video_resolution(video_path: os.PathLike) -> int:
    command = ' '.join([
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0", "-show_entries", "stream=height", "-of", "csv=p=0",
        video_path
    ])

    process = Popen(command, stdout=PIPE, shell=True)
    (output, err) = process.communicate()
    return_code = process.wait()
    success = return_code == 0

    if not success:
        print('Command failed:', command)
        return -1

    return int(output)

def crop_video(clipped_video_path, output_path, crop: List[int]):
    # if os.path.isfile(output_path): return True # File already exists

    x, out_w, y, out_h = crop

    command = ' '.join([
        "ffmpeg", "-i", clipped_video_path,
        "-strict", "-2", # Some legacy arguments
        "-loglevel", "quiet", # Verbosity arguments
        "-qscale", "0", # Preserve the quality
        "-y", # Overwrite if the file exists
        "-filter:v", f'"crop={out_w}:{out_h}:{x}:{y}"', # Crop arguments
        output_path
    ])

    return_code = subprocess.call(command, shell=True)
    success = return_code == 0

    if not success:
        print('Command failed:', command)

    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download HDTF dataset")
    parser.add_argument('-m', '--metadata_dir', type=str, default='HDTF_dataset', help='Path to the directory with the dataset')
    parser.add_argument('-c', '--clip_dir', type=str, default='HDTF_dataset/clips', help='Path to the directory to save the clips')
    parser.add_argument('-o', '--output_dir', type=str, help='Where to save the videos?')
    parser.add_argument('-w', '--num_workers', type=int, default=8, help='Number of workers for downloading')
    args = parser.parse_args()

    process_hdtf(
        args.metadata_dir,
        args.clip_dir,
        args.output_dir,
        args.num_workers,
    )