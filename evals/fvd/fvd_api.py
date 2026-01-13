# coding=utf-8
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from absl import app, flags, logging
logging.set_verbosity(logging.ERROR)
import logging
logging.getLogger('tensorflow').setLevel(logging.FATAL)
import tensorflow.compat.v1 as tf
import numpy as np
import cv2
import warnings
from typing import Optional, Tuple
warnings.filterwarnings("ignore")

# Import the local fvd module explicitly using importlib
import sys
import importlib.util
current_dir = os.path.dirname(os.path.abspath(__file__))
fvd_path = os.path.join(current_dir, 'fvd.py')

# Load the fvd module from the specific file
spec = importlib.util.spec_from_file_location("fvd_module", fvd_path)
fvd_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fvd_module)


def load_video(video_path: str, num_frames: Optional[int] = None,
               resize_height: int = 224, resize_width: int = 224) -> np.ndarray:
    """
    Load and preprocess a video file for FVD calculation.

    Args:
        video_path: Path to the video file
        num_frames: Number of frames to load (-1 for all frames)
        resize_height: Height to resize frames to
        resize_width: Width to resize frames to

    Returns:
        Numpy array of shape (num_frames, height, width, 3)
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    frames = []
    count = 0

    while (num_frames != -1 and count < num_frames) or \
        (num_frames == -1 and count < total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (resize_width, resize_height))
        frames.append(frame)
        count += 1
    cap.release()

    # Pad with zeros to make frame count divisible by 16
    remain_index = count % 16
    while remain_index != 0:
        frames.append(np.zeros((resize_height, resize_width, 3), dtype=np.uint8))
        count += 1
        remain_index = count % 16

    out = np.stack(frames, axis=0)
    return out


def prepare_videos_for_fvd(gt_video: np.ndarray, gen_video: np.ndarray,
                          resize_height: int = 224, resize_width: int = 224) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare video arrays for FVD calculation by reshaping to 16-frame chunks.

    Args:
        gt_video: Ground truth video array
        gen_video: Generated video array
        resize_height: Height of frames
        resize_width: Width of frames

    Returns:
        Tuple of (gt_videos, gen_videos) reshaped for FVD
    """
    gt_videos = np.reshape(gt_video, (16, -1, resize_height, resize_width, 3))
    gen_videos = np.reshape(gen_video, (16, -1, resize_height, resize_width, 3))
    return gt_videos, gen_videos


def calculate_fvd_tensors(gt_videos: np.ndarray, gen_videos: np.ndarray,
                         resize_height: int = 224, resize_width: int = 224) -> tf.Tensor:
    """
    Calculate FVD using TensorFlow tensors.

    Args:
        gt_videos: Ground truth video array
        gen_videos: Generated video array
        resize_height: Height of frames
        resize_width: Width of frames

    Returns:
        TensorFlow tensor containing FVD result
    """
    gt_tensor = tf.convert_to_tensor(gt_videos, dtype=tf.float32)
    gen_tensor = tf.convert_to_tensor(gen_videos, dtype=tf.float32)

    # Use the same approach as the original code, but with explicit module reference
    result = fvd_module.calculate_fvd(
        fvd_module.create_id3_embedding(fvd_module.preprocess(gt_tensor, (resize_height, resize_width))),
        fvd_module.create_id3_embedding(fvd_module.preprocess(gen_tensor, (resize_height, resize_width)))
    )
    return result


def compute_fvd(gt_video_path: str, gen_video_path: str,
                num_frames: Optional[int] = None, resize_height: int = 224,
                resize_width: int = 224) -> float:
    """
    Complete FVD calculation pipeline.

    Args:
        gt_video_path: Path to ground truth video
        gen_video_path: Path to generated video
        num_frames: Number of frames to use (-1 for all frames)
        resize_height: Height to resize frames to
        resize_width: Width to resize frames to

    Returns:
        FVD score as float
    """
    # Load videos
    gt_video = load_video(gt_video_path, num_frames, resize_height, resize_width)
    gen_video = load_video(gen_video_path, num_frames, resize_height, resize_width)

    # Prepare videos for FVD
    gt_videos, gen_videos = prepare_videos_for_fvd(gt_video, gen_video, resize_height, resize_width)

    # Calculate FVD
    with tf.Graph().as_default():
        result = calculate_fvd_tensors(gt_videos, gen_videos, resize_height, resize_width)
        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            sess.run(tf.tables_initializer())
            fvd_score = sess.run(result)

    return float(fvd_score)


def get_args():
    """Get command line arguments for FVD evaluation."""
    flags.DEFINE_string('gt_vid', '../../g.mp4', 'Path to the ground truth video file.')
    flags.DEFINE_string('gen_vid', '../../ng.mp4', 'Path to the generated video file.')
    flags.DEFINE_integer('num_frames', -1, 'Number of frames to use per video. -1 means use all frames.')
    flags.DEFINE_integer('resize_height', 224, 'Height to resize frames to.')
    flags.DEFINE_integer('resize_width', 224, 'Width to resize frames to.')
    return flags.FLAGS


def main():
    """Main function for command-line usage."""
    args = get_args()

    print("Videos loaded. Computing FVD...")
    fvd_score = compute_fvd(
        gt_video_path=args.gt_vid,
        gen_video_path=args.gen_vid,
        num_frames=args.num_frames,
        resize_height=args.resize_height,
        resize_width=args.resize_width
    )

    print(f"FVD is: {fvd_score:.2f}")


if __name__ == "__main__":
    flags.mark_flag_as_required('gt_vid')
    flags.mark_flag_as_required('gen_vid')
    app.run(main)