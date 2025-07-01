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
import fvd
import warnings
warnings.filterwarnings("ignore")

FLAGS = flags.FLAGS
flags.DEFINE_string('gt_vid', '../../g.mp4', 'Path to the ground truth video file.')
flags.DEFINE_string('gen_vid', '../../ng.mp4', 'Path to the generated video file.')
flags.DEFINE_integer('num_frames', -1, 'Number of frames to use per video. -1 means use all frames.')
flags.DEFINE_integer('resize_height', 224, 'Height to resize frames to.')
flags.DEFINE_integer('resize_width', 224, 'Width to resize frames to.')


def load_video(video_path, num_frames=None, resize_height=224, resize_width=224):
    cap = cv2.VideoCapture(video_path)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    # print(f"Video length: {total_frames}")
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
    # Pad with zeros if not enough frames
    
    remain_index = count % 16
    # while (num_frames != -1 and len(frames) < num_frames) or \
    #     (num_frames == -1 and len(frames) < total_frames):
    while remain_index != 0:
        # remain_frames = num_frames - len(frames) if num_frames != -1 else total_frames - len(frames)
        frames.append(np.zeros((resize_height, resize_width, 3), dtype=np.uint8))
        count += 1
        remain_index = count % 16
    
    out = np.stack(frames, axis=0)
    # print(f"out.shape: {out.shape}")
    return out

def main(argv):
    del argv
    gt_video = load_video(FLAGS.gt_vid, FLAGS.num_frames, FLAGS.resize_height, FLAGS.resize_width)
    gen_video = load_video(FLAGS.gen_vid, FLAGS.num_frames, FLAGS.resize_height, FLAGS.resize_width)
    # Set the first dimension to 16
    # gt_videos = np.expand_dims(gt_video, axis=0)
    # gen_videos = np.expand_dims(gen_video, axis=0)
    gt_videos = np.reshape(gt_video, (16, -1, FLAGS.resize_height, FLAGS.resize_width, 3))
    gen_videos = np.reshape(gen_video, (16, -1, FLAGS.resize_height, FLAGS.resize_width, 3))
    
    
    print("Videos loaded. Computing FVD...")
    with tf.Graph().as_default():
        gt_tensor = tf.convert_to_tensor(gt_videos, dtype=tf.float32)
        gen_tensor = tf.convert_to_tensor(gen_videos, dtype=tf.float32)
        result = fvd.calculate_fvd(
            fvd.create_id3_embedding(fvd.preprocess(gt_tensor, (FLAGS.resize_height, FLAGS.resize_width))),
            fvd.create_id3_embedding(fvd.preprocess(gen_tensor, (FLAGS.resize_height, FLAGS.resize_width))))
        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            sess.run(tf.tables_initializer())
            print("FVD is: %.2f." % sess.run(result))

if __name__ == "__main__":
    flags.mark_flag_as_required('gt_vid')
    flags.mark_flag_as_required('gen_vid')
    app.run(main) 