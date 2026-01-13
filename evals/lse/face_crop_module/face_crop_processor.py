#!/usr/bin/env python3
"""
Face Detection and Cropping Processor for LSE Evaluation

This module preprocesses videos for LSE evaluation by:
1. Detecting faces using S3FD
2. Tracking faces across frames
3. Cropping face-centered videos
4. Outputting in the format expected by SyncNet evaluation
"""

import sys
import os
import time
import glob
import cv2
import numpy as np
import subprocess
import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add syncnet_python to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'syncnet_python'))

from detectors import S3FD
from scipy.interpolate import interp1d
from scipy.io import wavfile
from scipy import signal

try:
    import scenedetect
    from scenedetect.video_manager import VideoManager
    from scenedetect.scene_manager import SceneManager
    from scenedetect.stats_manager import StatsManager
    from scenedetect.detectors import ContentDetector
    SCENEDETECT_AVAILABLE = True
except ImportError:
    SCENEDETECT_AVAILABLE = False
    print("Warning: scenedetect not available. Scene detection will be skipped.")


class FaceCropProcessor:
    """
    Face detection and cropping processor for LSE evaluation.

    This class preprocesses videos by detecting faces, tracking them,
    and creating face-centered cropped videos in the format expected
    by the SyncNet LSE evaluation pipeline.
    """

    def __init__(
        self,
        device: str = 'cuda',
        facedet_scale: float = 0.25,
        crop_scale: float = 0.40,
        min_track: int = 100,
        frame_rate: int = 25,
        num_failed_det: int = 25,
        min_face_size: int = 100,
        output_size: Tuple[int, int] = (224, 224),
        verbose: bool = True
    ):
        """
        Initialize the face crop processor.

        Args:
            device: Device for face detection ('cuda' or 'cpu')
            facedet_scale: Scale factor for face detection (default: 0.25)
            crop_scale: Scale factor for bounding box expansion (default: 0.40)
            min_track: Minimum face track duration in frames (default: 100)
            frame_rate: Video frame rate (default: 25)
            num_failed_det: Max number of missed detections before stopping track (default: 25)
            min_face_size: Minimum face size in pixels (default: 100)
            output_size: Output video dimensions (width, height) (default: (224, 224))
            verbose: Print progress messages (default: True)
        """
        self.device = device
        self.facedet_scale = facedet_scale
        self.crop_scale = crop_scale
        self.min_track = min_track
        self.frame_rate = frame_rate
        self.num_failed_det = num_failed_det
        self.min_face_size = min_face_size
        self.output_size = output_size
        self.verbose = verbose

        # Initialize detector
        if self.verbose:
            print(f"Initializing S3FD face detector on {device}...")
        self.detector = S3FD(device=device)

    def preprocess_for_lse(
        self,
        input_video: str,
        data_dir: str,
        reference: str,
        cleanup_temp: bool = True
    ) -> str:
        """
        Preprocess video for LSE evaluation.

        This method creates the directory structure and files expected by
        the SyncNet LSE evaluation pipeline.

        Args:
            input_video: Path to input video file
            data_dir: Base data directory (same as LSE data_dir)
            reference: Reference name for the video
            cleanup_temp: Whether to cleanup temporary files (default: True)

        Returns:
            Path to the crop directory containing preprocessed videos
        """
        # Validate input
        if not os.path.exists(input_video):
            raise FileNotFoundError(f"Input video not found: {input_video}")

        # Setup directory structure (matching SyncNet expectations)
        self.avi_dir = os.path.join(data_dir, 'pyavi', reference)
        self.frames_dir = os.path.join(data_dir, 'pyframes', reference)
        self.work_dir = os.path.join(data_dir, 'pywork', reference)
        self.crop_dir = os.path.join(data_dir, 'pycrop', reference)
        self.tmp_dir = os.path.join(data_dir, 'pytmp', reference)

        # Clean existing directories
        for dir_path in [self.work_dir, self.crop_dir, self.avi_dir,
                         self.frames_dir, self.tmp_dir]:
            if os.path.exists(dir_path):
                shutil.rmtree(dir_path)

        # Create directories
        for dir_path in [self.work_dir, self.crop_dir, self.avi_dir,
                         self.frames_dir, self.tmp_dir]:
            os.makedirs(dir_path, exist_ok=True)

        try:
            if self.verbose:
                print(f"\n{'='*60}")
                print(f"Preprocessing video for LSE evaluation")
                print(f"Input: {input_video}")
                print(f"Reference: {reference}")
                print(f"Data dir: {data_dir}")
                print(f"{'='*60}\n")

            # Step 1: Convert and extract frames
            self._extract_frames(input_video)

            # Step 2: Detect faces
            faces = self._detect_faces()

            # Step 3: Detect scenes
            scenes = self._detect_scenes()

            # Step 4: Track faces
            all_tracks = self._track_faces(faces, scenes)

            if self.verbose:
                print(f"\nFound {len(all_tracks)} valid face tracks")

            # Step 5: Crop videos for each track
            for idx, track in enumerate(all_tracks):
                crop_file = os.path.join(self.crop_dir, f'{idx:05d}')
                self._crop_video(track, crop_file)

            if self.verbose:
                print(f"\n{'='*60}")
                print(f"Preprocessing complete!")
                print(f"Output directory: {self.crop_dir}")
                print(f"Generated {len(all_tracks)} face tracks")
                print(f"{'='*60}\n")

            return self.crop_dir

        finally:
            # Cleanup temporary files
            if cleanup_temp:
                if self.verbose:
                    print("Cleaning up temporary files...")
                # Keep crop_dir and work_dir, clean others
                for dir_path in [self.avi_dir, self.frames_dir, self.tmp_dir]:
                    if os.path.exists(dir_path):
                        shutil.rmtree(dir_path, ignore_errors=True)

    def _extract_frames(self, input_video: str):
        """Extract frames and audio from input video."""
        if self.verbose:
            print("Extracting frames and audio...")

        # Convert video
        video_path = os.path.join(self.avi_dir, 'video.avi')
        cmd = f"ffmpeg -y -i {input_video} -qscale:v 2 -async 1 -r {self.frame_rate} {video_path}"
        subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        # Extract frames
        frames_pattern = os.path.join(self.frames_dir, '%06d.jpg')
        cmd = f"ffmpeg -y -i {video_path} -qscale:v 2 -threads 1 -f image2 {frames_pattern}"
        subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        # Extract audio
        audio_path = os.path.join(self.avi_dir, 'audio.wav')
        cmd = f"ffmpeg -y -i {video_path} -ac 1 -vn -acodec pcm_s16le -ar 16000 {audio_path}"
        subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        frame_count = len(glob.glob(os.path.join(self.frames_dir, '*.jpg')))
        if self.verbose:
            print(f"Extracted {frame_count} frames")

    def _detect_faces(self) -> List[List[Dict]]:
        """Detect faces in all frames."""
        if self.verbose:
            print("Detecting faces...")

        flist = sorted(glob.glob(os.path.join(self.frames_dir, '*.jpg')))
        dets = []

        for fidx, fname in enumerate(flist):
            start_time = time.time()

            image = cv2.imread(fname)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            bboxes = self.detector.detect_faces(image_rgb, conf_th=0.9, scales=[self.facedet_scale])

            dets.append([])
            for bbox in bboxes:
                dets[-1].append({
                    'frame': fidx,
                    'bbox': (bbox[:-1]).tolist(),
                    'conf': bbox[-1]
                })

            if self.verbose and (fidx % 100 == 0 or fidx == len(flist) - 1):
                elapsed = time.time() - start_time
                print(f"  Frame {fidx:05d}/{len(flist):05d}: {len(dets[-1])} faces detected "
                      f"({1/elapsed:.2f} Hz)")

        # Save detections
        save_path = os.path.join(self.work_dir, 'faces.pckl')
        with open(save_path, 'wb') as f:
            pickle.dump(dets, f)

        return dets

    def _detect_scenes(self) -> List[Tuple]:
        """Detect scene changes in video."""
        if not SCENEDETECT_AVAILABLE:
            if self.verbose:
                print("Scene detection skipped (scenedetect not available)")
            # Return single scene spanning entire video
            frame_count = len(glob.glob(os.path.join(self.frames_dir, '*.jpg')))

            class FakeTimecode:
                def __init__(self, frame_num):
                    self.frame_num = frame_num

            return [(FakeTimecode(0), FakeTimecode(frame_count))]

        if self.verbose:
            print("Detecting scenes...")

        video_path = os.path.join(self.avi_dir, 'video.avi')
        video_manager = VideoManager([video_path])
        stats_manager = StatsManager()
        scene_manager = SceneManager(stats_manager)
        scene_manager.add_detector(ContentDetector())
        base_timecode = video_manager.get_base_timecode()

        video_manager.set_downscale_factor()
        video_manager.start()
        scene_manager.detect_scenes(frame_source=video_manager)
        scene_list = scene_manager.get_scene_list(base_timecode)

        if scene_list == []:
            scene_list = [(video_manager.get_base_timecode(),
                          video_manager.get_current_timecode())]

        # Save scenes
        save_path = os.path.join(self.work_dir, 'scene.pckl')
        with open(save_path, 'wb') as f:
            pickle.dump(scene_list, f)

        if self.verbose:
            print(f"Detected {len(scene_list)} scenes")

        return scene_list

    def _track_faces(self, faces: List[List[Dict]], scenes: List[Tuple]) -> List[Dict]:
        """Track faces across frames within scenes."""
        if self.verbose:
            print("Tracking faces across frames...")

        all_tracks = []

        for shot_idx, shot in enumerate(scenes):
            if shot[1].frame_num - shot[0].frame_num >= self.min_track:
                scene_faces = faces[shot[0].frame_num:shot[1].frame_num]
                tracks = self._track_shot(scene_faces)
                all_tracks.extend(tracks)

                if self.verbose:
                    print(f"  Scene {shot_idx}: {len(tracks)} tracks found")

        return all_tracks

    def _track_shot(self, scenefaces: List[List[Dict]]) -> List[Dict]:
        """Track faces within a single scene/shot."""
        iou_thresh = 0.5
        tracks = []

        while True:
            track = []
            for framefaces in scenefaces:
                for face in framefaces:
                    if track == []:
                        track.append(face)
                        framefaces.remove(face)
                    elif face['frame'] - track[-1]['frame'] <= self.num_failed_det:
                        iou = self._bb_intersection_over_union(face['bbox'], track[-1]['bbox'])
                        if iou > iou_thresh:
                            track.append(face)
                            framefaces.remove(face)
                            continue
                    else:
                        break

            if track == []:
                break
            elif len(track) > self.min_track:
                framenum = np.array([f['frame'] for f in track])
                bboxes = np.array([np.array(f['bbox']) for f in track])

                frame_i = np.arange(framenum[0], framenum[-1] + 1)

                bboxes_i = []
                for ij in range(0, 4):
                    interpfn = interp1d(framenum, bboxes[:, ij])
                    bboxes_i.append(interpfn(frame_i))
                bboxes_i = np.stack(bboxes_i, axis=1)

                if max(np.mean(bboxes_i[:, 2] - bboxes_i[:, 0]),
                       np.mean(bboxes_i[:, 3] - bboxes_i[:, 1])) > self.min_face_size:
                    tracks.append({'frame': frame_i, 'bbox': bboxes_i})

        return tracks

    def _bb_intersection_over_union(self, boxA, boxB):
        """Calculate intersection over union of two bounding boxes."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        iou = interArea / float(boxAArea + boxBArea - interArea)

        return iou

    def _crop_video(self, track: Dict, cropfile: str):
        """Crop video based on face track."""
        flist = sorted(glob.glob(os.path.join(self.frames_dir, '*.jpg')))

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        temp_video = cropfile + 't.avi'
        vOut = cv2.VideoWriter(temp_video, fourcc, self.frame_rate, self.output_size)

        dets = {'x': [], 'y': [], 's': []}

        for det in track['bbox']:
            dets['s'].append(max((det[3] - det[1]), (det[2] - det[0])) / 2)
            dets['y'].append((det[1] + det[3]) / 2)  # crop center y
            dets['x'].append((det[0] + det[2]) / 2)  # crop center x

        # Smooth detections
        dets['s'] = signal.medfilt(dets['s'], kernel_size=13)
        dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
        dets['y'] = signal.medfilt(dets['y'], kernel_size=13)

        for fidx, frame in enumerate(track['frame']):
            cs = self.crop_scale
            bs = dets['s'][fidx]  # Detection box size
            bsi = int(bs * (1 + 2 * cs))  # Pad videos by this amount

            image = cv2.imread(flist[frame])

            frame_padded = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)),
                                 'constant', constant_values=(110, 110))
            my = dets['y'][fidx] + bsi  # BBox center Y
            mx = dets['x'][fidx] + bsi  # BBox center X

            face = frame_padded[int(my - bs):int(my + bs * (1 + 2 * cs)),
                               int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]

            vOut.write(cv2.resize(face, self.output_size))

        vOut.release()

        # Crop audio
        audiotmp = os.path.join(self.tmp_dir, 'audio.wav')
        audiostart = track['frame'][0] / self.frame_rate
        audioend = (track['frame'][-1] + 1) / self.frame_rate

        cmd = (f"ffmpeg -y -i {os.path.join(self.avi_dir, 'audio.wav')} "
               f"-ss {audiostart:.3f} -to {audioend:.3f} {audiotmp}")
        subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL, check=True)

        # Combine audio and video
        cmd = f"ffmpeg -y -i {temp_video} -i {audiotmp} -c:v copy -c:a copy {cropfile}.avi"
        subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL, check=True)

        os.remove(temp_video)

        if self.verbose:
            print(f"  Wrote: {cropfile}.avi "
                  f"(pos: x={np.mean(dets['x']):.2f} y={np.mean(dets['y']):.2f} "
                  f"s={np.mean(dets['s']):.2f})")