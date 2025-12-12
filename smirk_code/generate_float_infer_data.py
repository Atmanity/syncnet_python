"""
This file is used to generate the SMIRK features for a reference video for FLOAT inference.

Usage:
python generate_float_infer_data.py --input_path /home/yhlai/audio-to-avatar-v2/data/in-context/test_assets/PhilHellmuth/phil_happy.mp4
"""

import os
import cv2
import torch
import argparse
import warnings
import numpy as np
from pathlib import Path
from skimage.transform import estimate_transform, warp
from src.smirk_encoder import SmirkEncoder
# from src.FLAME.FLAME import FLAME
# from src.renderer.renderer import Renderer
# import src.utils.masking as masking_utils
# # from utils.mediapipe_utils import run_mediapipe
# from datasets.base_dataset import create_mask
import torch.nn.functional as F


import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='smirk_code/assets/face_landmarker.task')
options = vision.FaceLandmarkerOptions(base_options=base_options,
                                    output_face_blendshapes=True,
                                    output_facial_transformation_matrixes=True,
                                    num_faces=1,
                                    min_face_detection_confidence=0.1,
                                    min_face_presence_confidence=0.1
                                    )
detector = vision.FaceLandmarker.create_from_options(options)

def run_mediapipe(image_numpy):
    """
    Run Mediapipe to detect face landmarks.
    (copied from utils/mediapipe_utils.py)
    Since image is already in RGB format, we don't need to convert it to RGB.
    """
    # image_numpy (uint8): ndarray, shape=(H, W, 3), values in [0, 255], RGB format
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_numpy)

    detection_result = detector.detect(image)

    if len (detection_result.face_landmarks) == 0:
        print('No face detected')
        return None
    
    # face_landmarks (list of landmarks): len=478, each landmark has (x, y, z, visibility, presence)
    face_landmarks = detection_result.face_landmarks[0]

    face_landmarks_numpy = np.zeros((478, 3))

    for i, landmark in enumerate(face_landmarks):
        face_landmarks_numpy[i] = [landmark.x*image.width, landmark.y*image.height, landmark.z]

    return face_landmarks_numpy

def crop_face(frame, landmarks, scale=1.0, image_size=224):
    left = np.min(landmarks[:, 0])
    right = np.max(landmarks[:, 0])
    top = np.min(landmarks[:, 1])
    bottom = np.max(landmarks[:, 1])

    h, w, _ = frame.shape
    old_size = (right - left + bottom - top) / 2
    center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])

    size = int(old_size * scale)

    # crop image
    src_pts = np.array([[center[0] - size / 2, center[1] - size / 2], [center[0] - size / 2, center[1] + size / 2],
                        [center[0] + size / 2, center[1] - size / 2]])
    DST_PTS = np.array([[0, 0], [0, image_size - 1], [image_size - 1, 0]])
    tform = estimate_transform('similarity', src_pts, DST_PTS)

    """
    tform: the 3x3 transformation matrix that maps from the original image to the cropped 224x224 image
    [ [scale*cos(theta), -scale*sin(theta), tx],
      [scale*sin(theta), scale*cos(theta), ty],
      [0, 0, 1] ]
    """

    return tform

def transform_camera_params_to_original_resolution(cam_params, tform, target_size, crop):
    """
    Transform camera parameters from 224x224 pixel space to original image resolution.
    
    Args:
        cam_params (torch.Tensor): Camera parameters [batch_size, 3] with format [scale, tx, ty]
        tform: skimage AffineTransform object that maps from original image to cropped 224x224
        target_size (int): Size of the original/target image (assume width and height are the same)
                             (not used when crop is True)
        crop (bool): Whether the frame is cropped
    
    Returns:
        torch.Tensor: Transformed camera parameters [batch_size, 3] in original resolution space
    """
    if crop and (tform is None):
        raise ValueError('tform is required when crop is True')

    cam_scale = cam_params[:, 0]
    cam_tx = cam_params[:, 1]
    cam_ty = cam_params[:, 2]
    
    if crop:
        # Get transformation parameters
        tform_scale = tform.params[0, 0]  # scale factor from original to 224x224
        tform_tx = tform.params[0, 2]     # x translation in 224x224 pixel space
        tform_ty = tform.params[1, 2]     # y translation in 224x224 pixel space
        
        # Transform scale: inverse of the crop scale
        new_cam_scale = cam_scale / tform_scale
        
        # Transform translation: account for the crop offset in 3D space
        new_cam_tx = (cam_tx + tform_tx) / tform_scale
        new_cam_ty = (cam_ty + tform_ty) / tform_scale
    else:
        # Only scale needs adjustment - multiply by resolution ratio
        scale_factor = target_size / 224
        new_cam_scale = cam_scale * scale_factor
        new_cam_tx = cam_tx * scale_factor
        new_cam_ty = cam_ty * scale_factor
    
    transformed_cam = torch.stack([new_cam_scale, new_cam_tx, new_cam_ty], dim=1)
    
    return transformed_cam


def index_dataset(root_dir, video_list_file):
    if isinstance(root_dir, str):
        root_dir = Path(root_dir)
    if isinstance(video_list_file, str):
        video_list_file = Path(video_list_file)

    # Read video paths from text file
    video_paths = []
    with open(video_list_file, 'r') as f:
        for line in f:
            relative_path = line.strip()
            if relative_path:  # Skip empty lines
                video_path = root_dir / relative_path
                if video_path.exists() and video_path.is_file():
                    video_paths.append(video_path)
                else:
                    print(f"Warning: Video file not found: {video_path}")
    
    return video_paths


@torch.inference_mode()
def generate_smirk_feats_for_one_video(args, video_path, device, model, output_path):
    # Read the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('Error opening video file')
        exit()

    video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\nVideo info: Frame count: {video_frame_count}, FPS: {video_fps}, Width: {video_width}, Height: {video_height}")

    # Check if the video is valid
    if video_frame_count <= 0:
        warnings.warn(f"Zero/unknown frame count for: {video_path}.", RuntimeWarning)
        exit()
    if video_fps != 25:
        warnings.warn(f"FPS not 25 for: {video_path}.", RuntimeWarning)
        exit()

    output_dict = {
        'pose_params': [],
        'cam': [],
        'shape_params': [],
        'expression_params': [],
        'eyelid_params': [],
        'jaw_params': []
    }
    # Generate the SMIRK features for the reference video
    with torch.inference_mode():
        for frame_idx in range(video_frame_count):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                warnings.warn(f"Failed to read frame {frame_idx} from video: {video_path}.", RuntimeWarning)
                continue
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (args.resize_width, args.resize_height), interpolation=cv2.INTER_AREA)
            frame = torch.tensor(frame).permute(2,0,1).unsqueeze(0).float()/255.0

            # crop face if needed
            if args.crop:
                frame = frame.permute(0, 2, 3, 1).contiguous().squeeze(0) * 255
                frame = frame.numpy().astype(np.uint8)

                kpt_mediapipe = run_mediapipe(frame)  # facial landmarks, shape=(478, 3)

                if (kpt_mediapipe is None):
                    print('Could not find landmarks for the image using mediapipe and cannot crop the face. Exiting...')
                    continue
                
                kpt_mediapipe = kpt_mediapipe[..., :2]  # shape=(478, 2)

                tform = crop_face(frame, kpt_mediapipe, scale=1.4, image_size=224)
                
                # cropped_image (uint8): ndarray, shape=(224, 224, 3), values in [0, 255]
                cropped_image = warp(frame, tform.inverse, output_shape=(224, 224), preserve_range=True).astype(np.uint8)

                cropped_image = torch.tensor(cropped_image).permute(2,0,1).unsqueeze(0).float()/255.0
            else:
                cropped_image = F.interpolate(frame, size=(224, 224), mode='bilinear', align_corners=False)

            # cropped_image (float32): tensor, shape=(1, 3, 224, 224), values in [0, 1]
            cropped_image = cropped_image.to(device)

            outputs = model(cropped_image)  # dict, keys: 'pose_params', 'cam', 'shape_params', 'expression_params', 'eyelid_params', 'jaw_params'

            # flame_output = flame.forward(outputs)  # dict, keys: 'vertices', 'landmarks_fan', 'landmarks_fan_3d', 'landmarks_mp'

            if args.crop:
                outputs['cam'] = transform_camera_params_to_original_resolution(
                    outputs['cam'], tform, 224, crop=True)
            else:
                outputs['cam'] = transform_camera_params_to_original_resolution(
                    outputs['cam'], None, args.resize_height, crop=False)

            output_dict['pose_params'].append(outputs['pose_params'])
            output_dict['cam'].append(outputs['cam'])
            output_dict['shape_params'].append(outputs['shape_params'])
            output_dict['expression_params'].append(outputs['expression_params'])
            output_dict['eyelid_params'].append(outputs['eyelid_params'])
            output_dict['jaw_params'].append(outputs['jaw_params'])

        cap.release()

    for key, value in output_dict.items():
        output_dict[key] = torch.cat(value, dim=0).cpu()

    return output_dict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--root_dir', type=str, help='Root directory of the dataset')
    parser.add_argument('--video_list_file', type=str, help='Path to text file containing video file paths relative to root_dir (one per line)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run the model on')
    parser.add_argument('--checkpoint', type=str, default='smirk_code/pretrained_models/SMIRK_em1.pt', help='Path to the checkpoint')
    parser.add_argument('--crop', action='store_true', help='Crop the face using mediapipe')
    parser.add_argument('--resize_height', type=int, default=512, help='Resize height')
    parser.add_argument('--resize_width', type=int, default=512, help='Resize width')
    parser.add_argument('--output_dir', type=str, default='float_ref_data/', help='Path to save the output (will be created if not exists)')

    args = parser.parse_args()

    device = torch.device(args.device) if torch.cuda.is_available() else torch.device('cpu')

    # Set up models
    smirk_encoder = SmirkEncoder().to(device)
    checkpoint = torch.load(args.checkpoint)
    checkpoint_encoder = {k.replace('smirk_encoder.', ''): v for k, v in checkpoint.items() if 'smirk_encoder' in k} # checkpoint includes both smirk_encoder and smirk_generator

    smirk_encoder.load_state_dict(checkpoint_encoder)
    smirk_encoder.eval()

    # flame = FLAME().to(device)
    # renderer = Renderer().to(args.device)

    video_paths = index_dataset(args.root_dir, args.video_list_file)

    for video_path in video_paths:
        output_path = Path(args.output_dir) / (Path(video_path).stem + '_smirk_feats.pth')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_dict = generate_smirk_feats_for_one_video(args, video_path, device, smirk_encoder, output_path)

        torch.save(output_dict, output_path)
        print(f"\nSaved the SMIRK features to {output_path}")