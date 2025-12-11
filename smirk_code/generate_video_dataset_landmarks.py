import os
import cv2
import time
import argparse
import warnings
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from skimage.transform import estimate_transform, warp

from src.smirk_encoder import SmirkEncoder
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def get_videoid(video_path: Path, root_dir: Path, video_dataset_name: str) -> str:
    if video_dataset_name == "RAVDESS":
        video_id = video_path.parent.name + "_" + video_path.parts[-1].split(".")[0]
    else:
        video_id = video_path.stem
    return video_id

class VideoDatasetPreprocess(Dataset):
    def __init__(
        self,
        root_dir: str,
        video_dataset_name: str,
        video_list_file: str,
        resize_height: int,
        resize_width: int,
        rank: int = 0,
        world_size: int = 1
    ):
        """
        Args:
            root_dir (str): Root directory of the dataset
            video_dataset_name (str): Name of the video dataset
            video_list_file (str): Path to text file containing video file paths relative to root_dir (one per line)
            resize_height (int): Resize height of the video frames
            resize_width (int): Resize width of the video frames
            rank (int): Current GPU rank (0-indexed)
            world_size (int): Total number of GPUs
        """
        self.root_dir = Path(root_dir)
        self.video_dataset_name = video_dataset_name
        self.video_list_file = Path(video_list_file)
        self.resize_height = resize_height
        self.resize_width = resize_width
        self.rank = rank
        self.world_size = world_size

        self.transform = transforms.Compose([
            transforms.ToTensor()
        ])
        
        # Video cache for sequential access
        self.current_video_path = None
        self.current_video_cap = None
        self.current_video_frame_idx = -1
        
        # Build index
        self.video_chunks = []
        self.index_dataset()

    def index_dataset(self):
        # Read video paths from text file
        video_paths = []
        with open(self.video_list_file, 'r') as f:
            for line in f:
                relative_path = line.strip()
                if relative_path:  # Skip empty lines
                    video_path = self.root_dir / relative_path
                    if video_path.exists() and video_path.is_file():
                        video_paths.append(video_path)
                    else:
                        print(f"Warning: Video file not found: {video_path}")
        
        valid_video_count = 0
        invalid_dict = {
            'cannot_open': 0,
            'zero_frame': 0,
            'fps_not_25': 0
        }
        all_frame_items = []  # Each item will be (video_path, video_id, frame_idx)
        for video_path in video_paths:
            video_id = get_videoid(video_path, self.root_dir, self.video_dataset_name)

            # Get video frame count
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                warnings.warn(f"Could not open video: {video_path}.", RuntimeWarning)
                invalid_dict['cannot_open'] += 1
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            cap.release()

            if frame_count <= 0:
                warnings.warn(f"Zero/unknown frame count for: {video_path}.", RuntimeWarning)
                invalid_dict['zero_frame'] += 1
                continue
            if fps != 25:
                warnings.warn(f"FPS not 25 for: {video_path}.", RuntimeWarning)
                invalid_dict['fps_not_25'] += 1
                continue

            # Add all frames from this video
            for frame_idx in range(frame_count):
                all_frame_items.append((video_path, video_id, frame_idx))

            valid_video_count += 1

        # Partition the dataset based on rank and world_size
        total_frames = len(all_frame_items)
        frames_per_rank = total_frames // self.world_size
        start_idx = self.rank * frames_per_rank

        if self.rank == self.world_size - 1:  # Last rank gets any remaining samples
            end_idx = total_frames
        else:
            end_idx = start_idx + frames_per_rank

        self.frame_items = all_frame_items[start_idx:end_idx]

        print(f"\nTotal video count: {len(video_paths)} videos")
        print(f"Valid video count: {valid_video_count} videos")
        print(f"Invalid video count:")
        print(f"  Cannot be opened: {invalid_dict['cannot_open']} videos")
        print(f"  Zero/unknown frame count: {invalid_dict['zero_frame']} videos")
        print(f"  FPS not 25: {invalid_dict['fps_not_25']} videos")

        print(f"Rank {self.rank}/{self.world_size}: Processing {len(self.frame_items)} samples from {len(video_paths)} videos (indices {start_idx}:{end_idx})")

    def _get_frame_from_video(self, video_path, frame_idx):
        """Get a specific frame from video with caching for sequential access."""
        
        # Check if we need to open a new video or seek to a different position
        if (self.current_video_path != video_path or 
            self.current_video_cap is None or 
            not self.current_video_cap.isOpened()):
            
            # Close previous video if open
            if self.current_video_cap is not None:
                self.current_video_cap.release()
            
            # Open new video
            self.current_video_cap = cv2.VideoCapture(str(video_path))
            self.current_video_path = video_path
            self.current_video_frame_idx = -1
            
            if not self.current_video_cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_path}.")
        
        # If we need a frame that's not the next sequential frame, seek to it
        if frame_idx != self.current_video_frame_idx + 1:
            self.current_video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.current_video_frame_idx = frame_idx - 1
        
        # Read the frame
        ret, frame = self.current_video_cap.read()  # np.array, shape=(H, W, C)
        if not ret:
            raise RuntimeError(f"Failed to read frame {frame_idx} from video: {video_path}.")
        
        self.current_video_frame_idx = frame_idx
        
        # Convert BGR to RGB (OpenCV uses BGR by default)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        return frame

    def __getitem__(self, idx):
        video_path, video_id, frame_idx = self.frame_items[idx]
        
        frame_array = self._get_frame_from_video(video_path, frame_idx)
        
        frame = Image.fromarray(frame_array)
        
        if self.transform:
            frame = self.transform(frame)
        return video_id, frame, frame_idx

    def __len__(self):
        return len(self.frame_items)
    
    def __del__(self):
        """Clean up video capture when dataset is destroyed."""
        if self.current_video_cap is not None:
            self.current_video_cap.release()



base_options = python.BaseOptions(model_asset_path='assets/face_landmarker.task')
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

@torch.inference_mode()
def extract_3d_features(model, dataloader, device, crop, output_path, rank):
    r"""
    Extract 3D features.

    Features are saved in the following format:
    {
        video_id (str): {
            frame_idx (int): {
                'pose_params': tensor
                'cam': tensor
                'shape_params': tensor
                'expression_params': tensor
                'eyelid_params': tensor
                'jaw_params': tensor
            },
            ...
        },
    }
    
    Args:
        model: A pre-trained 3DMM model
        dataloader: A dataloader that yields video_ids, cropped_images, and frame_indices
        device: Device to run the model on
        crop: Whether to crop the face using mediapipe
        output_path: Path to save the extracted 3D features
        rank: Current GPU rank (0-indexed)
    """
    # Modify output path to include rank
    output_base, output_ext = os.path.splitext(output_path)
    rank_output_path = f"{output_base}_rank{rank}{output_ext}"

    # Output dictionary
    output_dict = {}

    processed_frame_count = 0

    # Timing variables
    total_cropping_time = 0
    total_processing_time = 0
    total_saving_time = 0
    total_start_time = time.perf_counter()

    for idx, (video_ids, frames, frame_indices) in enumerate(dataloader):
        """
        video_ids (list of str): (B,)
        frames (float32): tensor, (B, C, H, W), values in [0, 1], RGB format
        frame_indices (list of int): (B,)
        """
        B, C, H, W = frames.shape

        cropping_start_time = time.perf_counter()
        if crop:
            # NOTE: batch size must be 1 so we just squeeze the batch dimension
            #        and process the only frame in the batch
            frame = frames.permute(0, 2, 3, 1).contiguous().squeeze(0) * 255
            frame = frame.numpy().astype(np.uint8)

            kpt_mediapipe = run_mediapipe(frame)  # facial landmarks, shape=(478, 3)

            if (kpt_mediapipe is None):
                print('Could not find landmarks for the image using mediapipe and cannot crop the face. Exiting...')
                continue
            
            kpt_mediapipe = kpt_mediapipe[..., :2]  # shape=(478, 2)

            tform = crop_face(frame, kpt_mediapipe, scale=1.4, image_size=224)
            
            # cropped_image (uint8): ndarray, shape=(224, 224, 3), values in [0, 255]
            cropped_images = warp(frame, tform.inverse, output_shape=(224, 224), preserve_range=True).astype(np.uint8)

            cropped_images = torch.tensor(cropped_images).permute(2,0,1).unsqueeze(0).float()/255.0
        else:
            cropped_images = F.interpolate(frames, size=(224, 224), mode='bilinear', align_corners=False)

        # cropped_images (float32): tensor, shape=(1, 3, 224, 224), values in [0, 1]
        cropped_images = cropped_images.to(device)
        cropping_time = time.perf_counter() - cropping_start_time
        total_cropping_time += cropping_time


        processing_start_time = time.perf_counter()
        model_outputs = model(cropped_images)  # dict, keys: 'pose_params', 'cam', 'shape_params', 'expression_params', 'eyelid_params', 'jaw_params'
        # Transform camera parameters to original resolution since they are based on the 224x224 cropped image size
        if crop:
            model_outputs['cam'] = transform_camera_params_to_original_resolution(
                model_outputs['cam'], tform, 224, crop=True)
        else:
            model_outputs['cam'] = transform_camera_params_to_original_resolution(
                model_outputs['cam'], None, H, crop=False)

        processing_time = time.perf_counter() - processing_start_time
        total_processing_time += processing_time
        
        saving_start_time = time.perf_counter()
        for i in range(len(video_ids)):
            video_id = video_ids[i]
            frame_idx = frame_indices[i].item()
            if video_id not in output_dict:
                output_dict[video_id] = {}
            output_dict[video_id][frame_idx] = {
                'pose_params': model_outputs['pose_params'][i].cpu(),
                'cam': model_outputs['cam'][i].cpu(),
                'shape_params': model_outputs['shape_params'][i].cpu(),
                'expression_params': model_outputs['expression_params'][i].cpu(),
                'eyelid_params': model_outputs['eyelid_params'][i].cpu(),
                'jaw_params': model_outputs['jaw_params'][i].cpu()
            }
        saving_time = time.perf_counter() - saving_start_time
        total_saving_time += saving_time

        processed_frame_count += B

        total_time = time.perf_counter() - total_start_time
        if (idx+1) % 1000 == 0:
            print(f"\nRank {rank} Progress: {idx+1}/{len(dataloader)}...")
            print(f"Total cropping time: {total_cropping_time:.2f} seconds ({total_cropping_time/total_time*100:.2f}%)")
            print(f"Total processing time: {total_processing_time:.2f} seconds ({total_processing_time/total_time*100:.2f}%)")
            print(f"Total saving time: {total_saving_time:.2f} seconds ({total_saving_time/total_time*100:.2f}%)")
            print(f"Total time: {total_time:.2f} seconds")

    total_time = time.perf_counter() - total_start_time
    print(f"\nRank {rank} - FINAL TIMING REPORT:")
    print(f"Total processing time: {total_processing_time:.2f} seconds ({total_processing_time/total_time*100:.2f}%)")
    print(f"Total saving time: {total_saving_time:.2f} seconds ({total_saving_time/total_time*100:.2f}%)")
    print(f"Total cropping time: {total_cropping_time:.2f} seconds ({total_cropping_time/total_time*100:.2f}%)")
    print(f"Total time: {total_time:.2f} seconds")

    print(f"\nRank {rank} - FINAL PROCESSING REPORT:")
    print(f"Total video processed: {len(output_dict)}")
    print(f"Total frames processed: {processed_frame_count}")

    torch.save(output_dict, rank_output_path)
    print(f"Rank {rank}: Saved 3D features to {rank_output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--root_dir', type=str, required=True, help='Root directory of the dataset')
    parser.add_argument('--video_dataset_name', type=str, required=True,
                        help='Name of the video dataset')
    parser.add_argument('--video_list_file', type=str, required=True,
                        help='Path to text file containing video file paths relative to root_dir (one per line)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run the model on')
    parser.add_argument('--checkpoint', type=str, default='pretrained_models/SMIRK_em1.pt', help='Path to the checkpoint')
    parser.add_argument('--crop', action='store_true', help='Crop the face using mediapipe')

    parser.add_argument('--batch_size', type=int, default=100, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of workers')
    parser.add_argument('--resize_height', type=int, default=512, help='Resize height')
    parser.add_argument('--resize_width', type=int, default=512, help='Resize width')
    parser.add_argument('--rank', type=int, default=0, help='Rank')
    parser.add_argument('--world_size', type=int, default=1, help='World size')

    parser.add_argument('--output_path', type=str, default="smirk_3d_features.pth", help='Output path for 3D features')

    args = parser.parse_args()

    # NOTE: Smirk encoder only supports image resolution of 224x224
    # Therefore, we need to crop the face using mediapipe and resize the image to 224x224
    #  or directly resize the image to 224x224
    if args.crop and args.batch_size > 1:
        raise ValueError('Batch size must be 1 when crop is True')
    if not args.crop and (args.resize_height != args.resize_width):
        raise ValueError('Resize height and width must be the same when crop is False')

    args.device = torch.device(args.device) if torch.cuda.is_available() else torch.device('cpu')

    # Setup model & load pre-trained weights
    smirk_encoder = SmirkEncoder().to(args.device)
    checkpoint = torch.load(args.checkpoint)
    checkpoint_encoder = {k.replace('smirk_encoder.', ''): v for k, v in checkpoint.items() if 'smirk_encoder' in k} # checkpoint includes both smirk_encoder and smirk_generator

    smirk_encoder.load_state_dict(checkpoint_encoder)
    smirk_encoder.eval()

    # Setup dataset & dataloader
    dataset = VideoDatasetPreprocess(
        root_dir=args.root_dir,
        video_dataset_name=args.video_dataset_name,
        video_list_file=args.video_list_file,
        resize_height=args.resize_height,
        resize_width=args.resize_width,
        rank=args.rank,
        world_size=args.world_size
    )
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch_size,
        shuffle=False, 
        num_workers=args.num_workers, 
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        drop_last=False
    )

    # Extract & save 3D features
    extract_3d_features(smirk_encoder, dataloader, args.device, args.crop, args.output_path, args.rank)