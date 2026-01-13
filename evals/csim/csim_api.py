import os
import sys

# Set up path for arcface_torch
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from arcface_torch.backbones import get_model
import argparse
import torch
import numpy as np
from torchvision import transforms
import cv2
from typing import List, Union, Tuple, Optional

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    vec1 = vec1.flatten()
    vec2 = vec2.flatten()
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def extract_frame_features(frame, model, device):
    with torch.no_grad():
        # img = transform(frame).unsqueeze(0).float()
        img = torch.from_numpy(frame).unsqueeze(0).float().to(device)
        img.div_(255).sub_(0.5).div_(0.5)

        features = model(img)
        return features.squeeze().cpu().numpy()


def load_model(network: str, weight_path: str, device: str) -> torch.nn.Module:
    """Load and initialize the ArcFace model."""
    # Make weight path absolute if it's relative
    if not os.path.isabs(weight_path):
        weight_path = os.path.join(os.path.dirname(__file__), weight_path)

    net = get_model(network, fp16=False)
    net.load_state_dict(torch.load(weight_path))
    net.eval()
    net.to(device)
    return net


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Preprocess a single frame for feature extraction."""
    frame = cv2.resize(frame, (112, 112))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = np.transpose(frame, (2, 0, 1))
    return frame


def compare_videos(gen_video_path: str, gt_video_path: str, model: torch.nn.Module,
                  device: str, max_frames: Optional[int] = None) -> Tuple[List[float], int]:
    """
    Compare two videos frame by frame using cosine similarity.

    Args:
        gen_video_path: Path to generated video
        gt_video_path: Path to ground truth video
        model: Pre-loaded ArcFace model
        device: Device to run inference on
        max_frames: Maximum number of frames to process (None for all frames)

    Returns:
        Tuple of (similarities list, number of frames compared)
    """
    gen_video = cv2.VideoCapture(gen_video_path)
    gt_video = cv2.VideoCapture(gt_video_path)

    total_frames = int(min(gen_video.get(cv2.CAP_PROP_FRAME_COUNT),
                          gt_video.get(cv2.CAP_PROP_FRAME_COUNT)))

    similarities: List[float] = []
    frame_count = 0

    while (max_frames and frame_count < max_frames) or (frame_count < total_frames):
        ret1, frame1 = gen_video.read()
        ret2, frame2 = gt_video.read()
        if not ret1 or not ret2:
            break

        # Preprocess frames
        frame1 = preprocess_frame(frame1)
        frame2 = preprocess_frame(frame2)

        # Extract features
        feat1 = extract_frame_features(frame1, model, device)
        feat2 = extract_frame_features(frame2, model, device)

        # Calculate similarity
        sim = cosine_similarity(feat1, feat2)
        similarities.append(sim)
        frame_count += 1

    gen_video.release()
    gt_video.release()

    return similarities, frame_count


def calculate_similarity_metrics(similarities: List[float]) -> dict:
    """
    Calculate similarity metrics from a list of cosine similarities.

    Args:
        similarities: List of cosine similarity values

    Returns:
        Dictionary containing mean, std, and count
    """
    if not similarities:
        return {"mean": 0.0, "std": 0.0, "count": 0}

    similarities_array = np.array(similarities)
    return {
        "mean": float(similarities_array.mean()),
        "std": float(similarities_array.std()),
        "count": len(similarities)
    }


def evaluate_video_similarity(gen_video_path: str, gt_video_path: str,
                            network: str = 'r100', weight_path: str = './arcface_torch/backbone.pth',
                            device: str = 'cuda', max_frames: Optional[int] = None) -> dict:
    """
    Complete evaluation pipeline for video similarity comparison.

    Args:
        gen_video_path: Path to generated video
        gt_video_path: Path to ground truth video
        network: ArcFace network architecture
        weight_path: Path to model weights
        device: Device to run inference on
        max_frames: Maximum number of frames to process

    Returns:
        Dictionary containing similarity metrics
    """
    # Load model
    model = load_model(network, weight_path, device)

    # Compare videos
    similarities, frame_count = compare_videos(gen_video_path, gt_video_path, model, device, max_frames)

    # Calculate metrics
    metrics = calculate_similarity_metrics(similarities)

    return metrics


def get_args():
    parser = argparse.ArgumentParser(description='PyTorch ArcFace Training')
    parser.add_argument('--network',
                        type=str,
                        default='r100',
                        help='backbone network')
    parser.add_argument('--weight',
                        type=str,
                        default='./arcface_torch/backbone.pth')
    parser.add_argument('--gen_vid',
                        type=str,
                        default='../../ng.mp4')
    parser.add_argument('--gt_vid',
                        type=str,
                        default='../../g.mp4')
    parser.add_argument('--max_frames',
                        default=None)
    parser.add_argument('--device',
                        type=str,
                        default='cuda')
    return parser.parse_args()


def main():
    """Main function for command-line usage."""
    args = get_args()

    # Run evaluation
    metrics = evaluate_video_similarity(
        gen_video_path=args.gen_vid,
        gt_video_path=args.gt_vid,
        network=args.network,
        weight_path=args.weight,
        device=args.device,
        max_frames=args.max_frames
    )

    if metrics["count"] == 0:
        print("No frames to compare.")
    else:
        print(f"Compared {metrics['count']} frames.")
        print(f"Mean cosine similarity: {metrics['mean']:.4f}")
        print(f"Standard deviation: {metrics['std']:.4f}")


if __name__ == "__main__":
    main()