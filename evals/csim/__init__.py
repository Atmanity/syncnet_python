import os
import sys

# Set up path for arcface_torch - it's in the same directory as this __init__.py
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Now we can safely import
from arcface_torch.backbones import get_model

# Import the main functions from csim_api for easy access
from .csim_api import evaluate_video_similarity, compare_videos, calculate_similarity_metrics

# Make the functions available at package level
__all__ = [
    'get_model',
    'evaluate_video_similarity', 
    'compare_videos', 
    'calculate_similarity_metrics'
]