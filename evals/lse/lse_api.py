import argparse
import os
import pickle
import sys
from typing import Dict, Tuple, Optional

# Add syncnet_python to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'syncnet_python'))

from lse.syncnet_python.SyncNetInstance_calc_scores import SyncNetInstance


def load_syncnet_model(model_path: str, device: str = 'cuda') -> SyncNetInstance:
    """
    Load and initialize the SyncNet model.

    Args:
        model_path: Path to the SyncNet model file
        device: Device to run the model on

    Returns:
        Initialized SyncNet model
    """
    model = SyncNetInstance()
    model.to(device)
    model.loadParameters(model_path)
    return model


def evaluate_video_sync(model: SyncNetInstance, video_path: str,
                        batch_size: int = 20, vshift: int = 15,
                        data_dir: str = './syncnet_python/data/work',
                        tmp_dir: str = './tmp', reference: str = '') -> Tuple[float, float, float]:
    """
    Evaluate a video for lip-sync quality using SyncNet.

    Args:
        model: Pre-loaded SyncNet model
        video_path: Path to the video file
        batch_size: Batch size for processing
        vshift: Vertical shift parameter
        data_dir: Data directory for processing
        tmp_dir: Temporary directory for processing
        reference: Reference name for the evaluation

    Returns:
        Tuple of (offset, confidence, distance)
    """
    # Create args object for the model evaluation
    class Args:
        def __init__(self, batch_size, vshift, data_dir, tmp_dir, reference):
            self.batch_size = batch_size
            self.vshift = vshift
            self.data_dir = data_dir
            self.tmp_dir = tmp_dir
            self.reference = reference
            self.work_dir = os.path.join(data_dir, 'pywork')

    args = Args(batch_size, vshift, data_dir, tmp_dir, reference)

    # Evaluate the video
    offset, conf, dist = model.evaluate(args, videofile=video_path)

    return float(offset), float(conf), float(dist)


def calculate_lse_metrics(video_path: str, model_path: str = './lse/syncnet_python/data/syncnet_v2.model',
                         device: str = 'cuda', batch_size: int = 20, vshift: int = 15,
                         data_dir: str = './lse/syncnet_python/data/work',
                         tmp_dir: str = './tmp', reference: str = '') -> Dict[str, float]:
    """
    Complete LSE (Lip-Sync Error) calculation pipeline.

    Args:
        video_path: Path to the video file
        model_path: Path to the SyncNet model
        device: Device to run the model on
        batch_size: Batch size for processing
        vshift: Vertical shift parameter
        data_dir: Data directory for processing
        tmp_dir: Temporary directory for processing
        reference: Reference name for the evaluation

    Returns:
        Dictionary containing LSE metrics (offset, confidence, distance)
    """
    # Load model
    model = load_syncnet_model(model_path, device)

    # Evaluate video
    offset, conf, dist = evaluate_video_sync(
        model, video_path, batch_size, vshift, data_dir, tmp_dir, reference
    )

    return {
        'offset': offset,
        'confidence': conf,
        'distance': dist
    }


def save_lse_results(results: Dict[str, float], output_path: str) -> None:
    """
    Save LSE results to a pickle file.

    Args:
        results: Dictionary containing LSE metrics
        output_path: Path to save the results
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'wb') as f:
        pickle.dump(results, f)


def get_args():
    """Get command line arguments for LSE evaluation."""
    parser = argparse.ArgumentParser(description="SyncNet")
    parser.add_argument('--initial_model', type=str,
                       default="./syncnet_python/data/syncnet_v2.model",
                       help='Path to SyncNet model')
    parser.add_argument('--batch_size', type=int, default=20, help='Batch size')
    parser.add_argument('--vshift', type=int, default=15, help='Vertical shift')
    parser.add_argument('--data_dir', type=str,
                       default='./syncnet_python/data/work',
                       help='Data directory')
    parser.add_argument('--vid', type=str, required=True, help='Video path')
    parser.add_argument('--reference', type=str, default='', help='Reference name')
    parser.add_argument('--tmp_dir', type=str, default='./tmp', help='Temporary directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    return parser.parse_args()


def main():
    """Main function for command-line usage."""
    args = get_args()

    # Calculate LSE metrics
    results = calculate_lse_metrics(
        video_path=args.vid,
        model_path=args.initial_model,
        device=args.device,
        batch_size=args.batch_size,
        vshift=args.vshift,
        data_dir=args.data_dir,
        tmp_dir=args.tmp_dir,
        reference=args.reference
    )

    # Print results
    print(f"LSE-O: {results['offset']}")
    print(f"LSE-C: {results['confidence']}")
    print(f"LSE-D: {results['distance']}")

    # Save results if reference is provided
    if args.reference:
        output_path = os.path.join(args.data_dir, 'pywork', args.reference, 'activesd.pckl')
        save_lse_results(results, output_path)
        print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()