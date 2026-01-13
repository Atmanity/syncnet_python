import argparse
import os
import datetime
import shutil
import json
from typing import Dict, Any, Optional

from config_manager import ConfigManager

from fid import compute_video_fid_stream
from fvd.fvd_api import compute_fvd
from csim.csim_api import evaluate_video_similarity
from lse.lse_api import calculate_lse_metrics
from lse.face_crop_module import FaceCropProcessor

from pixel_quality.pixel_quality import compute_pixel_quality, annotate_video_with_scores
from head_motion import compute_optical_flow_motion

class VideoEvaluator:
    """A modular video evaluation class for computing various metrics."""

    def __init__(self, config_path: str = 'config.yaml', output_dir: Optional[str] = None, device: Optional[str] = None):
        """Initialize the evaluator with configuration.

        Args:
            config_path: Path to configuration file
            output_dir: Override output directory from config
            device: Override device from config
        """
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.get_config()

        # Override config with provided arguments
        if output_dir:
            self.config.update_config('general', 'output_dir', output_dir)
        if device:
            self.config.update_config('general', 'device', device)

        # Create output directory if it doesn't exist
        if not os.path.exists(self.config.general.output_dir):
            os.makedirs(self.config.general.output_dir)

    def create_results_directory(self) -> str:
        """Create a timestamped results directory.

        Returns:
            Path to the created results directory
        """
        call_time = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        res_dir = os.path.join(self.config.general.output_dir, f"quant_eval_{call_time}")
        os.makedirs(res_dir, exist_ok=True)
        return res_dir

    def compute_fid_metric(self, gt_vid: str, gen_vid: str) -> float:
        """Compute FID metric if enabled.

        Args:
            gt_vid: Ground truth video path
            gen_vid: Generated video path

        Returns:
            FID score
        """
        if not self.config.fid.enabled:
            return None

        return compute_video_fid_stream(gt_vid, gen_vid)

    def compute_fvd_metric(self, gt_vid: str, gen_vid: str) -> float:
        """Compute FVD metric if enabled.

        Args:
            gt_vid: Ground truth video path
            gen_vid: Generated video path

        Returns:
            FVD score
        """
        if not self.config.fvd.enabled:
            return None

        return compute_fvd(
            gt_vid, gen_vid,
            num_frames=self.config.fvd.num_frames,
            resize_height=self.config.fvd.resize_height,
            resize_width=self.config.fvd.resize_width
        )

    def compute_csim_metric(self, gt_vid: str, gen_vid: str) -> Dict[str, Any]:
        """Compute CSIM metric if enabled.

        Args:
            gt_vid: Ground truth video path
            gen_vid: Generated video path

        Returns:
            CSIM metrics dictionary
        """
        if not self.config.csim.enabled:
            return None

        return evaluate_video_similarity(
            gt_vid, gen_vid,
            network=self.config.csim.network,
            weight_path=self.config.csim.weight_path,
            device=self.config.csim.device,
            max_frames=self.config.csim.max_frames
        )

    def compute_lse_metric(self, gt_vid: str, gen_vid: str, res_dir: str) -> Dict[str, Any]:
        """Compute LSE metric if enabled.

        Args:
            gt_vid: Ground truth video path
            gen_vid: Generated video path
            res_dir: Results directory path

        Returns:
            LSE metrics dictionary
        """
        if not self.config.lse.enabled:
            return None

        # Initialize face crop processor
        face_processor = FaceCropProcessor(
            device=self.config.lse.device,
            facedet_scale=getattr(self.config.lse, 'facedet_scale', 0.25),
            crop_scale=getattr(self.config.lse, 'crop_scale', 0.40),
            min_track=getattr(self.config.lse, 'min_track', 100),
            frame_rate=getattr(self.config.lse, 'frame_rate', 25),
            num_failed_det=getattr(self.config.lse, 'num_failed_det', 25),
            min_face_size=getattr(self.config.lse, 'min_face_size', 100),
            verbose=False
        )

        preprocess_dir = os.path.join(res_dir, self.config.lse.preprocess_dir)
        tmp_dir = os.path.join(res_dir, self.config.lse.tmp_dir)

        # Preprocess the generated video for LSE evaluation
        print(f"Preprocessing video: {gen_vid}")
        crop_dir = face_processor.preprocess_for_lse(
            input_video=gen_vid,
            data_dir=preprocess_dir,
            reference=self.config.lse.reference,
            cleanup_temp=True
        )
        cropped_vid = os.path.join(crop_dir, '00000.avi')
        print(f"Cropped video: {cropped_vid}")

        # Run SyncNet
        lse_metrics = calculate_lse_metrics(
            cropped_vid,
            model_path=self.config.lse.model_path,
            device=self.config.lse.device,
            batch_size=self.config.lse.batch_size,
            vshift=self.config.lse.vshift,
            data_dir=preprocess_dir,
            tmp_dir=tmp_dir,
            reference=self.config.lse.reference
        )

        # Clean crop directory
        if self.config.lse.clean_tmp:
            shutil.rmtree(preprocess_dir)
            shutil.rmtree(tmp_dir)

        return lse_metrics

    def evaluate_videos(self, gt_vid: str, gt_img: str, gen_vid: str, config_path: str = None) -> Dict[str, Any]:
        """Evaluate two videos and compute all enabled metrics.

        Args:
            gt_vid: Ground truth video path
            gt_img: Ground truth image path
            gen_vid: Generated video path
            config_path: Optional config path override

        Returns:
            Dictionary containing all computed metrics
        """
        # Initialize results dictionary
        metric_dict = {
            'gt_vid': gt_vid,
            'gt_img': gt_img,
            'gen_vid': gen_vid,
            'config': config_path or 'config.yaml'
        }

        print(f"Ground Truth Video: {gt_vid}")
        print(f"Ground Truth Image: {gt_img}")
        print(f"Generated Video:    {gen_vid}")

        # Create results directory
        res_dir = self.create_results_directory()

        # Compute FID
        fid_score = self.compute_fid_metric(gt_vid, gen_vid)
        if fid_score is not None:
            metric_dict['fid'] = fid_score

        # Compute FVD
        fvd_score = self.compute_fvd_metric(gt_vid, gen_vid)
        if fvd_score is not None:
            metric_dict['fvd'] = fvd_score

        # Compute CSIM
        csim_metrics = self.compute_csim_metric(gt_vid, gen_vid)
        if csim_metrics is not None:
            metric_dict['csim'] = csim_metrics

        # Compute LSE
        lse_metrics = self.compute_lse_metric(gt_vid, gen_vid, res_dir)
        if lse_metrics is not None:
            metric_dict['lse'] = lse_metrics

        # Compute pixel quality
        pixel_quality_metrics, per_frame_scores = compute_pixel_quality(gt_vid, gt_img, gen_vid)
        print(pixel_quality_metrics)
        if pixel_quality_metrics is not None:
            metric_dict['pixel_quality'] = pixel_quality_metrics
        output_path = gen_vid.replace(".mp4", "_annotated.mp4")
        annotate_video_with_scores(gen_vid, per_frame_scores, output_path)

        # Compute head motion
        motion_score = compute_optical_flow_motion(gen_vid)
        print(f"Head motion magnitude: {motion_score:.3f} degrees/frame")
        if motion_score is not None:
            metric_dict['head_motion'] = motion_score
        # import pdb; pdb.set_trace()

        # Save results to JSON file
        output_path = os.path.join(res_dir, "metrics.json")
        with open(output_path, "w") as f:
            json.dump(metric_dict, f, indent=4)

        print(f"Quantitative evaluation results saved to {output_path}")
        return metric_dict

    def evaluate_single_metric(self, metric_name: str, gt_vid: str, gen_vid: str, res_dir: str = None) -> Any:
        """Evaluate a single metric.

        Args:
            metric_name: Name of the metric ('fid', 'fvd', 'csim', 'lse')
            gt_vid: Ground truth video path
            gen_vid: Generated video path
            res_dir: Results directory (required for LSE)

        Returns:
            Metric result
        """
        if metric_name == 'fid':
            return self.compute_fid_metric(gt_vid, gen_vid)
        elif metric_name == 'fvd':
            return self.compute_fvd_metric(gt_vid, gen_vid)
        elif metric_name == 'csim':
            return self.compute_csim_metric(gt_vid, gen_vid)
        elif metric_name == 'lse':
            if res_dir is None:
                res_dir = self.create_results_directory()
            return self.compute_lse_metric(gt_vid, gen_vid, res_dir)
        else:
            raise ValueError(f"Unknown metric: {metric_name}")


def evaluate_videos(gt_vid: str, gt_img: str, gen_vid: str, config_path: str = 'config.yaml',
                   output_dir: str = None, device: str = None) -> Dict[str, Any]:
    """Convenience function for evaluating videos.

    Args:
        gt_vid: Ground truth video path
        gen_vid: Generated video path
        config_path: Configuration file path
        output_dir: Override output directory
        device: Override device

    Returns:
        Dictionary containing all computed metrics
    """
    evaluator = VideoEvaluator(config_path, output_dir, device)
    return evaluator.evaluate_videos(gt_vid, gt_img, gen_vid, config_path)


def main():
    """Command line interface for video evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_vid', type=str, required=True)
    parser.add_argument('--gt_img', type=str, required=True)
    parser.add_argument('--gen_vid', type=str, required=True)
    parser.add_argument('--config', type=str, default='config.yaml', help='Configuration file path')
    parser.add_argument('--output_dir', type=str, help='Override output directory from config')
    parser.add_argument('--device', type=str, help='Override device from config')
    args = parser.parse_args()

    # Evaluate videos
    results = evaluate_videos(
        gt_vid=args.gt_vid,
        gt_img=args.gt_img,
        gen_vid=args.gen_vid,
        config_path=args.config,
        output_dir=args.output_dir,
        device=args.device
    )

    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()