import os
import datetime
import shutil
from typing import Dict, Any, Optional
import torch

from config_manager import ConfigManager

from lse.lse_api import calculate_lse_metrics
from lse.face_crop_module import FaceCropProcessor

from pixel_quality.pixel_quality import compute_pixel_quality_frame, annotate_video_with_scores
from head_motion import compute_optical_flow_motion
from hyperiqa.filter_visual_quality import get_hyper_iqa_score
from hyper_iqa import HyperNet, TargetNet


class VideoEvaluator:
    """A modular video evaluation class for computing various metrics."""

    def __init__(self, config_path: str = 'config.yaml', output_dir: Optional[str] = None, device: Optional[str] = "cuda"):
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
            self.config_manager.update_config('general', 'output_dir', output_dir)
        if device:
            self.config_manager.update_config('general', 'device', device)
        self.device = self.config.general.device

        # Create output directory if it doesn't exist
        if not os.path.exists(self.config.general.output_dir):
            os.makedirs(self.config.general.output_dir)

        # Initialize face crop processor
        self.face_processor = FaceCropProcessor(
            device=self.device,
            facedet_scale=getattr(self.config.lse, 'facedet_scale', 0.25),
            crop_scale=getattr(self.config.lse, 'crop_scale', 0.40),
            min_track=getattr(self.config.lse, 'min_track', 100),
            frame_rate=getattr(self.config.lse, 'frame_rate', 25),
            num_failed_det=getattr(self.config.lse, 'num_failed_det', 25),
            min_face_size=getattr(self.config.lse, 'min_face_size', 100),
            verbose=False
        )

        # Initialize hyper IQA model
        if self.config.hyper_iqa.enabled:
            self.model_hyper = HyperNet(16, 112, 224, 112, 56, 28, 14, 7).to(self.device)
            self.model_hyper.train(False)

            # load the pre-trained model on the koniq-10k dataset
            self.model_hyper.load_state_dict(
                (torch.load("hyperiqa/checkpoints/auxiliary/koniq_pretrained.pkl", map_location=self.device, weights_only=True))
            )

    def create_results_directory(self, parent_dir: str = None, model_name: str = None) -> str:
        """Create a timestamped results directory.

        Returns:
            Path to the created results directory
        """
        call_time = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        res_dir = os.path.join(parent_dir, f"quant_eval_folder_{call_time}_{model_name}")
        os.makedirs(res_dir, exist_ok=True)
        return res_dir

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

        preprocess_dir = os.path.join(res_dir, self.config.lse.preprocess_dir)
        tmp_dir = os.path.join(res_dir, self.config.lse.tmp_dir)

        # Preprocess the generated video for LSE evaluation
        print(f"Preprocessing video: {gen_vid}")
        crop_dir = self.face_processor.preprocess_for_lse(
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
            shutil.rmtree(res_dir)

        return lse_metrics

    def compute_pixel_quality_metric(self, gen_vid: str, gt_vid: str, gt_img: str) -> Dict[str, Any]:
        """Compute pixel quality metric if enabled.

        Args:
            gen_vid: Generated video path

        Returns:
            Pixel quality metrics dictionary
        """
        if not self.config.pixel_quality.enabled:
            return None

        if not self.config.pixel_quality.compute_real:
            pixel_quality_metrics, per_frame_scores = compute_pixel_quality_frame(gen_vid)
        else:
            pixel_quality_metrics, per_frame_scores = compute_pixel_quality_frame(gen_vid, gt_video_path=gt_vid, gt_image_path=gt_img)

        if self.config.pixel_quality.save_annotated_video:
            output_path = gen_vid.replace(".mp4", "_annotated.mp4")
            annotate_video_with_scores(gen_vid, per_frame_scores, output_path)
            print(f"Annotated video saved to {output_path}")

        if self.config.hyper_iqa.enabled:
            pixel_quality_metrics['hyper_iqa_mean'] = get_hyper_iqa_score(gen_vid, self.model_hyper, self.device)

        return pixel_quality_metrics

    def compute_motion_metric(self, gen_vid: str) -> float:
        """Compute motion metric if enabled.

        Args:
            gen_vid: Generated video path

        Returns:
            Motion metric
        """
        if not self.config.motion.enabled:
            return None
        motion_metrics = compute_optical_flow_motion(gen_vid, stride=self.config.motion.stride, scale=self.config.motion.scale)

        return motion_metrics

    def evaluate_videos(self, gt_vid: str, gt_img: str, gen_vid: str, config_path: str = None, batch_res_dir: str = None) -> Dict[str, Any]:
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

        print(f"Reference Video: {gt_vid}")
        print(f"Reference Image: {gt_img}")
        print(f"Generated Video: {gen_vid}")

        # Create results directory
        res_dir = self.create_results_directory(batch_res_dir)

        # Compute LSE
        lse_metrics = self.compute_lse_metric(gt_vid, gen_vid, res_dir)
        if self.config.general.verbose:
            print("* LSE metrics: ", lse_metrics)
        if lse_metrics is not None:
            metric_dict['lse'] = lse_metrics

        # Compute pixel quality
        pixel_quality_metrics = self.compute_pixel_quality_metric(gen_vid, gt_vid, gt_img)
        if self.config.general.verbose:
            print("* Pixel quality metrics: ", pixel_quality_metrics)
        if pixel_quality_metrics is not None:
            metric_dict['pixel_quality'] = pixel_quality_metrics

        # Compute head motion
        motion_metrics = self.compute_motion_metric(gen_vid)
        if self.config.general.verbose:
            print(f"* Head motion magnitude: {motion_metrics:.3f} degrees/frame")
        if motion_metrics is not None:
            metric_dict['head_motion'] = motion_metrics

        return metric_dict

