import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

@dataclass
class GeneralConfig:
    device: str = "cuda"
    verbose: bool = True
    output_dir: str = "./eval_results"

@dataclass
class FIDConfig:
    enabled: bool = True
    batch_size: int = 50
    num_workers: int = 4
    feature_extractor: str = "inception_v3"

@dataclass
class FVDConfig:
    enabled: bool = True
    num_frames: int = -1
    resize_height: int = 224
    resize_width: int = 224

@dataclass
class CSIMConfig:
    enabled: bool = True
    network: str = "r100"
    weight_path: str = "./arcface_torch/backbone.pth"
    max_frames: Optional[int] = None
    device: str = "cuda"

@dataclass
class LSEConfig:
    enabled: bool = True
    model_path: str = "./lse/syncnet_python/data/syncnet_v2.model"
    batch_size: int = 20
    vshift: int = 15
    preprocess_dir: str = "./lse/syncnet_python/data/work"
    tmp_dir: str = "./tmp"
    reference: str = ""
    device: str = "cuda"

    # Face preprocessing parameters
    facedet_scale: float = 0.25
    crop_scale: float = 0.40
    min_track: int = 100
    frame_rate: int = 25
    num_failed_det: int = 25
    min_face_size: int = 100
    clean_tmp: bool = True

@dataclass
class PixelQualityConfig:
    enabled: bool = True
    compute_real: bool = False
    save_annotated_video: bool = True

@dataclass
class MotionConfig:
    enabled: bool = True
    stride: int = 3
    scale: float = 1.0

@dataclass
class HyperIQAConfig:
    enabled: bool = True

@dataclass
class Config:
    """Unified configuration for all evaluation metrics."""
    general: GeneralConfig = field(default_factory=GeneralConfig)
    fid: FIDConfig = field(default_factory=FIDConfig)
    fvd: FVDConfig = field(default_factory=FVDConfig)
    csim: CSIMConfig = field(default_factory=CSIMConfig)
    lse: LSEConfig = field(default_factory=LSEConfig)
    pixel_quality: PixelQualityConfig = field(default_factory=PixelQualityConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    hyper_iqa: HyperIQAConfig = field(default_factory=HyperIQAConfig)

class ConfigManager:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> Config:
        """Load configuration from YAML file with defaults."""
        defaults = Config()

        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                yaml_config = yaml.safe_load(f) or {}

            # Update each section
            if 'general' in yaml_config:
                defaults.general = GeneralConfig(**yaml_config['general'])

            if 'fid' in yaml_config:
                defaults.fid = FIDConfig(**yaml_config['fid'])

            if 'fvd' in yaml_config:
                defaults.fvd = FVDConfig(**yaml_config['fvd'])

            if 'csim' in yaml_config:
                defaults.csim = CSIMConfig(**yaml_config['csim'])

            if 'lse' in yaml_config:
                defaults.lse = LSEConfig(**yaml_config['lse'])

            if 'pixel_quality' in yaml_config:
                defaults.pixel_quality = PixelQualityConfig(**yaml_config['pixel_quality'])

            if 'motion' in yaml_config:
                defaults.motion = MotionConfig(**yaml_config['motion'])

            if 'hyper_iqa' in yaml_config:
                defaults.hyper_iqa = HyperIQAConfig(**yaml_config['hyper_iqa'])

        return defaults

    def get_config(self) -> Config:
        """Get the complete configuration."""
        return self.config

    def update_config(self, section: str, key: str, value: Any) -> None:
        """Update a configuration value."""
        if hasattr(self.config, section):
            section_obj = getattr(self.config, section)
            if hasattr(section_obj, key):
                setattr(section_obj, key, value)
            else:
                raise ValueError(f"Unknown key '{key}' in section '{section}'")
        else:
            raise ValueError(f"Unknown section: {section}")

    def save_config(self) -> None:
        """Save current configuration to YAML file."""
        config_dict = {
            'general': self.config.general.__dict__,
            'fid': self.config.fid.__dict__,
            'fvd': self.config.fvd.__dict__,
            'csim': self.config.csim.__dict__,
            'lse': self.config.lse.__dict__,
            'pixel_quality': self.config.pixel_quality.__dict__,
            'motion': self.config.motion.__dict__,
            'hyper_iqa': self.config.hyper_iqa.__dict__
        }

        with open(self.config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)