import os
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class OCRConfig:
    engine: str = "stub"
    confidence_threshold: float = 0.6
    lang: str = "chi_sim+eng"
    tesseract_cmd: str = ""


@dataclass
class PreprocessConfig:
    denoise_strength: int = 10
    threshold_block_size: int = 15
    threshold_C: int = 5
    deskew_max_angle: float = 15.0
    output_dpi: int = 300


@dataclass
class ValidationConfig:
    enable_date_format_check: bool = True
    date_formats: list = field(default_factory=lambda: [
        "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d",
        "%d-%m-%Y", "%d/%m/%Y",
        "%m-%d-%Y", "%m/%d/%Y"
    ])
    number_pattern: str = r"^-?\d+(\.\d+)?$"
    phone_pattern: str = r"^1[3-9]\d{9}$"
    email_pattern: str = r"^[\w\.-]+@[\w\.-]+\.\w+$"


@dataclass
class AppConfig:
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    templates_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
    output_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    temp_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")

    ocr: OCRConfig = field(default_factory=OCRConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    supported_image_formats: tuple = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif")
    supported_template_formats: tuple = (".json",)

    def ensure_dirs(self) -> None:
        for d in [self.templates_dir, self.output_dir, self.temp_dir]:
            os.makedirs(d, exist_ok=True)


def load_config(overrides: Dict[str, Any] = None) -> AppConfig:
    cfg = AppConfig()
    if overrides:
        for key, value in overrides.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
    cfg.ensure_dirs()
    return cfg
