from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import numpy as np


@dataclass
class FieldImage:
    field_name: str
    image: np.ndarray
    bbox: Tuple[int, int, int, int]
    page: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_name": self.field_name,
            "bbox": list(self.bbox),
            "page": self.page,
            "shape": list(self.image.shape) if self.image is not None else None,
        }


@dataclass
class PreprocessResult:
    original_path: str
    pages: List[np.ndarray] = field(default_factory=list)
    aligned_pages: List[np.ndarray] = field(default_factory=list)
    denoised_pages: List[np.ndarray] = field(default_factory=list)
    binarized_pages: List[np.ndarray] = field(default_factory=list)
    field_images: List[FieldImage] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error_message: str = ""

    @property
    def page_count(self) -> int:
        return len(self.aligned_pages) if self.aligned_pages else len(self.pages)

    def get_processed_page(self, page: int = 0) -> Optional[np.ndarray]:
        if page < len(self.binarized_pages):
            return self.binarized_pages[page]
        if page < len(self.denoised_pages):
            return self.denoised_pages[page]
        if page < len(self.aligned_pages):
            return self.aligned_pages[page]
        if page < len(self.pages):
            return self.pages[page]
        return None

    def get_field_image(self, field_name: str) -> Optional[FieldImage]:
        for fi in self.field_images:
            if fi.field_name == field_name:
                return fi
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_path": self.original_path,
            "page_count": self.page_count,
            "success": self.success,
            "error_message": self.error_message,
            "metadata": self.metadata,
            "fields": [fi.to_dict() for fi in self.field_images],
        }
