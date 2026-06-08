from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
import time


@dataclass
class TextBox:
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float = 1.0
    page: int = 0

    @property
    def center(self) -> Tuple[int, int]:
        x, y, w, h = self.bbox
        return (x + w // 2, y + h // 2)

    @property
    def area(self) -> int:
        _, _, w, h = self.bbox
        return w * h

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "bbox": list(self.bbox),
            "confidence": self.confidence,
            "page": self.page,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TextBox":
        return cls(
            text=data["text"],
            bbox=tuple(data["bbox"]),
            confidence=float(data.get("confidence", 1.0)),
            page=int(data.get("page", 0)),
        )


@dataclass
class FieldRecognition:
    field_name: str
    field_type: str
    value: Optional[str] = None
    raw_value: Optional[str] = None
    confidence: float = 0.0
    checked: Optional[bool] = None
    text_boxes: List[TextBox] = field(default_factory=list)
    is_above_threshold: bool = True

    @property
    def is_valid(self) -> bool:
        return self.value is not None and self.value.strip() != ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_name": self.field_name,
            "field_type": self.field_type,
            "value": self.value,
            "raw_value": self.raw_value,
            "confidence": self.confidence,
            "checked": self.checked,
            "is_above_threshold": self.is_above_threshold,
            "is_valid": self.is_valid,
            "text_boxes": [tb.to_dict() for tb in self.text_boxes],
        }


@dataclass
class OCRResult:
    image_path: str
    text_boxes: List[TextBox] = field(default_factory=list)
    fields: List[FieldRecognition] = field(default_factory=list)
    processing_time: float = 0.0
    success: bool = True
    error_message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_key_value(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for f in self.fields:
            if f.field_type == "checkbox":
                result[f.field_name] = f.checked
            else:
                result[f.field_name] = f.value
        return result

    def get_field(self, field_name: str) -> Optional[FieldRecognition]:
        for f in self.fields:
            if f.field_name == field_name:
                return f
        return None

    def get_low_confidence_fields(self, threshold: float = 0.6) -> List[FieldRecognition]:
        return [f for f in self.fields if f.confidence < threshold]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "success": self.success,
            "error_message": self.error_message,
            "processing_time": self.processing_time,
            "metadata": self.metadata,
            "text_boxes": [tb.to_dict() for tb in self.text_boxes],
            "fields": [f.to_dict() for f in self.fields],
            "key_value": self.to_key_value(),
        }
