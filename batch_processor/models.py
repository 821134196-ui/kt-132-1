from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import time

from ocr_adapter.models import OCRResult
from field_validator.models import DocumentValidation, ReviewQueue


@dataclass
class BatchItem:
    image_path: str
    template_name: str
    success: bool = False
    ocr_result: Optional[OCRResult] = None
    validation: Optional[DocumentValidation] = None
    error_message: str = ""
    processing_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "template_name": self.template_name,
            "success": self.success,
            "error_message": self.error_message,
            "processing_time": self.processing_time,
            "ocr_result": self.ocr_result.to_dict() if self.ocr_result else None,
            "validation": self.validation.to_dict() if self.validation else None,
            "key_value": self.ocr_result.to_key_value() if self.ocr_result else {},
        }

    def to_flat_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "_image_path": self.image_path,
            "_template_name": self.template_name,
            "_success": self.success,
            "_error_message": self.error_message,
            "_processing_time": self.processing_time,
            "_overall_confidence": self.validation.overall_confidence if self.validation else 0.0,
            "_is_valid": self.validation.is_valid if self.validation else False,
            "_needs_review": self.validation.needs_review if self.validation else False,
        }

        if self.ocr_result:
            kv = self.ocr_result.to_key_value()
            for k, v in kv.items():
                result[k] = v

            for f in self.ocr_result.fields:
                result[f"{f.field_name}__confidence"] = f.confidence
                result[f"{f.field_name}__raw"] = f.raw_value

        return result


@dataclass
class BatchResult:
    batch_id: str = ""
    items: List[BatchItem] = field(default_factory=list)
    total_count: int = 0
    success_count: int = 0
    failed_count: int = 0
    start_time: float = field(default_factory=time.time)
    end_time: float = 0.0
    review_queue: Optional[ReviewQueue] = None

    @property
    def duration(self) -> float:
        if self.end_time == 0.0:
            return time.time() - self.start_time
        return self.end_time - self.start_time

    @property
    def success_rate(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.success_count / self.total_count

    @property
    def failed_items(self) -> List[BatchItem]:
        return [item for item in self.items if not item.success]

    @property
    def successful_items(self) -> List[BatchItem]:
        return [item for item in self.items if item.success]

    def add_item(self, item: BatchItem) -> None:
        self.items.append(item)
        self.total_count += 1
        if item.success:
            self.success_count += 1
        else:
            self.failed_count += 1

    def finalize(self) -> None:
        self.end_time = time.time()
        self.total_count = len(self.items)
        self.success_count = len(self.successful_items)
        self.failed_count = len(self.failed_items)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "total_count": self.total_count,
            "success_count": self.success_count,
            "failed_count": self.failed_count,
            "success_rate": self.success_rate,
            "duration_seconds": self.duration,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "review_pending_count": self.review_queue.pending_count if self.review_queue else 0,
            "items": [item.to_dict() for item in self.items],
        }

    def to_flat_list(self) -> List[Dict[str, Any]]:
        return [item.to_flat_dict() for item in self.items]
