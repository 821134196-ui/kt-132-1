import re
from typing import List, Optional, Dict, Any, Tuple
import numpy as np

from ocr_adapter.models import TextBox, FieldRecognition, OCRResult
from ocr_adapter.engine import OCREngine
from image_preprocessor import PreprocessResult, FieldImage, ImagePreprocessor
from template_manager.models import TemplateDefinition, FieldDefinition, FieldType, BoundingBox
from config import OCRConfig


class FieldRecognizer:
    def __init__(self, ocr_engine: OCREngine, config: OCRConfig = None):
        self.ocr_engine = ocr_engine
        self.config = config or OCRConfig()

    def _calculate_bbox_overlap(
        self,
        box: Tuple[int, int, int, int],
        field_bbox: BoundingBox
    ) -> float:
        bx, by, bw, bh = box
        fx, fy, fw, fh = field_bbox.to_tuple()

        x_overlap = max(0, min(bx + bw, fx + fw) - max(bx, fx))
        y_overlap = max(0, min(by + bh, fy + fh) - max(by, fy))
        overlap_area = x_overlap * y_overlap
        box_area = bw * bh

        if box_area == 0:
            return 0.0
        return overlap_area / box_area

    def _find_texts_in_bbox(
        self,
        text_boxes: List[TextBox],
        field_bbox: BoundingBox,
        overlap_threshold: float = 0.3
    ) -> List[TextBox]:
        result = []
        for tb in text_boxes:
            if tb.page != field_bbox.page:
                continue
            overlap = self._calculate_bbox_overlap(tb.bbox, field_bbox)
            if overlap >= overlap_threshold:
                result.append(tb)
        result.sort(key=lambda tb: (tb.bbox[1], tb.bbox[0]))
        return result

    def _detect_checkbox(self, field_image: np.ndarray) -> Tuple[Optional[bool], float]:
        if field_image.size == 0:
            return None, 0.0

        h, w = field_image.shape[:2]
        if len(field_image.shape) == 3:
            gray = np.dot(field_image[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        else:
            gray = field_image

        threshold = 127
        binary = (gray < threshold).astype(np.uint8)
        dark_ratio = np.sum(binary) / (h * w)

        if dark_ratio > 0.35:
            return True, min(0.95, 0.5 + dark_ratio)
        elif dark_ratio > 0.15:
            return True, 0.6 + (dark_ratio - 0.15) * 2
        elif dark_ratio < 0.05:
            return False, 0.8
        else:
            return False, 0.55

    def _normalize_value(self, field_def: FieldDefinition, raw_text: str) -> str:
        text = raw_text.strip()
        if not text:
            return text

        if field_def.field_type == FieldType.NUMBER:
            cleaned = re.sub(r"[^\d.\-]", "", text)
            return cleaned

        if field_def.field_type == FieldType.DATE:
            text = re.sub(r"[年月]", "-", text)
            text = re.sub(r"日", "", text)
            text = re.sub(r"[./]", "-", text)
            return text.strip("-")

        if field_def.field_type == FieldType.PHONE:
            cleaned = re.sub(r"\D", "", text)
            return cleaned

        return text

    def recognize_fields(
        self,
        ocr_result: OCRResult,
        preprocess_result: PreprocessResult,
        template: TemplateDefinition
    ) -> OCRResult:
        for field_def in template.fields:
            recognition = self._recognize_single_field(
                field_def, ocr_result, preprocess_result
            )
            ocr_result.fields.append(recognition)

        return ocr_result

    def _recognize_single_field(
        self,
        field_def: FieldDefinition,
        ocr_result: OCRResult,
        preprocess_result: PreprocessResult
    ) -> FieldRecognition:
        recognition = FieldRecognition(
            field_name=field_def.name,
            field_type=field_def.field_type.value,
        )

        if field_def.field_type == FieldType.CHECKBOX:
            field_img = preprocess_result.get_field_image(field_def.name)
            if field_img is not None and field_img.image is not None:
                checked, confidence = self._detect_checkbox(field_img.image)
                recognition.checked = checked
                recognition.confidence = confidence
            else:
                recognition.checked = False
                recognition.confidence = 0.5
            recognition.is_above_threshold = recognition.confidence >= self.config.confidence_threshold
            return recognition

        matched_boxes = self._find_texts_in_bbox(ocr_result.text_boxes, field_def.bbox)
        recognition.text_boxes = matched_boxes

        if not matched_boxes:
            field_img = preprocess_result.get_field_image(field_def.name)
            if field_img is not None and field_img.image is not None:
                new_boxes = self.ocr_engine.recognize_image(field_img.image, page=field_def.bbox.page)
                for nb in new_boxes:
                    bx, by, bw, bh = nb.bbox
                    fx, fy, _, _ = field_def.bbox.to_tuple()
                    nb.bbox = (bx + fx, by + fy, bw, bh)
                matched_boxes = new_boxes
                ocr_result.text_boxes.extend(new_boxes)
                recognition.text_boxes = new_boxes

        if not matched_boxes:
            recognition.value = field_def.default_value
            recognition.raw_value = field_def.default_value
            recognition.confidence = 0.3 if field_def.default_value else 0.0
            recognition.is_above_threshold = False
            return recognition

        raw_text = " ".join(tb.text for tb in matched_boxes)
        avg_confidence = sum(tb.confidence for tb in matched_boxes) / len(matched_boxes)

        recognition.raw_value = raw_text
        recognition.value = self._normalize_value(field_def, raw_text)
        recognition.confidence = avg_confidence
        recognition.is_above_threshold = avg_confidence >= self.config.confidence_threshold

        return recognition

    def process_full_pipeline(
        self,
        image_path: str,
        template: TemplateDefinition,
        preprocessor: ImagePreprocessor
    ) -> OCRResult:
        pre_result = preprocessor.preprocess(image_path, template, extract_fields=True)

        images = pre_result.binarized_pages or pre_result.aligned_pages or pre_result.pages
        ocr_result = self.ocr_engine.process_image(image_path, images)

        if ocr_result.success:
            ocr_result = self.recognize_fields(ocr_result, pre_result, template)

        ocr_result.metadata["preprocess_success"] = pre_result.success
        ocr_result.metadata["preprocess_error"] = pre_result.error_message

        return ocr_result
