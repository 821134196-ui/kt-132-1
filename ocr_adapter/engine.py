import os
import re
import random
from typing import List, Optional, Dict, Any, Tuple
from abc import ABC, abstractmethod
import numpy as np

from ocr_adapter.models import TextBox, OCRResult
from config import OCRConfig


class OCREngine(ABC):
    def __init__(self, config: OCRConfig = None):
        self.config = config or OCRConfig()

    @abstractmethod
    def recognize_image(self, image: np.ndarray, page: int = 0) -> List[TextBox]:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass

    def process_image(self, image_path: str, images: List[np.ndarray] = None) -> OCRResult:
        import time
        start = time.time()
        result = OCRResult(image_path=image_path)

        try:
            if images:
                for page_idx, img in enumerate(images):
                    result.text_boxes.extend(self.recognize_image(img, page=page_idx))
            else:
                result.text_boxes = self.recognize_image(np.array([]), page=0)

            result.success = True
        except Exception as e:
            result.success = False
            result.error_message = str(e)

        result.processing_time = time.time() - start
        return result


class StubOCREngine(OCREngine):
    """
    占位 OCR 引擎，用于开发和测试。
    根据模板字段名和类型生成模拟识别结果。
    """

    def __init__(self, config: OCRConfig = None):
        super().__init__(config)
        self._mock_data: Dict[str, Dict[str, Any]] = {}

    def is_available(self) -> bool:
        return True

    def set_mock_field_value(self, image_path: str, field_name: str, value: Any, confidence: float = 0.9) -> None:
        if image_path not in self._mock_data:
            self._mock_data[image_path] = {}
        self._mock_data[image_path][field_name] = {"value": value, "confidence": confidence}

    def set_mock_data(self, image_path: str, data: Dict[str, Dict[str, Any]]) -> None:
        self._mock_data[image_path] = data

    def recognize_image(self, image: np.ndarray, page: int = 0) -> List[TextBox]:
        boxes: List[TextBox] = []
        h, w = image.shape[:2] if image.size > 0 else (1000, 1000)

        mock_samples = self._generate_mock_text_samples(w, h, page)
        for sample in mock_samples:
            boxes.append(TextBox(
                text=sample["text"],
                bbox=sample["bbox"],
                confidence=sample.get("confidence", random.uniform(0.7, 0.99)),
                page=page,
            ))

        return boxes

    def _generate_mock_text_samples(self, img_w: int, img_h: int, page: int) -> List[Dict[str, Any]]:
        samples = [
            {"text": "表单标题", "bbox": (img_w // 3, 30, 200, 40), "confidence": 0.95},
            {"text": "2024-01-15", "bbox": (100, 100, 150, 30), "confidence": 0.90},
            {"text": "张三", "bbox": (100, 160, 100, 30), "confidence": 0.88},
            {"text": "13800138000", "bbox": (100, 220, 140, 30), "confidence": 0.92},
            {"text": "zhangsan@example.com", "bbox": (100, 280, 220, 30), "confidence": 0.85},
            {"text": "10000.00", "bbox": (100, 340, 120, 30), "confidence": 0.91},
            {"text": "备注信息示例", "bbox": (100, 400, 300, 60), "confidence": 0.78},
        ]
        return samples


class TesseractOCREngine(OCREngine):
    def __init__(self, config: OCRConfig = None):
        super().__init__(config)
        self._pytesseract = None
        self._try_import()

    def _try_import(self) -> None:
        try:
            import pytesseract
            self._pytesseract = pytesseract
            if self.config.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.config.tesseract_cmd
        except ImportError:
            self._pytesseract = None

    def is_available(self) -> bool:
        return self._pytesseract is not None

    def recognize_image(self, image: np.ndarray, page: int = 0) -> List[TextBox]:
        if not self.is_available():
            raise RuntimeError("Tesseract is not available. Install pytesseract and tesseract-ocr.")

        if image.size == 0:
            return []

        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(image)

        data = self._pytesseract.image_to_data(
            pil_img,
            lang=self.config.lang,
            output_type=self._pytesseract.Output.DICT,
        )

        boxes: List[TextBox] = []
        n_boxes = len(data["text"])
        for i in range(n_boxes):
            text = data["text"][i].strip()
            if not text:
                continue
            conf = int(data["conf"][i])
            if conf < 0:
                continue
            (x, y, w, h) = (data["left"][i], data["top"][i], data["width"][i], data["height"][i])
            boxes.append(TextBox(
                text=text,
                bbox=(x, y, w, h),
                confidence=conf / 100.0,
                page=page,
            ))

        return boxes
