import os
import glob
import time
import uuid
from typing import List, Optional, Callable, Dict, Any

from batch_processor.models import BatchResult, BatchItem
from template_manager import TemplateManager, TemplateDefinition
from image_preprocessor import ImagePreprocessor
from ocr_adapter import OCREngine, FieldRecognizer, OCRResult
from field_validator import FieldValidator, ReviewQueue, DocumentValidation
from config import AppConfig


class BatchProcessor:
    def __init__(
        self,
        config: AppConfig,
        template_manager: TemplateManager,
        preprocessor: ImagePreprocessor,
        recognizer: FieldRecognizer,
        validator: FieldValidator,
    ):
        self.config = config
        self.template_manager = template_manager
        self.preprocessor = preprocessor
        self.recognizer = recognizer
        self.validator = validator

    def collect_images(
        self,
        input_dir: str,
        recursive: bool = True
    ) -> List[str]:
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"Input directory not found: {input_dir}")

        images: List[str] = []
        if recursive:
            for root, _, files in os.walk(input_dir):
                for f in files:
                    if f.lower().endswith(self.config.supported_image_formats):
                        images.append(os.path.join(root, f))
        else:
            for f in os.listdir(input_dir):
                fp = os.path.join(input_dir, f)
                if os.path.isfile(fp) and f.lower().endswith(self.config.supported_image_formats):
                    images.append(fp)

        return sorted(images)

    def process_single(
        self,
        image_path: str,
        template: TemplateDefinition,
        review_queue: Optional[ReviewQueue] = None
    ) -> BatchItem:
        item = BatchItem(
            image_path=image_path,
            template_name=template.name,
        )
        start = time.time()

        try:
            ocr_result = self.recognizer.process_full_pipeline(
                image_path, template, self.preprocessor
            )

            if not ocr_result.success:
                item.error_message = ocr_result.error_message or "OCR processing failed"
                item.processing_time = time.time() - start
                return item

            validation = self.validator.validate_document(
                template, ocr_result, review_queue,
                confidence_threshold=self.config.ocr.confidence_threshold,
            )

            item.ocr_result = ocr_result
            item.validation = validation
            item.success = True
        except Exception as e:
            item.error_message = str(e)

        item.processing_time = time.time() - start
        return item

    def process_batch(
        self,
        input_dir: str,
        template_name: str,
        recursive: bool = True,
        progress_callback: Optional[Callable[[int, int, BatchItem], None]] = None,
        create_review_queue: bool = True,
    ) -> BatchResult:
        template = self.template_manager.load(template_name)
        if template is None:
            raise ValueError(f"Template not found: {template_name}")

        images = self.collect_images(input_dir, recursive)
        batch = BatchResult(
            batch_id=str(uuid.uuid4())[:12],
            start_time=time.time(),
            review_queue=ReviewQueue() if create_review_queue else None,
        )

        total = len(images)
        for idx, img_path in enumerate(images):
            item = self.process_single(img_path, template, batch.review_queue)
            batch.add_item(item)

            if progress_callback:
                try:
                    progress_callback(idx + 1, total, item)
                except Exception:
                    pass

        batch.finalize()
        return batch

    def process_batch_with_template_map(
        self,
        template_image_map: Dict[str, List[str]],
        progress_callback: Optional[Callable[[int, int, BatchItem], None]] = None,
        create_review_queue: bool = True,
    ) -> BatchResult:
        batch = BatchResult(
            batch_id=str(uuid.uuid4())[:12],
            start_time=time.time(),
            review_queue=ReviewQueue() if create_review_queue else None,
        )

        total_items = sum(len(imgs) for imgs in template_image_map.values())
        processed = 0

        for tpl_name, images in template_image_map.items():
            template = self.template_manager.load(tpl_name)
            if template is None:
                for img in images:
                    item = BatchItem(
                        image_path=img,
                        template_name=tpl_name,
                        success=False,
                        error_message=f"Template not found: {tpl_name}",
                    )
                    batch.add_item(item)
                    processed += 1
                    if progress_callback:
                        try:
                            progress_callback(processed, total_items, item)
                        except Exception:
                            pass
                continue

            for img_path in images:
                item = self.process_single(img_path, template, batch.review_queue)
                batch.add_item(item)
                processed += 1

                if progress_callback:
                    try:
                        progress_callback(processed, total_items, item)
                    except Exception:
                        pass

        batch.finalize()
        return batch
