import os
from typing import Optional, Dict, Any, List

from config import AppConfig, load_config
from template_manager import TemplateManager, TemplateDefinition
from image_preprocessor import ImagePreprocessor
from ocr_adapter import OCREngine, StubOCREngine, FieldRecognizer
from field_validator import FieldValidator, ReviewQueue, DocumentValidation
from batch_processor import BatchProcessor, ResultExporter, BatchResult


class OCRFormPipeline:
    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or load_config()
        self.config.ensure_dirs()

        self.template_manager = TemplateManager(self.config.templates_dir)
        self.preprocessor = ImagePreprocessor(self.config.preprocess)
        self.ocr_engine: OCREngine = StubOCREngine(self.config.ocr)
        self.recognizer = FieldRecognizer(self.ocr_engine, self.config.ocr)
        self.validator = FieldValidator(self.config.validation)
        self.batch_processor = BatchProcessor(
            self.config,
            self.template_manager,
            self.preprocessor,
            self.recognizer,
            self.validator,
        )
        self.review_queue = ReviewQueue()

    def set_ocr_engine(self, engine: OCREngine) -> None:
        self.ocr_engine = engine
        self.recognizer = FieldRecognizer(engine, self.config.ocr)
        self.batch_processor = BatchProcessor(
            self.config,
            self.template_manager,
            self.preprocessor,
            self.recognizer,
            self.validator,
        )

    def process_single(
        self,
        image_path: str,
        template_name: str,
        validate: bool = True
    ) -> Dict[str, Any]:
        template = self.template_manager.load(template_name)
        if template is None:
            raise ValueError(f"Template not found: {template_name}")

        ocr_result = self.recognizer.process_full_pipeline(
            image_path, template, self.preprocessor
        )

        result: Dict[str, Any] = {
            "image_path": image_path,
            "template_name": template_name,
            "ocr_success": ocr_result.success,
            "ocr_error": ocr_result.error_message,
            "key_value": ocr_result.to_key_value(),
            "fields": [f.to_dict() for f in ocr_result.fields],
            "processing_time": ocr_result.processing_time,
        }

        if validate and ocr_result.success:
            validation = self.validator.validate_document(
                template, ocr_result, self.review_queue,
                confidence_threshold=self.config.ocr.confidence_threshold,
            )
            result["validation"] = validation.to_dict()
            result["is_valid"] = validation.is_valid
            result["needs_review"] = validation.needs_review

        return result

    def process_directory(
        self,
        input_dir: str,
        template_name: str,
        recursive: bool = True,
        output_prefix: str = "batch_result",
        export_csv: bool = True,
        export_json: bool = True,
        export_review: bool = True,
    ) -> BatchResult:
        def progress_cb(processed: int, total: int, item) -> None:
            status = "OK" if item.success else "FAIL"
            filename = os.path.basename(item.image_path)
            print(f"[{processed}/{total}] {status} {filename}")

        batch = self.batch_processor.process_batch(
            input_dir, template_name,
            recursive=recursive,
            progress_callback=progress_cb,
            create_review_queue=True,
        )

        if batch.review_queue:
            for item in batch.review_queue.items:
                self.review_queue.add(item)

        prefix = os.path.join(self.config.output_dir, output_prefix)

        if export_json:
            json_path = ResultExporter.export_json(batch, f"{prefix}.json")
            print(f"Exported JSON: {json_path}")

            kv_path = ResultExporter.export_key_value_json(batch, f"{prefix}_kv.json")
            print(f"Exported KeyValue JSON: {kv_path}")

        if export_csv:
            csv_path = ResultExporter.export_csv(batch, f"{prefix}.csv")
            print(f"Exported CSV: {csv_path}")

        if export_review and batch.review_queue and batch.review_queue.pending_count > 0:
            rq_csv = ResultExporter.export_review_queue_csv(
                batch.review_queue, f"{prefix}_review.csv"
            )
            print(f"Exported Review Queue CSV: {rq_csv} ({batch.review_queue.pending_count} pending)")

        return batch

    def save_template(self, template: TemplateDefinition) -> str:
        return self.template_manager.save(template)

    def load_template(self, template_name: str) -> Optional[TemplateDefinition]:
        return self.template_manager.load(template_name)

    def list_templates(self) -> List[Dict[str, Any]]:
        return self.template_manager.list_templates()

    def get_review_queue(self) -> ReviewQueue:
        return self.review_queue

    def export_review_queue(self, output_path: str, fmt: str = "csv") -> str:
        if fmt == "json":
            return ResultExporter.export_review_queue_json(self.review_queue, output_path)
        else:
            return ResultExporter.export_review_queue_csv(self.review_queue, output_path)
