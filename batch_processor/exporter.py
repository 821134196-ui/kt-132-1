import os
import json
import csv
from typing import List, Dict, Any, Optional

from batch_processor.models import BatchResult
from field_validator.models import ReviewQueue


class ResultExporter:
    @staticmethod
    def ensure_dir(filepath: str) -> None:
        d = os.path.dirname(filepath)
        if d:
            os.makedirs(d, exist_ok=True)

    @staticmethod
    def export_json(
        batch_result: BatchResult,
        output_path: str,
        pretty: bool = True
    ) -> str:
        ResultExporter.ensure_dir(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            if pretty:
                json.dump(batch_result.to_dict(), f, ensure_ascii=False, indent=2)
            else:
                json.dump(batch_result.to_dict(), f, ensure_ascii=False)
        return output_path

    @staticmethod
    def export_json_lines(
        batch_result: BatchResult,
        output_path: str
    ) -> str:
        ResultExporter.ensure_dir(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            for item in batch_result.items:
                f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
        return output_path

    @staticmethod
    def export_csv(
        batch_result: BatchResult,
        output_path: str,
        fieldnames: Optional[List[str]] = None,
        include_metadata: bool = True
    ) -> str:
        ResultExporter.ensure_dir(output_path)

        rows = batch_result.to_flat_list()

        if not rows:
            with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([])
            return output_path

        if fieldnames is None:
            all_keys = set()
            for row in rows:
                all_keys.update(row.keys())
            meta_keys = {"_image_path", "_template_name", "_success", "_error_message",
                         "_processing_time", "_overall_confidence", "_is_valid", "_needs_review"}
            if include_metadata:
                ordered_keys = [k for k in meta_keys if k in all_keys]
                other_keys = sorted([k for k in all_keys if k not in meta_keys])
                fieldnames = ordered_keys + other_keys
            else:
                fieldnames = sorted(all_keys)

        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

        return output_path

    @staticmethod
    def export_key_value_json(
        batch_result: BatchResult,
        output_path: str,
        pretty: bool = True
    ) -> str:
        ResultExporter.ensure_dir(output_path)
        data: Dict[str, Any] = {
            "batch_id": batch_result.batch_id,
            "summary": {
                "total_count": batch_result.total_count,
                "success_count": batch_result.success_count,
                "failed_count": batch_result.failed_count,
                "success_rate": batch_result.success_rate,
                "duration_seconds": batch_result.duration,
            },
            "results": []
        }
        for item in batch_result.items:
            entry = {
                "image_path": item.image_path,
                "template_name": item.template_name,
                "success": item.success,
            }
            if item.ocr_result:
                entry["fields"] = item.ocr_result.to_key_value()
                entry["confidences"] = {
                    f.field_name: f.confidence for f in item.ocr_result.fields
                }
            if item.validation:
                entry["is_valid"] = item.validation.is_valid
                entry["needs_review"] = item.validation.needs_review
                entry["overall_confidence"] = item.validation.overall_confidence
                entry["errors"] = {
                    f.field_name: [e.message for e in f.errors]
                    for f in item.validation.fields if f.has_errors
                }
            if item.error_message:
                entry["error"] = item.error_message
            data["results"].append(entry)

        with open(output_path, "w", encoding="utf-8") as f:
            if pretty:
                json.dump(data, f, ensure_ascii=False, indent=2)
            else:
                json.dump(data, f, ensure_ascii=False)
        return output_path

    @staticmethod
    def export_review_queue_csv(
        review_queue: ReviewQueue,
        output_path: str
    ) -> str:
        ResultExporter.ensure_dir(output_path)
        items = review_queue.to_list()

        if not items:
            with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["review_id", "document_path", "template_name", "field_name",
                                 "current_value", "confidence", "reason", "error_code",
                                 "created_at", "reviewed", "resolved_value"])
            return output_path

        fieldnames = list(items[0].keys())
        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in items:
                writer.writerow(row)

        return output_path

    @staticmethod
    def export_review_queue_json(
        review_queue: ReviewQueue,
        output_path: str,
        pretty: bool = True
    ) -> str:
        ResultExporter.ensure_dir(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            if pretty:
                json.dump(review_queue.to_dict(), f, ensure_ascii=False, indent=2)
            else:
                json.dump(review_queue.to_dict(), f, ensure_ascii=False)
        return output_path
