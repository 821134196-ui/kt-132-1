import re
from datetime import datetime
from typing import Optional, List
import time

from field_validator.models import (
    FieldValidation,
    DocumentValidation,
    ReviewQueue,
    ValidationErrorCode,
)
from template_manager.models import (
    TemplateDefinition,
    FieldDefinition,
    FieldType,
    ValidationRule,
)
from ocr_adapter.models import OCRResult, FieldRecognition
from config import ValidationConfig


class FieldValidator:
    def __init__(self, config: ValidationConfig = None):
        self.config = config or ValidationConfig()

    def _check_required(self, fv: FieldValidation, rule: ValidationRule, value: Optional[str]) -> None:
        if rule.required and (value is None or value.strip() == ""):
            fv.add_error(
                ValidationErrorCode.REQUIRED_MISSING,
                "必填字段不能为空",
            )
            fv.needs_review = True

    def _check_length(
        self,
        fv: FieldValidation,
        rule: ValidationRule,
        value: str
    ) -> None:
        if rule.min_length is not None and len(value) < rule.min_length:
            fv.add_error(
                ValidationErrorCode.VALUE_TOO_SHORT,
                f"值长度不能少于 {rule.min_length} 个字符（当前：{len(value)}）",
                {"min_length": rule.min_length, "actual_length": len(value)},
            )
        if rule.max_length is not None and len(value) > rule.max_length:
            fv.add_error(
                ValidationErrorCode.VALUE_TOO_LONG,
                f"值长度不能超过 {rule.max_length} 个字符（当前：{len(value)}）",
                {"max_length": rule.max_length, "actual_length": len(value)},
            )

    def _check_pattern(
        self,
        fv: FieldValidation,
        rule: ValidationRule,
        value: str
    ) -> None:
        if rule.pattern and value:
            try:
                if not re.match(rule.pattern, value):
                    fv.add_error(
                        ValidationErrorCode.INVALID_FORMAT,
                        f"值格式不匹配要求",
                        {"pattern": rule.pattern, "value": value},
                    )
                    fv.needs_review = True
            except re.error:
                pass

    def _check_date(self, fv: FieldValidation, rule: ValidationRule, value: str) -> None:
        if not value:
            return

        formats = self.config.date_formats if self.config.enable_date_format_check else []
        if rule.date_format:
            formats = [rule.date_format] + formats

        parsed = False
        for fmt in formats:
            try:
                datetime.strptime(value, fmt)
                parsed = True
                break
            except ValueError:
                continue

        if not parsed and self.config.enable_date_format_check:
            fv.add_error(
                ValidationErrorCode.INVALID_DATE,
                f"无效的日期格式: {value}",
                {"value": value, "expected_formats": formats},
            )
            fv.needs_review = True

    def _check_number(
        self,
        fv: FieldValidation,
        rule: ValidationRule,
        value: str
    ) -> None:
        if not value:
            return

        try:
            num = float(value)
        except ValueError:
            if re.match(self.config.number_pattern, value):
                try:
                    num = float(value)
                except ValueError:
                    fv.add_error(
                        ValidationErrorCode.INVALID_NUMBER,
                        f"无效的数字格式: {value}",
                        {"value": value},
                    )
                    fv.needs_review = True
                    return
            else:
                fv.add_error(
                    ValidationErrorCode.INVALID_NUMBER,
                    f"无效的数字格式: {value}",
                    {"value": value},
                )
                fv.needs_review = True
                return

        if rule.min_value is not None and num < rule.min_value:
            fv.add_error(
                ValidationErrorCode.VALUE_TOO_SMALL,
                f"数值不能小于 {rule.min_value}（当前：{num}）",
                {"min_value": rule.min_value, "actual": num},
            )
        if rule.max_value is not None and num > rule.max_value:
            fv.add_error(
                ValidationErrorCode.VALUE_TOO_LARGE,
                f"数值不能大于 {rule.max_value}（当前：{num}）",
                {"max_value": rule.max_value, "actual": num},
            )

    def _check_phone(self, fv: FieldValidation, value: str) -> None:
        if value and not re.match(self.config.phone_pattern, value):
            fv.add_error(
                ValidationErrorCode.INVALID_PHONE,
                f"无效的手机号码: {value}",
                {"value": value},
            )
            fv.needs_review = True

    def _check_email(self, fv: FieldValidation, value: str) -> None:
        if value and not re.match(self.config.email_pattern, value):
            fv.add_error(
                ValidationErrorCode.INVALID_EMAIL,
                f"无效的邮箱地址: {value}",
                {"value": value},
            )
            fv.needs_review = True

    def _check_options(
        self,
        fv: FieldValidation,
        options: List[str],
        value: str
    ) -> None:
        if options and value and value not in options:
            fv.add_error(
                ValidationErrorCode.INVALID_OPTION,
                f"值不在可选列表中: {value}",
                {"options": options, "value": value},
            )
            fv.needs_review = True

    def _check_confidence(
        self,
        fv: FieldValidation,
        recognition: FieldRecognition,
        threshold: float
    ) -> None:
        if recognition.confidence < threshold:
            fv.add_warning(
                ValidationErrorCode.LOW_CONFIDENCE,
                f"识别置信度较低: {recognition.confidence:.2f} < {threshold}",
                {"confidence": recognition.confidence, "threshold": threshold},
            )
            fv.needs_review = True

    def validate_field(
        self,
        field_def: FieldDefinition,
        recognition: FieldRecognition,
        confidence_threshold: float = 0.6
    ) -> FieldValidation:
        fv = FieldValidation(field_name=field_def.name)
        rule = field_def.validation
        value = recognition.value if recognition.value is not None else ""

        self._check_required(fv, rule, value)

        if value:
            self._check_length(fv, rule, value)
            self._check_pattern(fv, rule, value)

            if field_def.field_type == FieldType.DATE:
                self._check_date(fv, rule, value)
            elif field_def.field_type == FieldType.NUMBER:
                self._check_number(fv, rule, value)
            elif field_def.field_type == FieldType.PHONE:
                self._check_phone(fv, value)
            elif field_def.field_type == FieldType.EMAIL:
                self._check_email(fv, value)

            if field_def.options:
                self._check_options(fv, field_def.options, value)

        self._check_confidence(fv, recognition, confidence_threshold)

        return fv

    def validate_document(
        self,
        template: TemplateDefinition,
        ocr_result: OCRResult,
        review_queue: Optional[ReviewQueue] = None,
        confidence_threshold: float = 0.6
    ) -> DocumentValidation:
        start = time.time()
        dv = DocumentValidation(
            document_path=ocr_result.image_path,
            template_name=template.name,
        )

        total_confidence = 0.0
        count = 0

        for field_def in template.fields:
            recognition = ocr_result.get_field(field_def.name)
            if recognition is None:
                from ..ocr_adapter.models import FieldRecognition
                recognition = FieldRecognition(
                    field_name=field_def.name,
                    field_type=field_def.field_type.value,
                    value=field_def.default_value,
                    confidence=0.0,
                )

            fv = self.validate_field(field_def, recognition, confidence_threshold)
            dv.fields.append(fv)

            if fv.has_errors:
                dv.is_valid = False
            if fv.needs_review:
                dv.needs_review = True

            total_confidence += recognition.confidence
            count += 1

            if review_queue is not None and (fv.needs_review or fv.has_errors):
                for err in fv.errors:
                    review_queue.add_item(
                        document_path=ocr_result.image_path,
                        template_name=template.name,
                        field_name=field_def.name,
                        current_value=recognition.value,
                        confidence=recognition.confidence,
                        reason=err.message,
                        error_code=err.code.value,
                    )
                for warn in fv.warnings:
                    review_queue.add_item(
                        document_path=ocr_result.image_path,
                        template_name=template.name,
                        field_name=field_def.name,
                        current_value=recognition.value,
                        confidence=recognition.confidence,
                        reason=warn.message,
                        error_code=warn.code.value,
                    )

        if count > 0:
            dv.overall_confidence = total_confidence / count

        dv.processing_time = time.time() - start
        return dv
