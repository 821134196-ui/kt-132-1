from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum
import time
import uuid


class ValidationErrorCode(str, Enum):
    REQUIRED_MISSING = "required_missing"
    INVALID_FORMAT = "invalid_format"
    INVALID_DATE = "invalid_date"
    INVALID_NUMBER = "invalid_number"
    INVALID_EMAIL = "invalid_email"
    INVALID_PHONE = "invalid_phone"
    VALUE_TOO_SHORT = "value_too_short"
    VALUE_TOO_LONG = "value_too_long"
    VALUE_TOO_SMALL = "value_too_small"
    VALUE_TOO_LARGE = "value_too_large"
    LOW_CONFIDENCE = "low_confidence"
    INVALID_OPTION = "invalid_option"
    CUSTOM_RULE_FAILED = "custom_rule_failed"


class ValidationSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class ValidationError:
    code: ValidationErrorCode
    message: str
    severity: ValidationSeverity = ValidationSeverity.ERROR
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "severity": self.severity.value,
            "details": self.details,
        }


@dataclass
class FieldValidation:
    field_name: str
    is_valid: bool = True
    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationError] = field(default_factory=list)
    corrected_value: Optional[str] = None
    needs_review: bool = False

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    def add_error(self, code: ValidationErrorCode, message: str, details: Dict[str, Any] = None) -> None:
        self.errors.append(ValidationError(
            code=code,
            message=message,
            severity=ValidationSeverity.ERROR,
            details=details or {},
        ))
        self.is_valid = False

    def add_warning(self, code: ValidationErrorCode, message: str, details: Dict[str, Any] = None) -> None:
        self.warnings.append(ValidationError(
            code=code,
            message=message,
            severity=ValidationSeverity.WARNING,
            details=details or {},
        ))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_name": self.field_name,
            "is_valid": self.is_valid,
            "needs_review": self.needs_review,
            "corrected_value": self.corrected_value,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
        }


@dataclass
class DocumentValidation:
    document_path: str
    template_name: str
    is_valid: bool = True
    fields: List[FieldValidation] = field(default_factory=list)
    overall_confidence: float = 1.0
    needs_review: bool = False
    processing_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.fields if f.has_errors)

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.fields if f.has_warnings)

    @property
    def fields_needing_review(self) -> List[FieldValidation]:
        return [f for f in self.fields if f.needs_review]

    def get_field(self, field_name: str) -> Optional[FieldValidation]:
        for f in self.fields:
            if f.field_name == field_name:
                return f
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_path": self.document_path,
            "template_name": self.template_name,
            "is_valid": self.is_valid,
            "needs_review": self.needs_review,
            "overall_confidence": self.overall_confidence,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "processing_time": self.processing_time,
            "metadata": self.metadata,
            "fields": [f.to_dict() for f in self.fields],
        }


@dataclass
class ReviewItem:
    document_path: str
    template_name: str
    field_name: str
    current_value: Optional[str]
    review_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    expected_value: Optional[str] = None
    confidence: float = 0.0
    reason: str = ""
    error_code: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    reviewed: bool = False
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[float] = None
    resolved_value: Optional[str] = None
    notes: str = ""

    def mark_reviewed(self, resolved_value: str, reviewer: str = "system", notes: str = "") -> None:
        self.reviewed = True
        self.reviewed_by = reviewer
        self.reviewed_at = time.time()
        self.resolved_value = resolved_value
        self.notes = notes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "review_id": self.review_id,
            "document_path": self.document_path,
            "template_name": self.template_name,
            "field_name": self.field_name,
            "current_value": self.current_value,
            "expected_value": self.expected_value,
            "confidence": self.confidence,
            "reason": self.reason,
            "error_code": self.error_code,
            "created_at": self.created_at,
            "reviewed": self.reviewed,
            "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at,
            "resolved_value": self.resolved_value,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReviewItem":
        return cls(
            review_id=data.get("review_id", str(uuid.uuid4())[:12]),
            document_path=data["document_path"],
            template_name=data["template_name"],
            field_name=data["field_name"],
            current_value=data.get("current_value"),
            expected_value=data.get("expected_value"),
            confidence=float(data.get("confidence", 0.0)),
            reason=data.get("reason", ""),
            error_code=data.get("error_code"),
            created_at=float(data.get("created_at", time.time())),
            reviewed=bool(data.get("reviewed", False)),
            reviewed_by=data.get("reviewed_by"),
            reviewed_at=data.get("reviewed_at"),
            resolved_value=data.get("resolved_value"),
            notes=data.get("notes", ""),
        )


@dataclass
class ReviewQueue:
    items: List[ReviewItem] = field(default_factory=list)

    def add(self, item: ReviewItem) -> None:
        self.items.append(item)

    def add_item(
        self,
        document_path: str,
        template_name: str,
        field_name: str,
        current_value: Optional[str],
        confidence: float = 0.0,
        reason: str = "",
        error_code: Optional[str] = None,
    ) -> ReviewItem:
        item = ReviewItem(
            document_path=document_path,
            template_name=template_name,
            field_name=field_name,
            current_value=current_value,
            confidence=confidence,
            reason=reason,
            error_code=error_code,
        )
        self.items.append(item)
        return item

    def get_pending(self) -> List[ReviewItem]:
        return [item for item in self.items if not item.reviewed]

    def get_reviewed(self) -> List[ReviewItem]:
        return [item for item in self.items if item.reviewed]

    def get_by_document(self, document_path: str) -> List[ReviewItem]:
        return [item for item in self.items if item.document_path == document_path]

    def get_by_field(self, field_name: str) -> List[ReviewItem]:
        return [item for item in self.items if item.field_name == field_name]

    def mark_reviewed(self, review_id: str, resolved_value: str, reviewer: str = "system", notes: str = "") -> bool:
        for item in self.items:
            if item.review_id == review_id:
                item.mark_reviewed(resolved_value, reviewer, notes)
                return True
        return False

    def clear_reviewed(self) -> int:
        original_count = len(self.items)
        self.items = self.get_pending()
        return original_count - len(self.items)

    def clear_all(self) -> None:
        self.items.clear()

    @property
    def pending_count(self) -> int:
        return len(self.get_pending())

    @property
    def reviewed_count(self) -> int:
        return len(self.get_reviewed())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pending_count": self.pending_count,
            "reviewed_count": self.reviewed_count,
            "items": [item.to_dict() for item in self.items],
        }

    def to_list(self) -> List[Dict[str, Any]]:
        return [item.to_dict() for item in self.items]
