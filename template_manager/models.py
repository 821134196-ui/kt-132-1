from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List, Optional, Dict, Any, Tuple
import uuid
import json
import time


class FieldType(str, Enum):
    TEXT = "text"
    NUMBER = "number"
    DATE = "date"
    CHECKBOX = "checkbox"
    PHONE = "phone"
    EMAIL = "email"


@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int
    page: int = 0

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    @classmethod
    def from_tuple(cls, values: Tuple[int, int, int, int], page: int = 0) -> "BoundingBox":
        return cls(x=values[0], y=values[1], width=values[2], height=values[3], page=page)

    def scale(self, scale_x: float, scale_y: float) -> "BoundingBox":
        return BoundingBox(
            x=int(self.x * scale_x),
            y=int(self.y * scale_y),
            width=int(self.width * scale_x),
            height=int(self.height * scale_y),
            page=self.page,
        )

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoundingBox":
        return cls(
            x=int(data.get("x", 0)),
            y=int(data.get("y", 0)),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            page=int(data.get("page", 0)),
        )


@dataclass
class ValidationRule:
    required: bool = False
    pattern: Optional[str] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    date_format: Optional[str] = None
    custom_rule: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ValidationRule":
        return cls(
            required=bool(data.get("required", False)),
            pattern=data.get("pattern"),
            min_length=data.get("min_length"),
            max_length=data.get("max_length"),
            min_value=data.get("min_value"),
            max_value=data.get("max_value"),
            date_format=data.get("date_format"),
            custom_rule=data.get("custom_rule"),
        )


@dataclass
class FieldDefinition:
    name: str
    field_type: FieldType
    bbox: BoundingBox
    description: str = ""
    validation: ValidationRule = field(default_factory=ValidationRule)
    default_value: Optional[str] = None
    options: List[str] = field(default_factory=list)
    field_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_id": self.field_id,
            "name": self.name,
            "field_type": self.field_type.value,
            "description": self.description,
            "bbox": self.bbox.to_dict(),
            "validation": self.validation.to_dict(),
            "default_value": self.default_value,
            "options": self.options,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FieldDefinition":
        return cls(
            field_id=data.get("field_id", str(uuid.uuid4())[:8]),
            name=data["name"],
            field_type=FieldType(data["field_type"]),
            description=data.get("description", ""),
            bbox=BoundingBox.from_dict(data["bbox"]),
            validation=ValidationRule.from_dict(data.get("validation", {})),
            default_value=data.get("default_value"),
            options=data.get("options", []),
        )


@dataclass
class TemplateDefinition:
    name: str
    fields: List[FieldDefinition] = field(default_factory=list)
    template_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    version: str = "1.0"
    reference_image: Optional[str] = None
    anchor_points: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def add_field(self, field_def: FieldDefinition) -> None:
        for f in self.fields:
            if f.name == field_def.name:
                raise ValueError(f"Field name '{field_def.name}' already exists")
        self.fields.append(field_def)
        self.updated_at = time.time()

    def remove_field(self, field_name: str) -> bool:
        for i, f in enumerate(self.fields):
            if f.name == field_name:
                del self.fields[i]
                self.updated_at = time.time()
                return True
        return False

    def get_field(self, field_name: str) -> Optional[FieldDefinition]:
        for f in self.fields:
            if f.name == field_name:
                return f
        return None

    def get_fields_by_page(self, page: int) -> List[FieldDefinition]:
        return [f for f in self.fields if f.bbox.page == page]

    def field_names(self) -> List[str]:
        return [f.name for f in self.fields]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "template_id": self.template_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "reference_image": self.reference_image,
            "anchor_points": self.anchor_points,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "fields": [f.to_dict() for f in self.fields],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TemplateDefinition":
        return cls(
            template_id=data.get("template_id", str(uuid.uuid4())[:8]),
            name=data["name"],
            description=data.get("description", ""),
            version=data.get("version", "1.0"),
            reference_image=data.get("reference_image"),
            anchor_points=data.get("anchor_points", []),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            fields=[FieldDefinition.from_dict(fd) for fd in data.get("fields", [])],
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "TemplateDefinition":
        return cls.from_dict(json.loads(json_str))
