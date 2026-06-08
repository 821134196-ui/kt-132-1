import os
import json
import glob
from typing import List, Optional, Dict, Any
from template_manager.models import TemplateDefinition


class TemplateManager:
    def __init__(self, templates_dir: str):
        self.templates_dir = templates_dir
        os.makedirs(self.templates_dir, exist_ok=True)
        self._cache: Dict[str, TemplateDefinition] = {}

    def _template_path(self, template_id_or_name: str) -> Optional[str]:
        pattern = os.path.join(self.templates_dir, "*.json")
        for fp in glob.glob(pattern):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("template_id") == template_id_or_name or data.get("name") == template_id_or_name:
                    return fp
            except (json.JSONDecodeError, IOError):
                continue
        return None

    def save(self, template: TemplateDefinition, overwrite: bool = True) -> str:
        existing_path = self._template_path(template.template_id)
        if existing_path and not overwrite:
            raise FileExistsError(f"Template '{template.template_id}' already exists")

        filepath = os.path.join(self.templates_dir, f"{template.name}_{template.template_id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(template.to_json())

        self._cache[template.template_id] = template
        return filepath

    def load(self, template_id_or_name: str) -> Optional[TemplateDefinition]:
        if template_id_or_name in self._cache:
            return self._cache[template_id_or_name]

        filepath = self._template_path(template_id_or_name)
        if filepath is None:
            return None

        with open(filepath, "r", encoding="utf-8") as f:
            template = TemplateDefinition.from_json(f.read())

        self._cache[template.template_id] = template
        return template

    def delete(self, template_id_or_name: str) -> bool:
        filepath = self._template_path(template_id_or_name)
        if filepath is None:
            return False

        os.remove(filepath)

        for tid in list(self._cache.keys()):
            t = self._cache[tid]
            if t.template_id == template_id_or_name or t.name == template_id_or_name:
                del self._cache[tid]
                break
        return True

    def list_templates(self) -> List[Dict[str, Any]]:
        result = []
        pattern = os.path.join(self.templates_dir, "*.json")
        for fp in sorted(glob.glob(pattern)):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                result.append({
                    "template_id": data.get("template_id"),
                    "name": data.get("name"),
                    "description": data.get("description", ""),
                    "version": data.get("version", "1.0"),
                    "field_count": len(data.get("fields", [])),
                    "filepath": fp,
                    "updated_at": data.get("updated_at"),
                })
            except (json.JSONDecodeError, IOError):
                continue
        return result

    def exists(self, template_id_or_name: str) -> bool:
        return self._template_path(template_id_or_name) is not None

    def list_all(self) -> List[TemplateDefinition]:
        templates = []
        pattern = os.path.join(self.templates_dir, "*.json")
        for fp in glob.glob(pattern):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    templates.append(TemplateDefinition.from_json(f.read()))
            except (json.JSONDecodeError, IOError):
                continue
        return templates

    def clear_cache(self) -> None:
        self._cache.clear()
