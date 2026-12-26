"""声明式长期记忆内容 Schema 模型。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath
from string import Formatter
from typing import Any

from habitus.foundation.text import clean_line
from habitus.foundation.workspace import is_valid_card_scope
from habitus.memory.model import MemoryAddress, MemoryKind, require_new_memory_name

_FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_CANONICAL_PATH_TEMPLATES = {
    MemoryKind.PROFILE: "profile.md",
    MemoryKind.PREFERENCE: "preferences/{topic}.md",
    MemoryKind.ENTITY: "entities/{category}/{name}.md",
    MemoryKind.TOOL: "tools/{tool_name}.md",
}


class MemorySchemaError(ValueError):
    """Schema 声明或内容字段不满足当前记忆树约束。"""


class MemoryFieldType(str, Enum):
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"


class MemoryFieldRole(str, Enum):
    ADDRESS = "address"
    CONTENT = "content"
    METADATA = "metadata"


class MemoryMergeStrategy(str, Enum):
    IMMUTABLE = "immutable"
    PATCH = "patch"
    REPLACE = "replace"


def _template_fields(template: str, label: str) -> frozenset[str]:
    fields: set[str] = set()
    try:
        parsed = Formatter().parse(template)
        for _literal, field_name, format_spec, conversion in parsed:
            if field_name is None:
                continue
            if not _FIELD_NAME.fullmatch(field_name):
                raise MemorySchemaError(f"{label} contains an invalid field placeholder")
            if conversion or format_spec:
                raise MemorySchemaError(f"{label} contains an unsupported field formatter")
            fields.add(field_name)
    except ValueError as exc:
        raise MemorySchemaError(f"{label} is not a valid format template") from exc
    return frozenset(fields)


@dataclass(frozen=True)
class MemoryFieldSchema:
    name: str
    field_type: MemoryFieldType
    role: MemoryFieldRole
    required: bool
    merge_strategy: MemoryMergeStrategy
    description: str

    def __post_init__(self) -> None:
        if not _FIELD_NAME.fullmatch(self.name):
            raise MemorySchemaError("memory schema field name must use lowercase snake_case")
        object.__setattr__(self, "field_type", MemoryFieldType(self.field_type))
        object.__setattr__(self, "role", MemoryFieldRole(self.role))
        object.__setattr__(self, "merge_strategy", MemoryMergeStrategy(self.merge_strategy))
        if not self.description.strip():
            raise MemorySchemaError("memory schema field description must be non-empty")
        if self.role is MemoryFieldRole.ADDRESS and (
            not self.required or self.merge_strategy is not MemoryMergeStrategy.IMMUTABLE
        ):
            raise MemorySchemaError("memory address fields must be required and immutable")


@dataclass(frozen=True)
class MemoryTypeSchema:
    kind: MemoryKind
    description: str
    path_template: str
    markdown_template: str
    fields: tuple[MemoryFieldSchema, ...]
    overview_fields: tuple[str, ...] = ()
    overview_max_chars: int = 160
    min_non_empty_content_fields: int = 0
    omit_empty_sections: bool = False

    def __post_init__(self) -> None:
        kind = MemoryKind(self.kind)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "fields", tuple(self.fields))
        if self.min_non_empty_content_fields < 0:
            raise MemorySchemaError("memory min_non_empty_content_fields must be a non-negative integer")
        if not self.description.strip():
            raise MemorySchemaError("memory type description must be non-empty")
        if self.path_template != _CANONICAL_PATH_TEMPLATES[kind]:
            raise MemorySchemaError(f"{kind.value} schema path does not match the confirmed memory tree")
        path = PurePosixPath(self.path_template)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".md":
            raise MemorySchemaError("memory schema path template is unsafe")
        if not self.markdown_template:
            raise MemorySchemaError("memory markdown template must be non-empty")
        names = [field.name for field in self.fields]
        if len(names) != len(set(names)):
            raise MemorySchemaError("memory schema field names must be unique")
        if not self.fields or not any(field.role is MemoryFieldRole.CONTENT for field in self.fields):
            raise MemorySchemaError("memory schema must declare at least one content field")

        declared = frozenset(names)
        address_fields = frozenset(field.name for field in self.fields if field.role is MemoryFieldRole.ADDRESS)
        metadata_fields = frozenset(field.name for field in self.fields if field.role is MemoryFieldRole.METADATA)
        path_fields = _template_fields(self.path_template, "memory path template")
        markdown_fields = _template_fields(self.markdown_template, "memory markdown template")
        content_fields = frozenset(field.name for field in self.fields if field.role is MemoryFieldRole.CONTENT)
        if self.min_non_empty_content_fields > len(content_fields):
            raise MemorySchemaError("memory min_non_empty_content_fields exceeds the declared content fields")
        if path_fields != address_fields:
            raise MemorySchemaError("memory path placeholders must exactly match address fields")
        if metadata_fields & path_fields or metadata_fields & markdown_fields:
            raise MemorySchemaError("memory metadata fields cannot appear in path or Markdown templates")
        if not markdown_fields <= declared:
            raise MemorySchemaError("memory markdown template references undeclared fields")
        if not content_fields <= markdown_fields:
            raise MemorySchemaError("every content field must appear in the Markdown template")
        object.__setattr__(self, "overview_fields", tuple(self.overview_fields))
        if not self.overview_fields or len(set(self.overview_fields)) != len(self.overview_fields):
            raise MemorySchemaError("memory overview_line fields must be a non-empty list of unique names")
        if not set(self.overview_fields) <= content_fields:
            raise MemorySchemaError("memory overview_line fields must be declared string content fields")
        if any(self.field_map[name].field_type is not MemoryFieldType.STRING for name in self.overview_fields):
            raise MemorySchemaError("memory overview_line fields must be declared string content fields")
        if not 16 <= self.overview_max_chars <= 2_000:
            raise MemorySchemaError("memory overview_line max_chars must be between 16 and 2000")

    @property
    def field_map(self) -> dict[str, MemoryFieldSchema]:
        return {field.name: field for field in self.fields}

    @property
    def address_fields(self) -> tuple[MemoryFieldSchema, ...]:
        return tuple(field for field in self.fields if field.role is MemoryFieldRole.ADDRESS)

    @property
    def content_fields(self) -> tuple[MemoryFieldSchema, ...]:
        return tuple(field for field in self.fields if field.role is MemoryFieldRole.CONTENT)

    @property
    def metadata_fields(self) -> tuple[MemoryFieldSchema, ...]:
        return tuple(field for field in self.fields if field.role is MemoryFieldRole.METADATA)

    def overview_line(self, fields: Mapping[str, Any]) -> str:
        """目录概览里这张卡片的一小段说明：按声明顺序取第一个非空字段，压成一行后截到 ``overview_max_chars``。"""

        for name in self.overview_fields:
            value = fields.get(name)
            if not isinstance(value, str):
                continue
            parts: list[str] = []
            for raw_line in value.splitlines():
                cleaned = clean_line(raw_line)
                if not cleaned or cleaned.startswith("#"):
                    continue
                part = clean_line(cleaned.lstrip("-*"))
                if part:
                    parts.append(part)
            text = clean_line(" ".join(parts))
            if not text:
                continue
            if len(text) <= self.overview_max_chars:
                return text
            return text[: self.overview_max_chars - 1].rstrip() + "…"
        return ""

    def validate_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """严格校验单条记忆字段；不容错转换未知结构或忽略额外字段。"""

        if not isinstance(payload, Mapping):
            raise MemorySchemaError("memory payload must be an object")
        unknown = set(payload) - set(self.field_map)
        if unknown:
            raise MemorySchemaError(f"memory payload contains unknown fields: {sorted(unknown)}")
        normalized: dict[str, Any] = {}
        for field in self.fields:
            if field.name not in payload or payload[field.name] is None:
                if field.required:
                    raise MemorySchemaError(f"memory payload is missing required field: {field.name}")
                continue
            normalized[field.name] = self._validate_value(field, payload[field.name])
        present_content_fields = sum(
            1
            for field in self.content_fields
            if field.name in normalized and self._is_non_empty(normalized[field.name])
        )
        if present_content_fields < self.min_non_empty_content_fields:
            raise MemorySchemaError("memory payload does not contain enough non-empty content fields")
        self._address_from_normalized(normalized)
        return normalized

    def validate_new_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """模型新给出的字段：在 ``validate_payload`` 之上，拼进路径的名字再卡字节上限。

        读回已落盘的文档只走 ``validate_payload``——旧文件名字超长也照常读，上限只拦新写入。
        """

        normalized = self.validate_payload(payload)
        for field in self.address_fields:
            if field.field_type is MemoryFieldType.STRING:
                require_new_memory_name(normalized[field.name], field.name)
        return normalized

    def address_for(self, payload: Mapping[str, Any]) -> MemoryAddress:
        """从通过 Schema 的地址字段构造记忆树地址。"""

        return self._address_from_normalized(self.validate_payload(payload))

    def render_markdown(self, payload: Mapping[str, Any]) -> str:
        """校验字段后按 Schema 生成 Markdown，不写入记忆树。"""

        normalized = self.validate_payload(payload)
        rendered_fields = {field.name: self._render_value(normalized.get(field.name)) for field in self.fields}
        template = self._without_empty_sections(normalized) if self.omit_empty_sections else self.markdown_template
        try:
            rendered = template.format_map(rendered_fields)
            if self.omit_empty_sections:
                return rendered.rstrip() + "\n"
            return rendered
        except (KeyError, ValueError) as exc:  # pragma: no cover - 构造时已验证模板。
            raise MemorySchemaError("memory markdown rendering failed") from exc

    def _without_empty_sections(self, payload: Mapping[str, Any]) -> str:
        """删除全部引用字段为空的二级 Markdown 模板区块。"""

        lines = self.markdown_template.splitlines(keepends=True)
        starts = [index for index, line in enumerate(lines) if line.startswith("## ")]
        if not starts:
            return self.markdown_template
        boundaries = [*starts, len(lines)]
        rendered = lines[: starts[0]]
        for index, start in enumerate(starts):
            block = lines[start : boundaries[index + 1]]
            block_source = "".join(block)
            fields = _template_fields(block_source, "memory Markdown section")
            if fields and not any(self._is_non_empty(payload.get(name)) for name in fields):
                continue
            rendered.extend(block)
        return "".join(rendered)

    def _address_from_normalized(self, payload: Mapping[str, Any]) -> MemoryAddress:
        try:
            if self.kind is MemoryKind.PROFILE:
                return MemoryAddress.profile()
            if self.kind is MemoryKind.PREFERENCE:
                return MemoryAddress.preference(str(payload["topic"]))
            if self.kind is MemoryKind.ENTITY:
                return MemoryAddress.entity(str(payload["category"]), str(payload["name"]))
            return MemoryAddress.tool(str(payload["tool_name"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise MemorySchemaError("memory payload contains an invalid tree address") from exc

    @staticmethod
    def _validate_value(field: MemoryFieldSchema, value: Any) -> Any:
        if field.field_type is MemoryFieldType.STRING:
            if not isinstance(value, str):
                raise MemorySchemaError(f"memory field {field.name} must be a string")
            if field.required and not value.strip():
                raise MemorySchemaError(f"memory field {field.name} must be non-empty")
            if field.name == "scope" and not is_valid_card_scope(value):
                raise MemorySchemaError("memory field scope must be 'global' or canonical 'workspace:<abs_path>'")
            return value
        if field.field_type is MemoryFieldType.INTEGER:
            if isinstance(value, bool) or not isinstance(value, int):
                raise MemorySchemaError(f"memory field {field.name} must be an integer")
            return value
        if field.field_type is MemoryFieldType.NUMBER:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise MemorySchemaError(f"memory field {field.name} must be a number")
            return value
        if not isinstance(value, bool):
            raise MemorySchemaError(f"memory field {field.name} must be a boolean")
        return value

    @staticmethod
    def _render_value(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    @staticmethod
    def _is_non_empty(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        return True


__all__ = [
    "MemoryFieldRole",
    "MemoryFieldSchema",
    "MemoryFieldType",
    "MemoryMergeStrategy",
    "MemorySchemaError",
    "MemoryTypeSchema",
]
