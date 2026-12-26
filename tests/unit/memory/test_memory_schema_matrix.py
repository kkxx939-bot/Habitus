"""四类长期记忆 Schema 声明、字段、路径、渲染和注册表完整性矩阵。"""

from __future__ import annotations

from dataclasses import replace

import pytest

import habitus.memory.schema.registry as registry_module
from habitus.memory.model import MemoryAddress, MemoryKind
from habitus.memory.schema import (
    MemoryFieldRole,
    MemoryFieldSchema,
    MemoryFieldType,
    MemoryMergeStrategy,
    MemorySchemaError,
    MemorySchemaRegistry,
    MemoryTypeSchema,
)
from habitus.memory.schema.model import _template_fields
from tests.helpers import memory_fields

REGISTRY = MemorySchemaRegistry.load_default()
SCHEMAS = tuple(REGISTRY.all())
FIELDS = tuple((schema.kind, field) for schema in SCHEMAS for field in schema.fields)


def _field(**overrides: object) -> MemoryFieldSchema:
    values: dict[str, object] = {
        "name": "content",
        "field_type": MemoryFieldType.STRING,
        "role": MemoryFieldRole.CONTENT,
        "required": True,
        "merge_strategy": MemoryMergeStrategy.PATCH,
        "description": "字段说明",
    }
    values.update(overrides)
    return MemoryFieldSchema(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["a", "content", "tool_name", "field_1", "a1_b2"])
def test_field_schema_accepts_lowercase_snake_case_name(name: str) -> None:
    assert _field(name=name).name == name


@pytest.mark.parametrize("name", ["", "A", "Content", "1field", "_field", "field-name", "field name", "字段", None, 1])
def test_field_schema_rejects_non_snake_case_name(name: object) -> None:
    with pytest.raises((MemorySchemaError, TypeError)):
        _field(name=name)


@pytest.mark.parametrize("field_type", list(MemoryFieldType) + [item.value for item in MemoryFieldType])
def test_field_schema_normalizes_declared_field_types(field_type: object) -> None:
    assert isinstance(_field(field_type=field_type).field_type, MemoryFieldType)


@pytest.mark.parametrize("field_type", ["array", "object", "datetime", "", None, 1])
def test_field_schema_rejects_unknown_field_type(field_type: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        _field(field_type=field_type)


@pytest.mark.parametrize("role", list(MemoryFieldRole) + [item.value for item in MemoryFieldRole])
def test_field_schema_normalizes_declared_roles(role: object) -> None:
    overrides: dict[str, object] = {"role": role}
    if role in {MemoryFieldRole.ADDRESS, "address"}:
        overrides["merge_strategy"] = MemoryMergeStrategy.IMMUTABLE
    assert isinstance(_field(**overrides).role, MemoryFieldRole)


@pytest.mark.parametrize("role", ["identity", "", None, 1])
def test_field_schema_rejects_unknown_role(role: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        _field(role=role)


@pytest.mark.parametrize("strategy", list(MemoryMergeStrategy) + [item.value for item in MemoryMergeStrategy])
def test_field_schema_normalizes_merge_strategies(strategy: object) -> None:
    assert isinstance(_field(merge_strategy=strategy).merge_strategy, MemoryMergeStrategy)


@pytest.mark.parametrize("strategy", ["append", "delete", "search_replace", "", None, 1])
def test_field_schema_rejects_unknown_merge_strategy(strategy: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        _field(merge_strategy=strategy)


@pytest.mark.parametrize("required", [True, False])
def test_field_schema_requires_explicit_boolean_required(required: bool) -> None:
    assert _field(required=required).required is required


@pytest.mark.parametrize("description", ["说明", " description ", "multi\nline"])
def test_field_schema_accepts_non_empty_description(description: str) -> None:
    assert _field(description=description).description == description


@pytest.mark.parametrize("description", ["", " ", "\n"])
def test_field_schema_rejects_empty_or_non_text_description(description: str) -> None:
    with pytest.raises(MemorySchemaError):
        _field(description=description)


@pytest.mark.parametrize(
    ("required", "strategy"),
    [
        (False, MemoryMergeStrategy.IMMUTABLE),
        (True, MemoryMergeStrategy.PATCH),
        (True, MemoryMergeStrategy.REPLACE),
        (False, MemoryMergeStrategy.PATCH),
    ],
)
def test_address_fields_must_be_required_and_immutable(required: bool, strategy: MemoryMergeStrategy) -> None:
    with pytest.raises(MemorySchemaError, match="required and immutable"):
        _field(role=MemoryFieldRole.ADDRESS, required=required, merge_strategy=strategy)


def test_default_schemas_follow_confirmed_tree() -> None:
    expected = {
        MemoryKind.PROFILE: "profile.md",
        MemoryKind.PREFERENCE: "preferences/{topic}.md",
        MemoryKind.ENTITY: "entities/{category}/{name}.md",
        MemoryKind.TOOL: "tools/{tool_name}.md",
    }
    assert {schema.kind: schema.path_template for schema in SCHEMAS} == expected


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda item: item.kind.value)
def test_default_schema_address_fields_exactly_match_path_placeholders(schema: MemoryTypeSchema) -> None:
    address_names = {field.name for field in schema.address_fields}
    assert address_names == set(_template_fields(schema.path_template, "memory path template"))
    assert all(
        field.required and field.merge_strategy is MemoryMergeStrategy.IMMUTABLE for field in schema.address_fields
    )


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda item: item.kind.value)
def test_default_schema_content_fields_all_appear_in_markdown(schema: MemoryTypeSchema) -> None:
    assert schema.content_fields
    assert all("{" + field.name + "}" in schema.markdown_template for field in schema.content_fields)


@pytest.mark.parametrize("kind", tuple(MemoryKind))
@pytest.mark.parametrize(
    "forbidden", ["uri", "revision", "created_at", "updated_at", "owner", "tag", "confidence", "evidence", "page_id"]
)
def test_every_memory_payload_rejects_system_or_unknown_fields(kind: MemoryKind, forbidden: str) -> None:
    with pytest.raises(MemorySchemaError, match="unknown"):
        REGISTRY.validate(kind, {**memory_fields(kind), forbidden: "forbidden"})


@pytest.mark.parametrize("kind", tuple(MemoryKind))
def test_every_memory_payload_rejects_non_mapping_root(kind: MemoryKind) -> None:
    for value in (None, [], "payload", 1):
        with pytest.raises(MemorySchemaError, match="object"):
            REGISTRY.validate(kind, value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kind", "field"),
    [(schema.kind, field.name) for schema in SCHEMAS for field in schema.fields if field.required],
)
def test_every_required_memory_field_is_enforced(kind: MemoryKind, field: str) -> None:
    payload = memory_fields(kind)
    payload.pop(field)
    with pytest.raises(MemorySchemaError, match=field):
        REGISTRY.validate(kind, payload)


@pytest.mark.parametrize(
    ("kind", "field"),
    [(schema.kind, field.name) for schema in SCHEMAS for field in schema.fields if field.required],
)
def test_every_required_memory_field_rejects_null(kind: MemoryKind, field: str) -> None:
    with pytest.raises(MemorySchemaError, match=field):
        REGISTRY.validate(kind, {**memory_fields(kind), field: None})


STRING_FIELDS = tuple(
    (kind, field.name, field.required) for kind, field in FIELDS if field.field_type is MemoryFieldType.STRING
)


@pytest.mark.parametrize(("kind", "field", "required"), STRING_FIELDS)
@pytest.mark.parametrize("invalid", [1, True, [], {}])
def test_every_string_memory_field_rejects_non_string_value(
    kind: MemoryKind,
    field: str,
    required: bool,
    invalid: object,
) -> None:
    payload = {**memory_fields(kind), field: invalid}
    with pytest.raises(MemorySchemaError, match="string"):
        REGISTRY.validate(kind, payload)


@pytest.mark.parametrize(("kind", "field", "required"), STRING_FIELDS)
def test_required_string_fields_reject_whitespace_but_optional_string_fields_may_be_empty(
    kind: MemoryKind,
    field: str,
    required: bool,
) -> None:
    payload = {**memory_fields(kind), field: " "}
    schema = REGISTRY.get(kind)
    remaining_non_empty = sum(
        1
        for content_field in schema.content_fields
        if content_field.name != field
        and content_field.name in payload
        and schema._is_non_empty(payload[content_field.name])
    )
    if (
        required
        or schema.field_map[field].role is MemoryFieldRole.METADATA
        or remaining_non_empty < schema.min_non_empty_content_fields
    ):
        with pytest.raises(MemorySchemaError):
            REGISTRY.validate(kind, payload)
    else:
        assert REGISTRY.validate(kind, payload)[field] == " "


@pytest.mark.parametrize("kind", (MemoryKind.PREFERENCE, MemoryKind.ENTITY))
@pytest.mark.parametrize("valid_scope", ("global", "workspace:/Users/alice/code/repo"))
def test_scope_metadata_accepts_global_and_canonical_workspace(kind: MemoryKind, valid_scope: str) -> None:
    payload = {**memory_fields(kind), "scope": valid_scope}
    assert REGISTRY.validate(kind, payload)["scope"] == valid_scope


@pytest.mark.parametrize("kind", (MemoryKind.PREFERENCE, MemoryKind.ENTITY))
@pytest.mark.parametrize(
    "invalid_scope", ("", " ", "workspace:", "workspace:relative/path", "workspace:/a\tb", "other")
)
def test_scope_metadata_rejects_malformed_scope_values(kind: MemoryKind, invalid_scope: str) -> None:
    payload = {**memory_fields(kind), "scope": invalid_scope}
    with pytest.raises(MemorySchemaError, match="scope"):
        REGISTRY.validate(kind, payload)


@pytest.mark.parametrize(
    "field", ["purpose", "when_to_use", "invocation", "constraints", "failure_recovery", "verification"]
)
def test_tool_accepts_each_knowledge_field_independently(field: str) -> None:
    payload = {"tool_name": "workspace.inspect", field: "稳定知识"}
    assert REGISTRY.validate(MemoryKind.TOOL, payload)[field] == "稳定知识"


@pytest.mark.parametrize(
    "payload",
    [
        {"tool_name": "workspace.inspect"},
        {"tool_name": "workspace.inspect", "purpose": ""},
        {"tool_name": "workspace.inspect", "purpose": " ", "verification": None},
    ],
)
def test_tool_requires_at_least_one_non_empty_knowledge_field(payload: dict[str, object]) -> None:
    with pytest.raises(MemorySchemaError, match="non-empty content"):
        REGISTRY.validate(MemoryKind.TOOL, payload)


@pytest.mark.parametrize("kind", tuple(MemoryKind))
def test_every_memory_kind_builds_exact_confirmed_address(kind: MemoryKind) -> None:
    payload = memory_fields(kind)
    actual = REGISTRY.address_for(kind, payload)
    if kind is MemoryKind.PROFILE:
        expected = MemoryAddress.profile()
    elif kind is MemoryKind.PREFERENCE:
        expected = MemoryAddress.preference(str(payload["topic"]))
    elif kind is MemoryKind.ENTITY:
        expected = MemoryAddress.entity(str(payload["category"]), str(payload["name"]))
    else:
        expected = MemoryAddress.tool(str(payload["tool_name"]))
    assert actual == expected


@pytest.mark.parametrize("kind", tuple(MemoryKind))
def test_every_memory_kind_renders_all_present_fields_and_no_system_metadata(kind: MemoryKind) -> None:
    payload = memory_fields(kind)
    markdown = REGISTRY.render_markdown(kind, payload)
    assert markdown.endswith("\n")
    for value in payload.values():
        assert str(value) in markdown
    for forbidden in ("revision", "created_at", "updated_at", "HABITUS_FIELDS"):
        assert forbidden not in markdown


@pytest.mark.parametrize(
    ("kind", "optional_field", "section"),
    [
        (MemoryKind.ENTITY, "details", "## Details"),
        (MemoryKind.TOOL, "purpose", "## Purpose"),
        (MemoryKind.TOOL, "failure_recovery", "## Failure and Recovery"),
    ],
)
def test_omit_empty_sections_removes_absent_optional_semantics(
    kind: MemoryKind,
    optional_field: str,
    section: str,
) -> None:
    payload = memory_fields(kind)
    payload.pop(optional_field, None)
    if kind is MemoryKind.TOOL:
        payload["verification"] = "验证方式"
    markdown = REGISTRY.render_markdown(kind, payload)
    assert section not in markdown


@pytest.mark.parametrize("kind", tuple(MemoryKind))
def test_registry_get_accepts_enum_or_exact_string(kind: MemoryKind) -> None:
    assert REGISTRY.get(kind) is REGISTRY.get(kind.value)


@pytest.mark.parametrize("kind", ["topic", "skill", "", None, 1])
def test_registry_rejects_unknown_memory_kind(kind: object) -> None:
    with pytest.raises(MemorySchemaError, match="unknown"):
        REGISTRY.get(kind)  # type: ignore[arg-type]


def test_registry_rejects_duplicate_or_incomplete_schema_set() -> None:
    with pytest.raises(MemorySchemaError, match="duplicate"):
        MemorySchemaRegistry((*SCHEMAS, SCHEMAS[0]))
    with pytest.raises(MemorySchemaError, match="incomplete"):
        MemorySchemaRegistry(SCHEMAS[:-1])


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda item: item.kind.value)
def test_type_schema_rejects_path_different_from_confirmed_tree(schema: MemoryTypeSchema) -> None:
    with pytest.raises(MemorySchemaError, match="confirmed memory tree"):
        replace(schema, path_template="other/{name}.md")


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda item: item.kind.value)
@pytest.mark.parametrize("description", ["", " "])
def test_type_schema_rejects_empty_or_non_text_description(schema: MemoryTypeSchema, description: str) -> None:
    with pytest.raises(MemorySchemaError):
        replace(schema, description=description)


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda item: item.kind.value)
@pytest.mark.parametrize("markdown", [""])
def test_type_schema_rejects_empty_or_non_text_markdown(schema: MemoryTypeSchema, markdown: str) -> None:
    with pytest.raises(MemorySchemaError):
        replace(schema, markdown_template=markdown)


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda item: item.kind.value)
def test_type_schema_rejects_duplicate_fields(schema: MemoryTypeSchema) -> None:
    with pytest.raises(MemorySchemaError, match="unique"):
        replace(schema, fields=(*schema.fields, schema.fields[0]))


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda item: item.kind.value)
def test_type_schema_requires_at_least_one_content_field(schema: MemoryTypeSchema) -> None:
    address_only = tuple(field for field in schema.fields if field.role is MemoryFieldRole.ADDRESS)
    with pytest.raises(MemorySchemaError, match="content field"):
        replace(schema, fields=address_only)


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda item: item.kind.value)
def test_type_schema_rejects_minimum_above_declared_content_count(schema: MemoryTypeSchema) -> None:
    with pytest.raises(MemorySchemaError, match="exceeds"):
        replace(schema, min_non_empty_content_fields=len(schema.content_fields) + 1)


@pytest.mark.parametrize("minimum", [-1])
def test_type_schema_rejects_invalid_min_non_empty_content_fields(minimum: int) -> None:
    with pytest.raises(MemorySchemaError):
        replace(REGISTRY.get(MemoryKind.TOOL), min_non_empty_content_fields=minimum)


@pytest.mark.parametrize(
    "template",
    [
        "preferences/{unknown}.md",
        "preferences/{topic!r}.md",
        "preferences/{topic:>10}.md",
        "preferences/{Topic}.md",
        "preferences/{topic.md",
    ],
)
def test_type_schema_rejects_invalid_path_template_placeholders(template: str) -> None:
    schema = REGISTRY.get(MemoryKind.PREFERENCE)
    with pytest.raises(MemorySchemaError):
        replace(schema, path_template=template)


@pytest.mark.parametrize(
    "template",
    [
        "# Topic\n\n{unknown}\n",
        "# Topic\n\n{content!r}\n",
        "# Topic\n\n{content:>10}\n",
        "# Topic\n\n{Content}\n",
        "# Topic\n\n{content\n",
    ],
)
def test_type_schema_rejects_invalid_markdown_template_placeholders(template: str) -> None:
    schema = REGISTRY.get(MemoryKind.PREFERENCE)
    with pytest.raises(MemorySchemaError):
        replace(schema, markdown_template=template)


@pytest.mark.parametrize(
    "source",
    [
        "not: [valid",
        "- list-root",
        "scalar",
        "{}",
        "memory_type: profile\nunknown: true",
    ],
)
def test_schema_loader_rejects_invalid_yaml_root_missing_or_unknown_fields(source: str) -> None:
    with pytest.raises((MemorySchemaError, ValueError)):
        registry_module._load_schema(source, "invalid.yaml")


def test_schema_loader_rejects_non_list_fields_and_invalid_field_shape() -> None:
    base = """
memory_type: profile
description: description
path_template: profile.md
markdown_template: "{content}"
overview_line:
  fields: [content]
  max_chars: 160
"""
    with pytest.raises(MemorySchemaError, match="fields must be a list"):
        registry_module._load_schema(base + "fields: {}\n", "invalid.yaml")
    with pytest.raises(MemorySchemaError):
        registry_module._load_schema(base + "fields:\n  - scalar\n", "invalid.yaml")


def test_schema_loader_rejects_unknown_or_missing_field_keys() -> None:
    valid_field = """
memory_type: profile
description: description
path_template: profile.md
markdown_template: "{content}"
overview_line:
  fields: [content]
  max_chars: 160
fields:
  - name: content
    type: string
    role: content
    required: true
    merge: patch
    description: description
"""
    assert registry_module._load_schema(valid_field, "profile.yaml").kind is MemoryKind.PROFILE
    with pytest.raises(MemorySchemaError, match="unknown"):
        registry_module._load_schema(
            valid_field.replace(
                "    description: description\n",
                "    description: description\n    unknown: true\n",
            ),
            "profile.yaml",
        )
    with pytest.raises(MemorySchemaError, match="missing"):
        registry_module._load_schema(valid_field.replace("    merge: patch\n", ""), "profile.yaml")


_OVERVIEW_SCHEMA_SOURCE = """
memory_type: profile
description: description
path_template: profile.md
markdown_template: "{content}"
OVERVIEW
fields:
  - name: content
    type: string
    role: content
    required: true
    merge: patch
    description: description
"""


@pytest.mark.parametrize(
    ("overview", "message"),
    [
        ("", "missing fields: \\['overview_line'\\]"),
        ("overview_line: content", "overview_line"),
        ("overview_line:\n  fields: [content]", "must declare fields and max_chars"),
        ("overview_line:\n  fields: [content]\n  max_chars: 160\n  extra: 1", "unsupported keys"),
        ("overview_line:\n  fields: content\n  max_chars: 160", "must be a list of field names"),
        ("overview_line:\n  fields: []\n  max_chars: 160", "non-empty list"),
        ("overview_line:\n  fields: [missing]\n  max_chars: 160", "declared string content fields"),
        ("overview_line:\n  fields: [content]\n  max_chars: 15", "between 16 and 2000"),
    ],
)
def test_schema_loader_requires_a_valid_overview_line(overview: str, message: str) -> None:
    """四份 Schema 都必须声明目录概览里每张卡片取哪些字段作说明、最多多少字。"""

    valid = _OVERVIEW_SCHEMA_SOURCE.replace("OVERVIEW", "overview_line:\n  fields: [content]\n  max_chars: 160")
    assert registry_module._load_schema(valid, "profile.yaml").overview_fields == ("content",)
    with pytest.raises(MemorySchemaError, match=message):
        registry_module._load_schema(_OVERVIEW_SCHEMA_SOURCE.replace("OVERVIEW", overview), "profile.yaml")


def test_overview_line_takes_first_non_empty_field_as_one_bounded_line() -> None:
    tool = registry_module.MemorySchemaRegistry.load_default().get(MemoryKind.TOOL)
    assert tool.overview_line({"tool_name": "x", "purpose": "", "when_to_use": "- 需要时\n- 再说"}) == "需要时 再说"
    long = tool.overview_line({"tool_name": "x", "purpose": "长" * 500})
    assert len(long) == tool.overview_max_chars and long.endswith("…")
    assert tool.overview_line({"tool_name": "x"}) == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("- 👨‍💻 全栈工程师", "👨 💻 全栈工程师"),
        ("\ufeff# 标题\n- 偏好\u200b简洁\x00输出\x07\x1b", "偏好 简洁 输出"),
        ("第一行\t制表符\r\n* 第二行\u200d复合", "第一行 制表符 第二行 复合"),
    ],
)
def test_overview_line_strips_non_printable_characters_and_control_codes(raw: str, expected: str) -> None:
    profile = registry_module.MemorySchemaRegistry.load_default().get(MemoryKind.PROFILE)
    line = profile.overview_line({"content": raw})
    assert line == expected
    assert all(ch.isprintable() for ch in line)


def test_overview_line_skips_fields_with_only_non_printable_characters_or_headings() -> None:
    tool = registry_module.MemorySchemaRegistry.load_default().get(MemoryKind.TOOL)
    line = tool.overview_line(
        {
            "tool_name": "x",
            "purpose": "\ufeff# 仅标题\n\u200b\u200d\x00\x07",
            "when_to_use": "- 👨‍💻 需要\u200b排查时",
        }
    )
    assert line == "👨 💻 需要 排查时"
    assert all(ch.isprintable() for ch in line)


@pytest.mark.parametrize("bad", ['"true"', "1", "null", "[true]"])
def test_schema_loader_rejects_non_boolean_required_flag_before_building_the_field(bad: str) -> None:
    """YAML 里 ``required`` 类型错时在字段解码器就被拒（W16：类型检查在边界）。"""

    source = """
memory_type: profile
description: description
path_template: profile.md
markdown_template: "{content}"
overview_line:
  fields: [content]
  max_chars: 160
fields:
  - name: content
    type: string
    role: content
    required: REQUIRED
    merge: patch
    description: description
""".replace("REQUIRED", bad)
    with pytest.raises(MemorySchemaError, match="memory schema field required must be boolean"):
        registry_module._load_schema(source, "profile.yaml")


_TYPED_SCHEMA_SOURCE = """
memory_type: profile
description: TYPE_DESCRIPTION
path_template: profile.md
markdown_template: MARKDOWN
overview_line:
  fields: [content]
  max_chars: 160
min_non_empty_content_fields: MINIMUM
omit_empty_sections: OMIT
fields:
  - name: content
    type: string
    role: content
    required: true
    merge: patch
    description: FIELD_DESCRIPTION
"""
_TYPED_SCHEMA_DEFAULTS = {
    "TYPE_DESCRIPTION": "description",
    "MARKDOWN": '"{content}"',
    "MINIMUM": "0",
    "OMIT": "false",
    "FIELD_DESCRIPTION": "description",
}


def _typed_schema_source(**overrides: str) -> str:
    source = _TYPED_SCHEMA_SOURCE
    for placeholder, value in {**_TYPED_SCHEMA_DEFAULTS, **overrides}.items():
        source = source.replace(placeholder, value)
    return source


@pytest.mark.parametrize(
    ("placeholder", "bad", "message"),
    [
        ("TYPE_DESCRIPTION", "1", "memory type description must be a non-empty string"),
        ("TYPE_DESCRIPTION", "null", "memory type description must be a non-empty string"),
        ("MARKDOWN", "1", "memory markdown template must be a non-empty string"),
        ("MARKDOWN", "null", "memory markdown template must be a non-empty string"),
        ("MINIMUM", "true", "memory min_non_empty_content_fields must be a non-negative integer"),
        ("MINIMUM", "1.0", "memory min_non_empty_content_fields must be a non-negative integer"),
        ("MINIMUM", '"1"', "memory min_non_empty_content_fields must be a non-negative integer"),
        ("MINIMUM", "null", "memory min_non_empty_content_fields must be a non-negative integer"),
        ("OMIT", "0", "memory omit_empty_sections must be boolean"),
        ("OMIT", "1", "memory omit_empty_sections must be boolean"),
        ("OMIT", '"true"', "memory omit_empty_sections must be boolean"),
        ("OMIT", "null", "memory omit_empty_sections must be boolean"),
        ("OMIT", "[]", "memory omit_empty_sections must be boolean"),
        ("FIELD_DESCRIPTION", "1", "memory field description must be a non-empty string"),
        ("FIELD_DESCRIPTION", "null", "memory field description must be a non-empty string"),
    ],
)
def test_schema_loader_rejects_wrongly_typed_scalars_before_building_the_schema(
    placeholder: str, bad: str, message: str
) -> None:
    """Schema YAML 里类型写错的标量在解码器就被拒（W16：构造器不再查类型）。"""

    assert registry_module._load_schema(_typed_schema_source(), "profile.yaml").kind is MemoryKind.PROFILE
    with pytest.raises(MemorySchemaError, match=message):
        registry_module._load_schema(_typed_schema_source(**{placeholder: bad}), "profile.yaml")


@pytest.mark.parametrize("kind", tuple(MemoryKind))
def test_schema_field_maps_and_role_views_are_complete(kind: MemoryKind) -> None:
    schema = REGISTRY.get(kind)
    assert set(schema.field_map) == {field.name for field in schema.fields}
    assert set(schema.address_fields).isdisjoint(schema.content_fields)
    assert set(schema.metadata_fields).isdisjoint(schema.address_fields)
    assert set(schema.metadata_fields).isdisjoint(schema.content_fields)
    assert len(schema.address_fields) + len(schema.content_fields) + len(schema.metadata_fields) == len(schema.fields)


@pytest.mark.parametrize(
    ("value", "rendered"),
    [
        ("text", "text"),
        (1, "1"),
        (1.5, "1.5"),
        (True, "true"),
        (False, "false"),
    ],
)
def test_memory_value_rendering_is_deterministic(value: object, rendered: str) -> None:
    assert MemoryTypeSchema._render_value(value) == rendered


def test_memory_value_rendering_and_non_empty_rules_cover_null_and_whitespace() -> None:
    assert MemoryTypeSchema._render_value(None) == ""
    assert MemoryTypeSchema._is_non_empty(None) is False
    assert MemoryTypeSchema._is_non_empty("") is False
    assert MemoryTypeSchema._is_non_empty(" ") is False
    assert MemoryTypeSchema._is_non_empty(0) is True
    assert MemoryTypeSchema._is_non_empty(False) is True
