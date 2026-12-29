import ast
import json
from collections import Counter
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import pytest

from habitus.foundation.validation import TYPE_PREDICATES

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC = REPOSITORY_ROOT / "habitus"
ARCHITECTURE_DIR = Path(__file__).resolve().parent
BOUNDARY_REGISTRY = ARCHITECTURE_DIR / "boundary_modules.txt"
SHAPE_BASELINE = ARCHITECTURE_DIR / "baselines" / "code_shape.json"
TYPE_CHECK_BASELINE = ARCHITECTURE_DIR / "baselines" / "runtime_type_checks.json"
EXCLUDED_PATH_PARTS = frozenset({"__pycache__", "node_modules"})
SHAPE_LIMITS = {"functions": 60, "classes": 250, "files": 600}
SHAPE_NOUNS = {"functions": "函数", "classes": "类", "files": "文件"}


def source_files() -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in SRC.rglob("*.py")
            if not EXCLUDED_PATH_PARTS.intersection(path.relative_to(REPOSITORY_ROOT).parts)
        )
    )


def _identity(path: Path) -> str:
    return path.relative_to(REPOSITORY_ROOT).as_posix()


@cache
def _parse(path: Path) -> tuple[str, ast.Module]:
    text = path.read_text(encoding="utf-8")
    return text, ast.parse(text, filename=str(path))


def _definitions(node: ast.AST, prefix: str) -> Iterator[tuple[str, str, int]]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            qualified = f"{prefix}.{child.name}" if prefix else child.name
            group = "classes" if isinstance(child, ast.ClassDef) else "functions"
            assert child.end_lineno is not None
            yield group, qualified, child.end_lineno - child.lineno + 1
            yield from _definitions(child, qualified)
        else:
            yield from _definitions(child, prefix)


@cache
def measured_shapes() -> dict[str, list[tuple[str, int]]]:
    shapes: dict[str, list[tuple[str, int]]] = {"functions": [], "classes": [], "files": []}
    for path in source_files():
        text, tree = _parse(path)
        file_identity = _identity(path)
        shapes["files"].append((file_identity, len(text.splitlines())))
        for group, qualified, length in _definitions(tree, ""):
            shapes[group].append((f"{file_identity}::{qualified}", length))
    return shapes


def _check_names(tree: ast.AST) -> frozenset[str]:
    aliases = {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "habitus.foundation.validation"
        for alias in node.names
        if alias.name in TYPE_PREDICATES and alias.asname
    }
    return frozenset({"isinstance", *TYPE_PREDICATES, *aliases})


def _is_isinstance_call(node: ast.AST, names: frozenset[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    function = node.func
    return (isinstance(function, ast.Name) and function.id in names) or (
        isinstance(function, ast.Attribute) and function.attr in names
    )


def count_type_checks(tree: ast.AST) -> int:
    names = _check_names(tree)
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and len(node.body) == 1
        and isinstance(node.body[0], ast.Raise)
        and any(_is_isinstance_call(part, names) for part in ast.walk(node.test))
    )


def boundary_entries() -> list[str]:
    return [
        line.strip()
        for line in BOUNDARY_REGISTRY.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def measured_internal_type_checks() -> dict[str, int]:
    boundary = {f"habitus/{entry}" for entry in boundary_entries()}
    counts: dict[str, int] = {}
    for path in source_files():
        identity = _identity(path)
        if identity in boundary:
            continue
        count = count_type_checks(_parse(path)[1])
        if count:
            counts[identity] = count
    return counts


def _load(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.relative_to(REPOSITORY_ROOT)} 顶层必须是 JSON 对象"
    return data


def _line(identity: str, value: int) -> str:
    return f"{json.dumps(identity, ensure_ascii=False)}: {value}"


def compare_with_baseline(
    current: dict[str, int],
    baseline: dict[str, int],
    *,
    limit: int,
    noun: str,
    unit: str,
    baseline_name: str,
    exists: set[str],
    new_label: str,
    new_advice: str,
    cleared: str,
) -> list[str]:
    violations: list[str] = []
    for identity, value in current.items():
        if identity not in baseline:
            violations.append(f"{identity}: {new_label}，当前 {value} {unit}，上限 {limit}。{new_advice}")
        elif value > baseline[identity]:
            violations.append(
                f"{identity}: {noun}比基线变大，当前 {value} {unit}，基线 {baseline[identity]}，上限 {limit}。"
                f"基线只许减少：把它改回不大于 {baseline[identity]}。"
            )
        elif value < baseline[identity]:
            violations.append(
                f"{identity}: {noun}比基线变小，当前 {value} {unit}，基线 {baseline[identity]}，上限 {limit}。"
                f"把 {baseline_name} 里的 {_line(identity, baseline[identity])} 替换为 {_line(identity, value)}"
            )
    for identity, value in baseline.items():
        if identity in current:
            continue
        if identity in exists:
            violations.append(
                f"{identity}: {cleared}（基线 {value}）。从 {baseline_name} 里删掉这一条：{_line(identity, value)}"
            )
        else:
            violations.append(
                f"{identity}: 基线里的身份已不存在（被删除或改名）。从 {baseline_name} 里删掉这一条：{_line(identity, value)}"
            )
    return sorted(violations)


def _int_mapping(data: object, where: str) -> dict[str, int]:
    assert isinstance(data, dict), f"{where} 必须是 JSON 对象"
    assert all(isinstance(key, str) and type(value) is int for key, value in data.items()), (
        f"{where} 的每一项必须是 身份 → 整数"
    )
    return dict(data)


@pytest.mark.parametrize("group", ("functions", "classes", "files"))
def test_code_shape_never_grows_beyond_the_baseline(group: str) -> None:
    baseline_file = _load(SHAPE_BASELINE)
    assert set(baseline_file) == set(SHAPE_LIMITS), "code_shape.json 顶层必须正好是 functions/classes/files 三组"
    baseline = _int_mapping(baseline_file[group], f"code_shape.json 的 {group}")
    limit = SHAPE_LIMITS[group]
    measured = measured_shapes()[group]

    duplicated = Counter(identity for identity, _ in measured)
    ambiguous = sorted(
        {
            f"{identity}: 超标{SHAPE_NOUNS[group]}的身份重复 {duplicated[identity]} 次，基线无法区分，先改名使其唯一"
            for identity, length in measured
            if length > limit and duplicated[identity] > 1
        }
    )
    assert ambiguous == [], "\n".join(ambiguous)

    current = {identity: length for identity, length in measured if length > limit}
    violations = compare_with_baseline(
        current,
        baseline,
        limit=limit,
        noun=SHAPE_NOUNS[group],
        unit="行",
        baseline_name=f"tests/architecture/baselines/code_shape.json 的 {group} 组",
        exists={identity for identity, _ in measured},
        new_label=f"新增超标{SHAPE_NOUNS[group]}",
        new_advice=f"拆到 {limit} 行以内；基线只记录存量，不接受新增条目。",
        cleared=f"已降到上限 {limit} 行以内",
    )
    assert violations == [], "\n".join(violations)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("if not isinstance(x, int):\n    raise TypeError", 1),
        ("if not is_int(x) or x < 0:\n    raise ValueError", 1),
        ("if not validation.is_nonblank_str(x):\n    raise ValueError", 1),
        ("if x < 0:\n    raise ValueError", 0),
        ("if not is_int(x):\n    x = 0", 0),
        ("from habitus.foundation.validation import is_int as check\nif not check(x):\n    raise ValueError", 1),
    ],
)
def test_type_predicates_count_like_isinstance(source: str, expected: int) -> None:
    assert count_type_checks(ast.parse(source)) == expected


def test_every_validation_predicate_is_counted_by_the_gate() -> None:
    _, tree = _parse(SRC / "foundation" / "validation.py")
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("is_")}
    assert defined == set(TYPE_PREDICATES)


def test_internal_modules_do_not_add_runtime_type_checks() -> None:
    baseline = _int_mapping(_load(TYPE_CHECK_BASELINE), "runtime_type_checks.json")
    current = measured_internal_type_checks()
    violations = compare_with_baseline(
        current,
        baseline,
        limit=0,
        noun="内部模块的类型检查",
        unit="条",
        baseline_name="tests/architecture/baselines/runtime_type_checks.json",
        exists={_identity(path) for path in source_files()},
        new_label="内部模块新增类型检查",
        new_advice=(
            "内部模块不许新增运行时类型检查：类型在边界解码时校验；"
            "若该模块确实直接接收外部数据，登记进 boundary_modules.txt 并在提交说明里写清。基线不接受新增或调大。"
        ),
        cleared="当前没有计入内部模块的类型检查（已删光或已登记为边界模块）",
    )
    assert violations == [], "\n".join(violations)


def test_boundary_registry_lists_only_existing_unique_modules() -> None:
    entries = boundary_entries()
    missing = sorted(
        f"{entry}: 登记的边界模块不存在（habitus/{entry}），从 boundary_modules.txt 删掉"
        for entry in entries
        if not (SRC / entry).is_file()
    )
    duplicated = sorted(f"{entry}: 重复登记 {count} 次" for entry, count in Counter(entries).items() if count > 1)
    assert missing + duplicated == [], "\n".join(missing + duplicated)


def canonical_json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


@pytest.mark.parametrize("baseline", (SHAPE_BASELINE, TYPE_CHECK_BASELINE), ids=lambda path: path.name)
def test_baselines_keep_the_canonical_one_entry_per_line_format(baseline: Path) -> None:
    text = baseline.read_text(encoding="utf-8")
    expected = canonical_json(json.loads(text))
    assert text == expected, (
        f"{baseline.relative_to(REPOSITORY_ROOT)} 不是规范格式（键排序、两格缩进、每条一行、末尾一个换行）。"
        f"把整个文件替换为：\n{expected}"
    )
