import ast
import re
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC = REPOSITORY_ROOT / "habitus"
PRODUCTION_ROOTS = (
    "config",
    "runtime",
    "model_client",
    "behavior",
    "scene",
    "series",
    "conditions",
    "temporal",
    "foresight",
    "pre",
    "conversation",
    "memory",
    "infrastructure",
    "foundation",
)
RETIRED_NAMES = (
    "BehaviorSnapshotReader",
    "BehaviorCASConflictError",
    "BehaviorMergeStrategy",
    "append_outcomes",
    "EvidenceSlice",
    "MemoryEditSource",
    "MemoryEditBatch",
    "SessionArchive",
    "ActionPolicy",
    "ContextURI",
    "EvidenceLedger",
    "ClaimLedger",
    "RecordSpec",
    "route_executor",
    "memory://",
    "behavior://",
)
ALLOWED_URI_SCHEMES = frozenset({"habitus", "http", "https", "git+https", "all", "file", "scheme"})
_URI_SCHEME_RE = re.compile(r"(?:(?<=\\b)|(?<![A-Za-z0-9+.-\\]))([A-Za-z][A-Za-z0-9+.-]*)://")


def production_files() -> tuple[Path, ...]:
    return tuple(
        sorted(
            path for root in PRODUCTION_ROOTS for path in (SRC / root).rglob("*.py") if "__pycache__" not in path.parts
        )
    )


def _root(module: str) -> str:
    parts = module.split(".")
    if parts[0] == "habitus" and len(parts) > 1:
        return parts[1]
    return parts[0]


def imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            roots.update(_root(alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(_root(node.module))
    return roots


def imported_modules(path: Path) -> set[str]:
    modules: set[str] = set()
    try:
        package = path.relative_to(SRC).parent.as_posix().replace("/", ".")
    except ValueError:
        package = ""
    base = f"habitus.{package}".rstrip(".") if package else "habitus"
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if not node.level:
                if node.module:
                    modules.add(node.module)
                    resolved = node.module
                else:
                    continue
            else:
                parts = base.split(".")
                anchor = ".".join(parts[: len(parts) - (node.level - 1)]) if node.level > 1 else base
                resolved = f"{anchor}.{node.module}" if node.module else anchor
                modules.add(resolved)
            for alias in node.names:
                candidate = f"{resolved}.{alias.name}"
                if _is_module(candidate):
                    modules.add(candidate)
    return modules


def _is_module(name: str) -> bool:
    if not name.startswith("habitus."):
        return False
    relative = Path(*name.split(".")[1:])
    return (SRC / relative).with_suffix(".py").is_file() or (SRC / relative / "__init__.py").is_file()


def test_retired_memory_contracts_and_uri_schemes_do_not_reappear() -> None:
    violations = []
    for path in production_files():
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPOSITORY_ROOT).as_posix()
        for retired in RETIRED_NAMES:
            if retired in source:
                violations.append(f"{rel}: {retired}")
    for path in sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts):
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPOSITORY_ROOT).as_posix()
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for match in _URI_SCHEME_RE.finditer(node.value):
                    scheme = match.group(1).lower()
                    if scheme not in ALLOWED_URI_SCHEMES:
                        violations.append(f"{rel}:{node.lineno}: unexpected URI scheme {scheme}://")
    assert violations == []


@pytest.mark.parametrize(
    "package",
    (
        "model_client",
        "behavior",
        "scene",
        "series",
        "conditions",
        "temporal",
        "pre",
        "memory",
        "infrastructure",
        "foundation",
    ),
)
def test_domain_packages_never_import_top_level_runtime(package: str) -> None:
    violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (SRC / package).rglob("*.py")
        if "runtime" in imported_roots(path)
    ]
    assert violations == []


def test_pre_contains_only_conversation_schema_and_no_storage_dependency() -> None:
    python_files = tuple((SRC / "pre").rglob("*.py"))
    violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in python_files
        if imported_roots(path) & {"memory", "infrastructure", "runtime", "config"}
    ]
    assert violations == []
    assert not (SRC / "pre" / "session").exists()


def test_config_root_does_not_branch_on_specific_model_or_vector_adapters() -> None:
    source = (SRC / "config" / "root.py").read_text(encoding="utf-8")
    for adapter_name in ("local_sqlite", "openai_compatible_embedding", "openai_compatible_chat"):
        assert adapter_name not in source


def test_local_setup_cli_renders_registry_without_vendor_branches() -> None:
    source = (SRC / "integrations" / "local_service" / "cli.py").read_text(encoding="utf-8")
    for vendor_identifier in (
        "deepseek",
        "aliyun",
        "local_sqlite",
        "openai_compatible_chat",
        "openai_compatible_embedding",
    ):
        assert vendor_identifier not in source.casefold()


def test_memory_kernel_never_imports_the_local_product_shell() -> None:
    violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (SRC / "memory").rglob("*.py")
        if "integrations" in imported_roots(path)
    ]
    assert violations == []


def test_memory_internal_layers_keep_their_dependency_direction() -> None:
    def importers(package: str, target: str) -> list[str]:
        return sorted(
            path.relative_to(REPOSITORY_ROOT).as_posix()
            for path in (SRC / "memory" / package).rglob("*.py")
            if any(module == target or module.startswith(f"{target}.") for module in imported_modules(path))
        )

    for package in ("tree", "semantic", "indexing"):
        assert importers(package, "habitus.memory.editor") == [], package
    assert importers("conversation", "habitus.memory.compaction") == []
    for target in ("habitus.memory.compaction", "habitus.memory.editor", "habitus.memory.retrieval"):
        assert importers("recall", target) == [], target
    package_root = ast.parse((SRC / "memory" / "__init__.py").read_text(encoding="utf-8"))
    assert len(package_root.body) == 1
    assert ast.get_docstring(package_root)


def test_memory_schema_contains_exactly_the_four_confirmed_l2_kinds() -> None:
    definitions = SRC / "memory" / "schema" / "definitions"
    assert {path.stem for path in definitions.glob("*.yaml")} == {
        "profile",
        "preferences",
        "entities",
        "tools",
    }


def test_behavior_semantic_tree_does_not_restore_retired_first_layer() -> None:
    behavior_root = SRC / "behavior"
    assert behavior_root.is_dir()
    assert "behavior" not in imported_roots(SRC / "config" / "behavior.py")
    assert not (SRC / "infrastructure" / "store" / "processing_lock.py").exists()

    reverse_dependency_violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in production_files()
        if path.relative_to(SRC).parts[0] not in {"behavior", "runtime", "scene"}
        and path.relative_to(SRC).as_posix() != "series/reader.py"
        and "behavior" in imported_roots(path)
    ]
    assert reverse_dependency_violations == []

    behavior_dependency_violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in behavior_root.rglob("*.py")
        if imported_roots(path)
        & {
            "config",
            "runtime",
            "conversation",
            "integrations",
            "memory",
            "pre",
        }
    ]
    assert behavior_dependency_violations == []

    model_callers = sorted(
        path.relative_to(SRC).as_posix()
        for path in behavior_root.rglob("*.py")
        if "model_client" in imported_roots(path)
    )
    assert model_callers == [
        "behavior/fusion/lanes/session/service.py",
        "behavior/kinds/calls.py",
    ]

    fusion_root = behavior_root / "fusion"
    fusion_modules = {
        f"habitus.behavior.fusion.{path.relative_to(fusion_root).with_suffix('').as_posix().replace('/', '.')}".removesuffix(
            ".__init__"
        ): path
        for path in fusion_root.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    allowed_model_callers = {
        "habitus.behavior.fusion.lanes.session",
        "habitus.behavior.fusion.lanes.session.service",
        "habitus.behavior.fusion.lanes.session.lane",
    }

    def reaches_model_client(module: str, seen: set[str]) -> bool:
        if module in seen:
            return False
        seen.add(module)
        path = fusion_modules.get(module)
        if path is None:
            return False
        imported = imported_modules(path)
        if any(name == "habitus.model_client" or name.startswith("habitus.model_client.") for name in imported):
            return True
        return any(reaches_model_client(name, seen) for name in imported if name in fusion_modules)

    leaking = sorted(
        module
        for module in fusion_modules
        if module not in allowed_model_callers and reaches_model_client(module, set())
    )
    assert leaking == [], f"这些确定性模块传递性地依赖了 ModelClient: {leaking}"

    assembly_tree = ast.parse((SRC / "runtime" / "assembly.py").read_text(encoding="utf-8"))
    build_runtime = next(
        node for node in assembly_tree.body if isinstance(node, ast.FunctionDef) and node.name == "build_runtime"
    )
    build_runtime_parameters = {
        argument.arg
        for argument in (*build_runtime.args.posonlyargs, *build_runtime.args.args, *build_runtime.args.kwonlyargs)
    }
    assert "behavior_adapters" not in build_runtime_parameters

    runtime_tree = ast.parse((SRC / "runtime" / "runtime.py").read_text(encoding="utf-8"))
    runtime_class = next(
        node for node in runtime_tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime"
    )
    runtime_methods = {
        node.name for node in runtime_class.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert runtime_methods.isdisjoint(
        {
            "ingest_behavior_semantic",
            "normalize_behavior_evidence",
            "retry_behavior_enhancement",
        }
    )

    retired_storage_markers = {"behavior.sqlite3", "evidence_claims.sqlite3"}
    storage_violations = [
        f"{path.relative_to(REPOSITORY_ROOT).as_posix()}: {marker}"
        for path in production_files()
        for marker in retired_storage_markers
        if marker in path.read_text(encoding="utf-8")
    ]
    assert storage_violations == []


def test_reduction_modules_reach_the_model_only_through_the_runner() -> None:
    behavior_root = SRC / "behavior"
    graph: dict[str, Path] = {}
    for package in ("reduction", "kinds", "fusion"):
        package_root = behavior_root / package
        for path in package_root.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            module = (
                f"habitus.behavior.{package}."
                f"{path.relative_to(package_root).with_suffix('').as_posix().replace('/', '.')}"
            ).removesuffix(".__init__")
            graph[module] = path

    def reaches_model_client(module: str, seen: set[str]) -> bool:
        if module in seen:
            return False
        seen.add(module)
        path = graph.get(module)
        if path is None:
            return False
        imported = imported_modules(path)
        if any(name == "habitus.model_client" or name.startswith("habitus.model_client.") for name in imported):
            return True
        return any(reaches_model_client(name, seen) for name in imported if name in graph)

    allowed = {
        "habitus.behavior.reduction",
        "habitus.behavior.reduction.runner",
        "habitus.behavior.reduction.stager",
        "habitus.behavior.reduction.kinds_step",
    }
    leaking = sorted(
        module
        for module in graph
        if module.startswith("habitus.behavior.reduction")
        and module not in allowed
        and reaches_model_client(module, set())
    )
    assert leaking == [], f"这些归约确定性模块传递性地依赖了 ModelClient: {leaking}"


def test_the_behaviour_tree_is_read_into_the_series_in_one_place() -> None:
    series_root = SRC / "series"
    readers = sorted(
        path.relative_to(SRC).as_posix() for path in series_root.rglob("*.py") if "behavior" in imported_roots(path)
    )
    assert readers == ["series/reader.py"]
    assert imported_roots(series_root / "model.py") <= {
        "__future__",
        "collections",
        "dataclasses",
        "datetime",
        "enum",
        "foundation",
    }
    assert {
        module for module in imported_modules(series_root / "model.py") if module.startswith("habitus.foundation")
    } == {"habitus.foundation.intervals"}
    assert imported_roots(SRC / "foundation" / "intervals.py") <= {"__future__", "bisect", "collections", "datetime"}
    assert "habitus.series.reader" not in imported_modules(series_root / "__init__.py")
    importers = sorted(
        path.relative_to(SRC).parts[0]
        for path in production_files()
        if "habitus.series.reader" in imported_modules(path) and path.relative_to(SRC).parts[0] != "series"
    )
    assert set(importers) == {"runtime"}


def test_behaviour_never_depends_on_its_derivations() -> None:
    violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (SRC / "behavior").rglob("*.py")
        if imported_roots(path) & {"scene", "temporal", "foresight"}
    ]
    assert violations == []


def _behavior_unit(module: str) -> str | None:
    parts = module.split(".")
    if parts[:2] != ["habitus", "behavior"] or len(parts) < 3:
        return None
    if parts[2] == "fusion" and len(parts) >= 5 and parts[3] == "lanes":
        return ".".join(parts[2:5])
    return parts[2]


def test_behavior_subpackages_depend_on_each_other_without_cycles() -> None:
    behavior_root = SRC / "behavior"
    graph: dict[str, set[str]] = {}
    for path in behavior_root.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        module = ".".join(("habitus", *path.relative_to(SRC).with_suffix("").parts)).removesuffix(".__init__")
        source = _behavior_unit(module)
        if source is None:
            continue
        for name in imported_modules(path):
            target = _behavior_unit(name)
            if target is not None and target != source:
                graph.setdefault(source, set()).add(target)

    cycles: list[list[str]] = []
    state: dict[str, int] = {}

    def walk(node: str, trail: list[str]) -> None:
        state[node] = 1
        for target in sorted(graph.get(node, ())):
            if state.get(target) == 1:
                cycles.append([*trail[trail.index(target) :], target])
            elif target not in state:
                walk(target, [*trail, target])
        state[node] = 2

    for node in sorted(graph):
        if node not in state:
            walk(node, [node])
    assert cycles == []


def _scene_module_graph() -> dict[str, Path]:
    scene_root = SRC / "scene"
    graph: dict[str, Path] = {}
    for path in scene_root.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(scene_root).with_suffix("").as_posix().replace("/", ".")
        graph[f"habitus.scene.{relative}".removesuffix(".__init__")] = path
    return graph


def _scene_closure(module: str, graph: dict[str, Path]) -> set[str]:
    reached: set[str] = set()
    stack = [module]
    while stack:
        current = stack.pop()
        if current not in graph:
            continue
        for name in imported_modules(graph[current]):
            if name in reached:
                continue
            reached.add(name)
            if name in graph:
                stack.append(name)
    return reached


def _scene_modules_reaching(graph: dict[str, Path], *targets: str, exact: bool = False) -> list[str]:
    def hits(name: str) -> bool:
        return any(name == target or (not exact and name.startswith(f"{target}.")) for target in targets)

    return sorted(module for module in graph if any(hits(name) for name in _scene_closure(module, graph)))


@cache
def _repository_graph() -> dict[str, Path]:
    graph: dict[str, Path] = {}
    for path in SRC.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(SRC).with_suffix("").as_posix().replace("/", ".")
        graph[f"habitus.{relative}".removesuffix(".__init__")] = path
    return graph


def _with_parents(name: str) -> set[str]:
    parts = name.split(".")
    return {".".join(parts[:index]) for index in range(1, len(parts) + 1)}


def _repository_closure(module: str) -> set[str]:
    graph = _repository_graph()
    reached: set[str] = set()
    stack = [module, *_with_parents(module)]
    while stack:
        current = stack.pop()
        if current in reached:
            continue
        reached.add(current)
        if current in graph:
            stack.extend(parent for name in imported_modules(graph[current]) for parent in _with_parents(name))
    return reached


MODEL_FREE_ENTRIES = (
    "habitus.behavior.tree",
    "habitus.behavior.schema",
    "habitus.behavior.kinds.ids",
    "habitus.temporal",
    "habitus.conditions",
    "habitus.scene.concepts",
    "habitus.series",
    "habitus.series.reader",
)
MODEL_MODULES = ("habitus.model_client", "habitus.behavior.kinds.calls")


@pytest.mark.parametrize("entry", MODEL_FREE_ENTRIES)
def test_read_side_entries_never_reach_the_model_even_through_parent_packages(entry: str) -> None:
    reached = _repository_closure(entry)
    leaks = sorted(
        name for name in reached if any(name == root or name.startswith(f"{root}.") for root in MODEL_MODULES)
    )
    assert leaks == [], f"{entry} reaches {leaks}"


def test_importing_read_side_entries_does_not_load_the_model_client() -> None:
    script = (
        "import sys\n"
        + "".join(f"import {entry}\n" for entry in MODEL_FREE_ENTRIES)
        + "print('\\n'.join(sorted(m for m in sys.modules if m.startswith(('habitus.model_client', 'habitus.behavior.kinds.calls')))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""


def test_scene_tree_is_a_pure_derivation_of_the_behaviour_tree() -> None:
    scene_root = SRC / "scene"
    assert scene_root.is_dir()
    graph = _scene_module_graph()
    forbidden_roots = (
        "habitus.memory",
        "habitus.config",
        "habitus.runtime",
        "habitus.conversation",
        "habitus.integrations",
        "habitus.pre",
    )
    assert _scene_modules_reaching(graph, *forbidden_roots) == []
    assert _scene_modules_reaching(graph, "habitus.foresight") == []
    assert _scene_modules_reaching(graph, "habitus.series.reader") == []
    assert _scene_modules_reaching(graph, "habitus.model_client") == []
    for pure in ("habitus.scene.concepts.sync", "habitus.scene.concepts.catalog"):
        assert pure in graph, pure
    branches = ("concepts",)
    shared = {"habitus.scene.codec", "habitus.scene.storage"}

    def branch_modules(branch: str) -> list[str]:
        return sorted(
            module
            for module in graph
            if module == f"habitus.scene.{branch}" or module.startswith(f"habitus.scene.{branch}.")
        )

    def scene_reach(branch: str) -> set[str]:
        return {
            name
            for module in branch_modules(branch)
            for name in _scene_closure(module, graph)
            if name == "habitus.scene" or name.startswith("habitus.scene.")
        } - shared

    def branch_names(*allowed: str) -> set[str]:
        return {name for branch in allowed for name in branch_modules(branch)}

    assert scene_reach("concepts") <= branch_names("concepts"), scene_reach("concepts")
    for branch in branches:
        assert "habitus.scene" not in scene_reach(branch), branch
    behavior_write_side = (
        "habitus.behavior.tree.writer",
        "habitus.behavior.reduction",
        "habitus.behavior.fusion",
        "habitus.behavior.kinds",
        "habitus.behavior.observation",
    )
    assert _scene_modules_reaching(graph, *behavior_write_side) == []


def test_foresight_only_reads_the_derived_trees() -> None:
    root = SRC / "foresight"
    assert root.is_dir()
    violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in root.rglob("*.py")
        if imported_roots(path)
        & {
            "behavior",
            "memory",
            "config",
            "runtime",
            "conversation",
            "integrations",
            "pre",
            "infrastructure",
            "scene",
            "model_client",
        }
    ]
    assert violations == []
    upstream = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for name in ("behavior", "scene", "series", "temporal", "conditions", "memory")
        for path in (SRC / name).rglob("*.py")
        if "foresight" in imported_roots(path)
    ]
    assert upstream == []
    runtime_root = SRC / "runtime"
    inside_behavior = sorted(
        path.relative_to(SRC).as_posix()
        for path in runtime_root.rglob("*.py")
        if any(
            module.startswith(("habitus.behavior.reduction.", "habitus.behavior.fusion."))
            for module in imported_modules(path)
        )
    )
    assert inside_behavior == ["runtime/behavior.py", "runtime/session_lane.py", "runtime/unsealed.py"]
    bridge_imports = {
        module for module in imported_modules(runtime_root / "unsealed.py") if module.startswith("habitus.behavior")
    }
    assert bridge_imports <= {
        "habitus.behavior.fusion.store",
        "habitus.behavior.reduction.ledger",
        "habitus.behavior.reduction.pending",
    }


def _runtime_imports(path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top = {id(node) for node in tree.body}
    found: tuple[set[str], set[str]] = (set(), set())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("habitus.runtime."):
            found[0 if id(node) in top else 1].add(".".join(node.module.split(".")[:3]))
    return found


def test_the_daytime_hook_and_the_scene_assembly_do_not_reach_each_other_in_a_cycle() -> None:
    runtime_root = SRC / "runtime"
    graph: dict[str, set[str]] = {}
    for path in runtime_root.glob("*.py"):
        top, nested = _runtime_imports(path)
        graph[f"habitus.runtime.{path.stem}"] = top | nested
    hook = "habitus.runtime.daytime_gate"
    assert _runtime_imports(runtime_root / "daytime_gate.py")[1] == set()
    reaching = {hook}
    frontier = [hook]
    while frontier:
        for target in graph.get(frontier.pop(), ()):
            if target not in reaching:
                reaching.add(target)
                frontier.append(target)
    back = sorted(module for module in reaching if hook in graph.get(module, ()))
    assert back == []


def test_conditions_depend_on_the_standard_library_only() -> None:
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "conditions").rglob("*.py")
        for module in imported_modules(path)
        if module.startswith("habitus") and not module.startswith("habitus.conditions")
    )
    assert violations == []


def test_foundation_depends_on_no_other_package() -> None:
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "foundation").rglob("*.py")
        for module in imported_modules(path)
        if module.startswith("habitus.") and not module.startswith("habitus.foundation")
    )
    assert violations == []


@pytest.mark.parametrize("package", ["habitus.config", "habitus.model_client"])
def test_infrastructure_never_imports_config_or_model_client(package: str) -> None:
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "infrastructure").rglob("*.py")
        for module in imported_modules(path)
        if module == package or module.startswith(f"{package}.")
    )
    assert violations == []


def test_infrastructure_lifecycle_depends_only_on_foundation_and_store() -> None:
    allowed = ("habitus.infrastructure.lifecycle", "habitus.infrastructure.store", "habitus.foundation")
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "infrastructure" / "lifecycle").rglob("*.py")
        for module in imported_modules(path)
        if module.startswith("habitus") and not module.startswith(allowed)
    )
    assert violations == []


def test_temporal_reads_only_series_values_and_conditions() -> None:
    allowed = ("habitus.temporal", "habitus.series.model", "habitus.conditions")
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "temporal").rglob("*.py")
        for module in imported_modules(path)
        if module.startswith("habitus") and not module.startswith(allowed)
    )
    assert violations == []
    assert not (SRC / "scene" / "views" / "clock.py").exists()


def test_scene_weights_is_pure_and_reads_only_series_values_temporal_and_conditions() -> None:
    root = SRC / "scene" / "weights"
    disk = {
        "document.py": ("habitus.foundation.integrity", "json"),
        "store.py": ("habitus.scene.storage", "habitus.foundation.ids", "pathlib"),
        "gate_document.py": ("habitus.foundation.integrity", "json"),
        "gate_store.py": ("habitus.scene.storage", "habitus.foundation.ids", "pathlib"),
    }
    allowed = ("habitus.scene.weights", "habitus.series.model", "habitus.temporal", "habitus.conditions")
    standard = {
        "__future__",
        "collections",
        "dataclasses",
        "datetime",
        "enum",
        "functools",
        "math",
        "statistics",
        "types",
        "typing",
    }
    files = sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)
    assert files
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in files
        for module in imported_modules(path)
        if not any(module == item or module.startswith(f"{item}.") for item in disk.get(path.name, ()))
        and (
            (module.startswith("habitus") and not module.startswith(allowed))
            or (not module.startswith("habitus") and module.split(".")[0] not in standard)
        )
    )
    assert violations == []
    readers_of_disk = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in files
        for module in imported_modules(path)
        if module
        in {
            "habitus.scene.weights.document",
            "habitus.scene.weights.store",
            "habitus.scene.weights.gate_document",
            "habitus.scene.weights.gate_store",
        }
        and path.name not in disk
    )
    assert readers_of_disk == []
    series_readers = sorted(
        path.relative_to(SRC).as_posix()
        for path in files
        if any(module.startswith("habitus.series") for module in imported_modules(path))
    )
    assert series_readers == ["scene/weights/adapter.py"]


def test_the_calendar_only_knows_about_dates() -> None:
    calendar = SRC / "conditions" / "calendar.py"
    assert calendar.is_file()
    assert imported_modules(calendar) == {
        "__future__",
        "collections.abc",
        "dataclasses",
        "datetime",
        "enum",
        "re",
        "types",
        "typing",
    }


def test_conversation_never_depends_on_memory_or_behavior() -> None:
    violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (SRC / "conversation").rglob("*.py")
        if imported_roots(path) & {"memory", "behavior", "runtime", "config", "integrations"}
    ]
    assert violations == []
    assert not (SRC / "conversation" / "projection").exists()


def test_memory_reaches_the_conversation_source_only_through_its_public_package() -> None:
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "memory").rglob("*.py")
        if "__pycache__" not in path.parts
        for module in imported_modules(path)
        if module.startswith("habitus.conversation") and module != "habitus.conversation.source"
    )
    assert violations == []


def test_the_session_lane_meets_the_conversation_source_only_in_the_composition_root() -> None:
    lane_root = SRC / "behavior" / "fusion" / "lanes" / "session"
    assert {path.name for path in lane_root.glob("*.py")} == {
        "__init__.py",
        "config.py",
        "lane.py",
        "material.py",
        "model.py",
        "picking.py",
        "prompt.py",
        "protocol.py",
        "recorder.py",
        "redaction.py",
        "reminders.py",
        "service.py",
        "unwatched.py",
    }
    for path in lane_root.glob("*.py"):
        assert imported_roots(path).isdisjoint({"conversation", "pre", "memory", "runtime", "config"})
    assert sorted(path.name for path in lane_root.glob("*.py") if "model_client" in imported_roots(path)) == [
        "service.py"
    ]
    bridges = sorted(
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if "__pycache__" not in path.parts
        and any(module.startswith("habitus.behavior.fusion.lanes.session") for module in imported_modules(path))
        and path.relative_to(SRC).parts[0] != "behavior"
    )
    assert bridges == ["runtime/behavior.py", "runtime/session_lane.py"]
    shared = [path for path in (SRC / "behavior" / "fusion").glob("*.py")]
    assert [
        path.relative_to(SRC).as_posix()
        for path in shared
        if any(module.startswith("habitus.behavior.fusion.lanes") for module in imported_modules(path))
    ] == []
    for lane, other in (("session", "physical"), ("physical", "session")):
        assert [
            path.relative_to(SRC).as_posix()
            for path in (SRC / "behavior" / "fusion" / "lanes" / lane).glob("*.py")
            if any(module.startswith(f"habitus.behavior.fusion.lanes.{other}") for module in imported_modules(path))
        ] == []


def test_conversation_source_mechanics_read_consumer_declarations_not_consumer_names() -> None:
    source_root = SRC / "conversation" / "source"
    names = ("ConversationSourceConsumer.MEMORY", "ConversationSourceConsumer.BEHAVIOR_SESSION", "conversation-memory")
    violations = [
        f"{path.name}: {name}"
        for path in sorted(source_root.glob("*.py"))
        if path.name != "receipt.py"
        for name in names
        if name in path.read_text(encoding="utf-8")
    ]
    assert violations == []
    cli = (SRC / "integrations" / "local_service" / "cli.py").read_text(encoding="utf-8")
    assert '"behavior_session"' not in cli and "'behavior_session'" not in cli


def test_memory_conversation_consumer_wraps_the_single_existing_enqueuer_chain() -> None:
    consumer_source = (SRC / "memory" / "workflow" / "conversation_consumer.py").read_text(encoding="utf-8")
    assert "self.enqueuer.append" in consumer_source
    assert "self.enqueuer.enqueue_ready_segments" in consumer_source
    assert "ConversationToolResultReducer(" not in consumer_source
    assert "ConversationMessageChunker(" not in consumer_source


def test_retired_behavior_does_not_extend_memory_kind() -> None:
    source = (SRC / "memory" / "model.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    memory_kind = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MemoryKind")
    member_names = {
        target.id
        for node in memory_kind.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "BEHAVIOR" not in member_names
    memory_tree_source = "\n".join(path.read_text(encoding="utf-8") for path in (SRC / "memory" / "tree").rglob("*.py"))
    assert "behaviors" not in memory_tree_source
    assert not (SRC / "memory" / "schema" / "definitions" / "behavior.yaml").exists()


def test_every_package_entry_exports_only_things_that_exist() -> None:
    import importlib

    broken: list[str] = []
    for name in (
        "habitus.scene",
        "habitus.scene.concepts",
        "habitus.scene.weights",
        "habitus.foresight",
        "habitus.temporal",
        "habitus.conditions",
        "habitus.integrations.http_api",
        "habitus.integrations.local_service",
    ):
        module = importlib.import_module(name)
        broken.extend(f"{name}.{item}" for item in getattr(module, "__all__", ()) if not hasattr(module, item))
    assert broken == []


def test_the_vocabulary_reaches_the_model_only_through_its_one_caller() -> None:
    kinds_root = SRC / "behavior" / "kinds"
    graph = {
        (
            "habitus.behavior.kinds." + path.relative_to(kinds_root).with_suffix("").as_posix().replace("/", ".")
        ).removesuffix(".__init__"): path
        for path in kinds_root.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    direct = sorted(
        module
        for module, path in graph.items()
        if any(
            name == "habitus.model_client" or name.startswith("habitus.model_client.")
            for name in imported_modules(path)
        )
    )
    assert direct == ["habitus.behavior.kinds.calls"]

    def reaches(module: str, seen: set[str]) -> bool:
        if module in seen or module not in graph:
            return False
        seen.add(module)
        imported = imported_modules(graph[module])
        if "habitus.behavior.kinds.calls" in imported:
            return True
        return any(reaches(name, seen) for name in imported if name in graph)

    deterministic = (
        "ids",
        "model",
        "words",
        "store",
        "render",
        "active",
        "counted",
        "rules",
        "config",
        "pick.excerpt",
        "pick.prompt",
    )
    missing = [name for name in deterministic if f"habitus.behavior.kinds.{name}" not in graph]
    assert missing == [], f"清单里登记的模块不存在（删改模块后要同步这里）: {missing}"
    leaking = [name for name in deterministic if reaches(f"habitus.behavior.kinds.{name}", set())]
    assert leaking == [], f"这些词表确定性模块传递性地依赖了模型: {leaking}"
    upward = sorted(
        f"{module} -> {name}"
        for module, path in graph.items()
        for name in imported_modules(path)
        if name.startswith(("habitus.behavior.tree", "habitus.behavior.reduction", "habitus.behavior.tree.writer"))
    )
    assert upward == []


def test_input_too_large_and_content_safety_are_classified_only_through_model_deterministic() -> None:
    named = ("ModelInputTooLargeError", "ModelContentSafetyError")
    offenders = sorted(
        f"{path.relative_to(SRC)}:{node.lineno}"
        for root in ("behavior", "runtime", "infrastructure")
        for path in (SRC / root).rglob("*.py")
        if "__pycache__" not in path.parts
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if (isinstance(node, ast.Name) and node.id in named)
        or (isinstance(node, ast.Attribute) and node.attr in named)
        or (isinstance(node, ast.ImportFrom) and any(alias.name in named for alias in node.names))
    )
    assert offenders == []
    users = sorted(
        path.relative_to(SRC).as_posix()
        for root in ("behavior", "runtime", "infrastructure")
        for path in (SRC / root).rglob("*.py")
        if "__pycache__" not in path.parts
        and any(
            isinstance(node, ast.ImportFrom) and any(alias.name == "MODEL_DETERMINISTIC" for alias in node.names)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        )
    )
    assert users == [
        "behavior/fusion/lanes/session/service.py",
    ]


def test_model_unavailable_is_classified_only_through_the_shared_group() -> None:
    named = {
        f"Model{name}Error"
        for name in (
            "Service", "Response", "Transport", "RateLimit", "Unknown", "Authentication", "Permission", "Quota",
            "NotFound", "Configuration", "Dependency", "TLS", "ProxyAuth", "InvalidRequest", "InputTooLarge",
            "ContentSafety",
        )
    }
    offenders = sorted(
        f"{path.relative_to(SRC).as_posix()}:{alias.name}"
        for path in SRC.rglob("*.py")
        if "__pycache__" not in path.parts and path.relative_to(SRC).parts[0] != "model_client"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name in named
    )
    assert offenders == [
        "integrations/local_service/setup_chat_profiles.py:ModelConfigurationError",
        "memory/editor/extraction/loop.py:ModelInputTooLargeError",
    ]
    users = sorted(
        path.relative_to(SRC).as_posix()
        for root in ("memory", "behavior")
        for path in (SRC / root).rglob("*.py")
        if "__pycache__" not in path.parts
        and any(
            isinstance(node, ast.ImportFrom)
            and any(alias.name in {"MODEL_UNAVAILABLE", "model_failure", "model_failure_rule"} for alias in node.names)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        )
    )
    assert users == [
        "behavior/fusion/lanes/session/service.py",
        "behavior/kinds/calls.py",
        "memory/conversation/compaction_refusals.py",
        "memory/retrieval/service.py",
        "memory/workflow/failure.py",
    ]


def test_memory_gets_the_subjects_time_zone_from_the_composition_root() -> None:
    offenders = sorted(
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for root in ("memory", "pre")
        for path in (SRC / root).rglob("*.py")
        if "__pycache__" not in path.parts and ("config" in imported_roots(path) or "zoneinfo" in imported_roots(path))
    )
    assert offenders == []
    assembly = (SRC / "runtime" / "memory_assembly.py").read_text(encoding="utf-8")
    loop_call = assembly[assembly.index("MemoryExtractionLoop(") :]
    loop_call = loop_call[: loop_call.index("\n    )")]
    assert "zone=config.locale.zone()," in loop_call


_WINDOWS_BINARY_PACKAGES = {"win32api", "win32con", "win32file", "win32security", "pywintypes", "pythoncom", "win32com"}


def test_windows_support_imports_only_the_standard_library() -> None:
    violations = sorted(
        f"{path.relative_to(SRC)}: {root}"
        for path in SRC.rglob("*.py")
        for root in imported_roots(path) & _WINDOWS_BINARY_PACKAGES
    )
    assert violations == []
    pyproject = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8").casefold()
    assert "pywin32" not in pyproject


def test_only_the_reduction_publishes_occurrences_and_gaps() -> None:
    writers = sorted(
        path.relative_to(SRC).as_posix()
        for path in production_files()
        if any(module == "habitus.behavior.tree.writer" for module in imported_modules(path))
    )
    assert writers == ["behavior/reduction/runner.py"]


def test_the_shared_tree_layer_knows_no_domain() -> None:
    tree_root = SRC / "infrastructure" / "tree"
    assert tree_root.is_dir()
    leaking = sorted(
        f"{path.relative_to(SRC).as_posix()} -> {root}"
        for path in tree_root.rglob("*.py")
        for root in imported_roots(path)
        if (root in PRODUCTION_ROOTS or root in {"integrations", "benchmark"}) and root not in {"foundation", "infrastructure"}
    )
    assert leaking == []
    defining = sorted(
        path.relative_to(SRC).as_posix()
        for path in production_files()
        if 'SCHEME = "habitus"' in path.read_text(encoding="utf-8")
    )
    assert defining == ["infrastructure/tree/address.py"]


def test_habit_cards_are_written_only_and_never_read_by_prediction() -> None:
    owners = {
        "habitus.scene.habits": ["runtime/generation_steps.py", "runtime/habit_cards.py"],
        "habitus.runtime.record_files": ["runtime/habit_cards.py", "runtime/relation_cards.py"],
        "habitus.runtime.habit_cards": ["runtime/generation.py", "runtime/generation_steps.py", "runtime/scene.py"],
        "habitus.scene.weights.cards": ["runtime/relation_cards.py"],
        "habitus.runtime.relation_cards": ["runtime/generation.py", "runtime/generation_steps.py", "runtime/scene.py"],
    }
    for module, expected in owners.items():
        importers = sorted(
            path.relative_to(SRC).as_posix() for path in production_files() if module in imported_modules(path)
        )
        assert importers == expected, module
    for constant, expected in (
        ("HABITS_DIRECTORY", ["infrastructure/tree/layout.py", "runtime/habit_cards.py"]),
        ("REMINDERS_DIRECTORY", ["infrastructure/tree/layout.py"]),
        ("RELATION_CARDS_DIRECTORY", ["infrastructure/tree/layout.py", "runtime/relation_cards.py"]),
    ):
        users = sorted(
            path.relative_to(SRC).as_posix()
            for path in production_files()
            if constant in path.read_text(encoding="utf-8")
        )
        assert users == expected, constant
