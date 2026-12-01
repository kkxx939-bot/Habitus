"""已经确认的新架构边界不得被兼容层或反向依赖破坏。"""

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
    "memoryos://",
    "viking://",
    # 合成一棵 habitus 树之后（裁定 112）两个旧协议名退出：生产代码里连注释都不许再出现
    "memory://",
    "behavior://",
)


def production_files() -> tuple[Path, ...]:
    return tuple(
        sorted(
            path for root in PRODUCTION_ROOTS for path in (SRC / root).rglob("*.py") if "__pycache__" not in path.parts
        )
    )


def _root(module: str) -> str:
    """把 ``habitus.memory.editor`` 归到 ``memory``；第三方或标准库保持首段。"""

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
    """本文件 import 的模块全名。**相对 import 要先解析成绝对名**。

    只取 ``node.module`` 会让 ``from ..views.index import DayIndex`` 变成 ``views.index``，任何按
    ``habitus.`` 前缀判断的边界断言都放它过去（变异实测：在 scene 某个子包里加一条相对 import，scene 的
    边界测试照样 PASS）。相对 import 在仓库里几乎不用，但闸不能是漏的。
    """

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
                # level=1 是本包，level=2 是上一层，以此类推。
                parts = base.split(".")
                anchor = ".".join(parts[: len(parts) - (node.level - 1)]) if node.level > 1 else base
                resolved = f"{anchor}.{node.module}" if node.module else anchor
                modules.add(resolved)
            # ``from habitus.scene.concepts import store`` 拿到的是子模块：只记包名会让白名单放过它。
            # 名字是仓库里真实存在的子模块的，一并记下。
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
        for retired in RETIRED_NAMES:
            if retired in source:
                violations.append(f"{path.relative_to(REPOSITORY_ROOT).as_posix()}: {retired}")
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
        "qwen3-rerank",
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
    """记忆域内部的依赖方向：

    - 锁键是树的属性（``memory.tree.lock_key``）：树与派生层（语义 L0/L1、向量索引）不为一个锁键 import 编辑器，
      也就不会把 extraction、model_client 一起拉进来；树外工作目录由组装注入，树也不再反向 import 事务日志；
    - 会话摘要与 L2 压缩共用的字段操作协议在 ``memory.field_ops``，conversation 不经过 compaction；
    - 召回生命周期状态（``memory.recall``）被检索读、被 L2 生命周期编排写，自己不依赖压缩、编辑器或检索——
      否则 ``editor → retrieval → recall → compaction → editor`` 又成环；
    - ``habitus.memory`` 包根只有 docstring，不转手任何子包——``import habitus.memory.uri`` 不能载入整个记忆域。
    """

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
    # Config/behavior.py 曾随旧第一层设计退役；BHV-RUNTIME-001 以**纯标量配置组**的身份重建
    # 它。守卫从"不得存在"改为口径检查：它不得 import behavior——上下文窗口等数值默认的唯一
    # 出处仍在 behavior/fusion/config.py，由组合根解析注入，配置层只有标量。
    assert "behavior" not in imported_roots(SRC / "config" / "behavior.py")
    assert not (SRC / "infrastructure" / "store" / "processing_lock.py").exists()

    # BHV-RUNTIME-001 接线后，**只有 Runtime**（组合根，跨域组装的唯一合法位置，与 memory
    # 同理）允许 import behavior；其余包对 behavior 的反向依赖仍然禁止——Config 也不例外
    # （BehaviorConfig 是纯标量组，不 import behavior，上下文窗口默认值仍由组合根从
    # behavior/fusion/config.py 的唯一出处解析）。唯一的例外是事件序列的读取入口
    # ``series/reader.py``：语义树与机会表每晚读的那一份序列从行为树读出，那是设计路径而不是泄漏，
    # 收在单个模块里由 test_the_behaviour_tree_is_read_into_the_series_in_one_place 守住。
    # ``scene``（语义关联层）是行为树的解释层，从行为树派生，允许 import behavior。
    reverse_dependency_violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in production_files()
        if path.relative_to(SRC).parts[0] not in {"behavior", "runtime", "scene"}
        and path.relative_to(SRC).as_posix() != "series/reader.py"
        and "behavior" in imported_roots(path)
    ]
    assert reverse_dependency_violations == []

    # ``ModelClient`` 不在禁止之列：它是供应商无关的能力契约层，本就供领域模块直接使用，
    # ``memory`` 的检索、抽取与语义生成同样直接依赖它。behavior 里只有事件融合调用模型，
    # 观测清洗、确定性派生与行为树写入都不经过它。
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

    # 模型调用收敛在受控触点：会话 lane 的描述、词表（选词经
    # ``kinds/calls.py`` 这一个文件）。每天的模型概览已删（裁定 112）。
    # 存储、派生与落盘路径仍不得渗入。
    model_callers = sorted(
        path.relative_to(SRC).as_posix()
        for path in behavior_root.rglob("*.py")
        if "model_client" in imported_roots(path)
    )
    # 每晚重试的结果分类（裁定 68 第 5 条）也定在会话 lane 的 service 里：重试处理器只按它导出的三组分，不直接认识模型客户端。
    # 记内容（每轮第三次调用，裁定 117）也在会话 lane 里，单独一个触点。
    assert model_callers == [
        "behavior/fusion/lanes/session/contents.py",
        "behavior/fusion/lanes/session/service.py",
        "behavior/kinds/calls.py",
    ]

    # 直接依赖收敛了还不够：只查一跳的话，``derivation → result → service → ModelClient``
    # 这样的两跳链会完整通过（已用变异测试证伪过一次）。所以这里算**传递闭包**，并且对
    # ``behavior/fusion/`` 下**除白名单外的每一个模块**成立——按名单列举会漏掉后来新增的模块，
    # 判断存储就是这么漏掉的。
    fusion_root = behavior_root / "fusion"
    fusion_modules = {
        f"habitus.behavior.fusion.{path.relative_to(fusion_root).with_suffix('').as_posix().replace('/', '.')}".removesuffix(
            ".__init__"
        ): path
        for path in fusion_root.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    # 物理 lane 不在名单里：它不调模型，这条闭包检查同时钉住了这一点。
    allowed_model_callers = {
        # 会话 lane：service 是它的模型触点，lane 把它和写判断串起来，包根转手两者。
        "habitus.behavior.fusion.lanes.session",
        "habitus.behavior.fusion.lanes.session.service",
        "habitus.behavior.fusion.lanes.session.lane",
        "habitus.behavior.fusion.lanes.session.contents",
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
    """归约层的 LLM 触点只有 runner 与词表的选词一步（kinds_step，只给没带选词结果的判断）；纯函数模块连传递依赖都不许有。

    与融合层同一形状的传递闭包守卫：只查一跳会放过 ``payloads → runner → resolver →
    ModelClient`` 这类多跳链；闭包图必须跨到 kinds 与 fusion，否则经它们中转的泄漏不可见。
    """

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

    # 归约的模型触点：runner 编排，词表的选词一步（kinds_step，物理 lane 的判断不带选词结果）。stager（物化，读 kinds_step
    # 的选词结果与放一边的原因）是从 runner 拆出的编排协作者，自身不调模型。裁定 101 删了整理活
    # （kinds_jobs、vocabulary）与迁移（kinds_migration）。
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


def test_the_prediction_tree_is_gone_for_good() -> None:
    """时间预测树删了（裁定 59，清单 S6）：记录在 ``series``、计算在 ``temporal``、期望全从语义树来。包不许回来，
    任何生产代码不许再 import 它，配置根也没有那一段——重新长出一条"按周几分桶的计数树"要先推翻裁定 59。"""

    assert not (SRC / "prediction").exists()
    assert not (SRC / "config" / "prediction.py").exists() and not (SRC / "runtime" / "prediction.py").exists()
    importers = sorted(
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in production_files()
        if "prediction" in imported_roots(path)
    )
    assert importers == []


def test_the_behaviour_tree_is_read_into_the_series_in_one_place() -> None:
    """事件序列：值在 ``series.model``（零依赖），读行为树在 ``series.reader``，只有组合根用后者。

    各个读者读的必须是同一份记录、同一套读法（以前「待定」两处各写一遍写反了）。所以：
    - ``series`` 包里只有 ``reader`` import behavior，包根不转手它（读者 import 包根不会连带行为树与词表）；
    - 生产代码里只有 ``runtime`` import ``series.reader``——语义树、``temporal``、预测层都只认纯值。
    """

    series_root = SRC / "series"
    readers = sorted(
        path.relative_to(SRC).as_posix() for path in series_root.rglob("*.py") if "behavior" in imported_roots(path)
    )
    assert readers == ["series/reader.py"]
    # 只有标准库，外加一个纯函数：空白作废的规则（``disproves``）判"有没有一条行为的起点落在空白里"用的是
    # ``foundation.intervals``——每天的语义概览在行为层、读不了 series，与它共用这一个判法（裁定 67）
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
    """依赖是单向的：行为树不知道有人在统计它，否则预测的聚合键会反过来决定行为树的字段。"""

    violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (SRC / "behavior").rglob("*.py")
        if imported_roots(path) & {"scene", "temporal", "foresight"}
    ]
    assert violations == []


def _behavior_unit(module: str) -> str | None:
    """behavior 里的一个子包（或顶层模块）；两条 lane 各算一个，与 ``fusion`` 顶层共用的部分分开。包根不算。"""

    parts = module.split(".")
    if parts[:2] != ["habitus", "behavior"] or len(parts) < 3:
        return None
    if parts[2] == "fusion" and len(parts) >= 5 and parts[3] == "lanes":
        return ".".join(parts[2:5])
    return parts[2]


def test_behavior_subpackages_depend_on_each_other_without_cycles() -> None:
    """behavior 子包之间的依赖无环（含函数里的 import）：重试编排不依赖它要试的会话 lane 与归约，处理器跟着它试的东西住
    （``TurnHandler`` 在会话 lane、``ChainHandler`` 在 ``reduction.failed``）。环能跑起来只靠包根不转手，换个导入顺序就炸。"""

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
    state: dict[str, int] = {}  # 1 = 正在走，2 = 走完了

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
    """从 ``module`` 出发**传递性**触达的全部模块名（scene 内的按图走，外部的只记名字）。

    一跳检查放不过"经包根转手"这条路：``concepts/__init__`` 一旦 import 一个调模型的模块，任何
    ``from habitus.scene.concepts import ConceptSet`` 都把 ``model_client`` 拖进来，而写着 import 的
    只有 ``__init__``。同一份文件里 fusion / foresight 都算了闭包，这里同理。
    """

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
    """scene 内传递性触达 ``targets``（模块名或前缀）的模块，按名排序。"""

    def hits(name: str) -> bool:
        return any(name == target or (not exact and name.startswith(f"{target}.")) for target in targets)

    return sorted(module for module in graph if any(hits(name) for name in _scene_closure(module, graph)))


@cache
def _repository_graph() -> dict[str, Path]:
    """全仓模块名 → 文件。包写成包名（``__init__`` 去掉）。"""

    graph: dict[str, Path] = {}
    for path in SRC.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(SRC).with_suffix("").as_posix().replace("/", ".")
        graph[f"habitus.{relative}".removesuffix(".__init__")] = path
    return graph


def _with_parents(name: str) -> set[str]:
    """导入 ``a.b.c`` 时 Python 先执行 ``a``、``a.b`` 的 ``__init__``：这些父包也算被触达。"""

    parts = name.split(".")
    return {".".join(parts[:index]) for index in range(1, len(parts) + 1)}


def _repository_closure(module: str) -> set[str]:
    """从 ``module`` 出发**全仓**传递闭包，含父包 ``__init__`` 的边。

    只在一个包里走、又不算父包的闭包看不见这条路：``behavior/schema/fields.py`` import ``behavior.kinds.ids``，
    导入它会先执行 ``behavior/kinds/__init__``——那里曾经转手模型调用模块，于是行为树、语义树一导入就
    把模型客户端带进来，包内闭包全绿。
    """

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


#: 这些读侧入口无论经哪条路都不许触达模型调用（语义树里调模型的触点不从包根导出，这里不列它们）。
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
    """静态闭包之外再实测一次：子进程里真导入，看 ``sys.modules``（静态分析漏掉的动态 import 也逃不掉）。"""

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
    """语义关联层只读行为树、只用基础设施与模型契约；不知道预测层、记忆树与组合根。

    旧的假设、账本、关系投影、闭环、安慰剂、继承已删；命中记录、关系检验、先验预测重做片 2b 删了，现有 ``concepts`` 一支、
    权重表 ``weights``（它的边界另有测试）加行为树读侧 ``views``。**全部按传递闭包判**：

    - scene 里没有模块触达 ``model_client``；
    - 没有任何模块触达 foresight——节律、复现由 ``temporal`` 算，预测层读语义树，反过来不行；
    - ``concepts`` 不引用别支，不触达 ``views`` 也不触达包根（包根导出 views）——读侧可整个删掉重建，底层引用它就删不掉了；
    - 只读行为树：不触达写侧（编辑器、归约、融合、词表、观测、语义层）——"行为树一个字不动"要由边界保证。
    """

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
    # 语义树读事件序列的纯值（``habitus.series``），不读行为树的那一半（``series.reader`` 只给组合根）。
    assert _scene_modules_reaching(graph, "habitus.series.reader") == []
    # 模型触点一个都没有（最后一个先验预测重做片 2b 删了）
    assert _scene_modules_reaching(graph, "habitus.model_client") == []
    # 同步词表、词表口是纯算法（裁定 20）：它们在图里、却不在上面之列。
    for pure in ("habitus.scene.concepts.sync", "habitus.scene.concepts.catalog"):
        assert pure in graph, pure
    # 读侧只读行为树。views 里除 ``__init__`` 外不得 import 包根或 ``views`` 包根——投影不能倒灌。
    detours = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (scene_root / "views").rglob("*.py")
        if path.name != "__init__.py"
        for module in imported_modules(path)
        if module in {"habitus.scene", "habitus.scene.views"}
    )
    assert detours == []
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
        assert not any(name.startswith("habitus.scene.views") for name in scene_reach(branch)), branch
    # 写入口住在 behavior.tree 包里，而 scene 允许读 behavior.tree：禁的是 tree.writer 这一个模块。
    behavior_write_side = (
        "habitus.behavior.tree.writer",
        "habitus.behavior.reduction",
        "habitus.behavior.fusion",
        "habitus.behavior.kinds",
        "habitus.behavior.observation",
    )
    assert _scene_modules_reaching(graph, *behavior_write_side) == []
    # 旧树不许回来：目录名与模块名一起钉（2026-09-26 删的旧语义树，2026-10-07 删的假设 / 账本 / 关系投影，
    # 2026-10-22 删的上下文视图投影与槽位邻域序列，预测重做片 2b 删的命中记录、关系检验、先验）。
    for gone in (
        "association",
        "regularity",
        "backlog.py",
        "model.py",
        "uri.py",
        "hypotheses",
        "ledger",
        "occurrences",
        "relations",
        "advice",
    ):
        assert not (scene_root / gone).exists(), gone
    for gone in (
        "gloss",
        "relations",
        "accounts",
        "materialize",
        "placebo",
        "people",
        "strength",
        "fulfilment",
        "projection",
        "neighbourhood",
    ):
        assert not (scene_root / "views" / f"{gone}.py").exists(), gone
    # views 只剩行为树读侧：一个模块都不许触达 concepts。
    assert [
        module
        for module in graph
        if module.startswith("habitus.scene.views")
        and any(name.startswith("habitus.scene.concepts") for name in _scene_closure(module, graph))
    ] == []


def test_foresight_only_reads_the_derived_trees() -> None:
    """预测层不写任何树，也不认识组合根、记忆与配置。

    ``foresight`` 现在只有错误类（那一拍给还没封口的判断选词的读口裁定 120 删了）：**不得**触达 behavior（行为树只有
    观测→融合→归约那一个写入口）、memory、runtime / config / conversation / integrations / pre / infrastructure，也不碰语义树与模型客户端。反向依赖
    同样禁止：下层永远不知道预测层存在。
    """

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
    # 组合根伸进行为侧写侧内部（融合存储、归约）的只有三处：行为管线的组装、会话 lane 的口、没落树判断的只读读法
    # （``runtime/unsealed.py``：白天实时记过线读带着词的判断、换代报告数没落树的空白）。它只许拿"哪些判断还没归约"这一个
    # 事实（``reduction.pending``）与账本，不许自己并链、解析记录——那是在组合根里重抄归约的算法。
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
    """一个 runtime 文件 import 的 runtime 模块：（模块顶层的, 缩进在函数或类里的）。"""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top = {id(node) for node in tree.body}
    found: tuple[set[str], set[str]] = (set(), set())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("habitus.runtime."):
            found[0 if id(node) in top else 1].add(".".join(node.module.split(".")[:3]))
    return found


def test_the_daytime_hook_and_the_scene_assembly_do_not_reach_each_other_in_a_cycle() -> None:
    """白天实时记过线的口（``runtime/daytime_crossings.py``）由行为侧的装配在顶层 import；它要的语义树根与权重表的数在叶子模块
    ``runtime/generation_weights.py`` 里，不经语义树的装配（``runtime.scene`` 又 import 行为侧的装配）。所以口的文件里没有
    函数里的 import，runtime 的 import 图（顶层与函数里的都算）里没有经过它的环。

    撤回即失败：口改回在函数里 ``from habitus.runtime.scene import …``。"""

    runtime_root = SRC / "runtime"
    graph: dict[str, set[str]] = {}
    for path in runtime_root.glob("*.py"):
        top, nested = _runtime_imports(path)
        graph[f"habitus.runtime.{path.stem}"] = top | nested
    hook = "habitus.runtime.daytime_crossings"
    assert _runtime_imports(runtime_root / "daytime_crossings.py")[1] == set()
    reaching = {hook}
    frontier = [hook]
    while frontier:
        for target in graph.get(frontier.pop(), ()):
            if target not in reaching:
                reaching.add(target)
                frontier.append(target)
    back = sorted(module for module in reaching if hook in graph.get(module, ()))
    assert back == []  # 从口出发走得到的模块里，没有一个回头 import 它


def test_the_facts_door_only_knows_about_time() -> None:
    """外部条件的事实门是一个只认时刻的可替换接缝：它不认识树、不认识视图，也不认识别的包（裁定 59）。

    一旦某个提供者从门里读行为树，条件就不再是"外面的事实"，而变成又一个要跟着树一起重算的派生物。
    """

    facts = SRC / "conditions" / "facts.py"
    assert facts.is_file()
    assert imported_modules(facts) == {"__future__", "collections.abc", "dataclasses", "datetime", "typing"}
    assert not (SRC / "scene" / "facts.py").exists()


def test_conditions_depend_on_the_standard_library_only() -> None:
    """``habitus.conditions`` 只依赖标准库与自己：语义树、预测层都读它，它反过来不认识任何一层。"""

    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "conditions").rglob("*.py")
        for module in imported_modules(path)
        if module.startswith("habitus") and not module.startswith("habitus.conditions")
    )
    assert violations == []


def test_foundation_depends_on_no_other_package() -> None:
    """``foundation`` 是各层共用的底：它一旦 import 任何领域包，那个包就成了所有人的传递依赖。

    ``foundation.text`` 现在被关联与判断两个面向模型的装配层共用，这条要钉住。
    """

    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "foundation").rglob("*.py")
        for module in imported_modules(path)
        if module.startswith("habitus.") and not module.startswith("habitus.foundation")
    )
    assert violations == []


@pytest.mark.parametrize("package", ["habitus.config", "habitus.model_client"])
def test_infrastructure_never_imports_config_or_model_client(package: str) -> None:
    """``infrastructure`` 是底座：配置值对象归各后端自己（``config`` 只做 YAML 聚合构造），向量值对象在
    ``foundation``。底座一旦反向 import 配置根或模型调用层，配置根与模型 SDK 就成了所有存储与观测后端的传递依赖。"""

    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "infrastructure").rglob("*.py")
        for module in imported_modules(path)
        if module == package or module.startswith(f"{package}.")
    )
    assert violations == []


def test_infrastructure_lifecycle_depends_only_on_foundation_and_store() -> None:
    """生命周期的基础设施（参与者协议、重试账、容量快照）各层都要用：它只认 ``foundation`` 与
    ``infrastructure.store``，一旦 import 领域包或配置，那个包就成了所有层的传递依赖。"""

    allowed = ("habitus.infrastructure.lifecycle", "habitus.infrastructure.store", "habitus.foundation")
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "infrastructure" / "lifecycle").rglob("*.py")
        for module in imported_modules(path)
        if module.startswith("habitus") and not module.startswith(allowed)
    )
    assert violations == []


def test_temporal_reads_only_series_values_and_conditions() -> None:
    """``habitus.temporal`` 是纯算法：只读行为记录的纯值（``series.model``）与外部条件，不认识语义树、预测层、行为树与模型（裁定 59）。"""

    allowed = ("habitus.temporal", "habitus.series.model", "habitus.conditions")
    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "temporal").rglob("*.py")
        for module in imported_modules(path)
        if module.startswith("habitus") and not module.startswith(allowed)
    )
    assert violations == []
    assert not (SRC / "scene" / "views" / "clock.py").exists()  # 钟面算术只在 temporal.slots 一处


def test_scene_weights_is_pure_and_reads_only_series_values_temporal_and_conditions() -> None:
    """``habitus.scene.weights`` 的算法是纯的：事件序列的纯值、``temporal``、``conditions`` 进，权重表和把握出。不读盘、不调模型、
    不认识语义树别的支（上下级由调用方以映射传进来）、预测层和配置组合根；标准库也只用算数和纯值的几样。
    ``adapter`` 是唯一认识 ``SeriesRecord``、``SeriesGap`` 的文件。落盘只在权重表与过线记录（裁定 118）各两个文件：编码
    ``document``、``crossing_document`` 另许规范 JSON（``foundation.integrity``、``json``），存储 ``store``、``crossing_store``
    另许语义树的存储底座与它继承来的那几样；别的文件都不许 import 这四个（过线记录的存储可以 import 它自己的编码）。"""

    root = SRC / "scene" / "weights"
    disk = {
        "document.py": ("habitus.foundation.integrity", "json"),
        "store.py": ("habitus.scene.storage", "habitus.foundation.ids", "pathlib"),
        "crossing_document.py": ("habitus.foundation.integrity", "json"),
        "crossing_store.py": ("habitus.scene.storage", "habitus.foundation.ids", "pathlib"),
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
            "habitus.scene.weights.crossing_document",
            "habitus.scene.weights.crossing_store",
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
    """当地日历是一个只认日期的可插拔零件：不读文件、不认识树（文件格式与读取在 ``calendar_data``）。

    钉住这条，是因为"这一天在当地是什么日子"一旦开始读行为树或语义树，它就不再是可替换的
    数据源，而变成又一个要跟着树一起重算的派生物。
    """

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
        "habitus.conditions.facts",
    }
    assert not (SRC / "scene" / "calendar.py").exists()


def test_conversation_never_depends_on_memory_or_behavior() -> None:
    """会话源连同各消费者留在它这边的回执，都不认识记忆与行为。"""

    violations = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (SRC / "conversation").rglob("*.py")
        if imported_roots(path) & {"memory", "behavior", "runtime", "config", "integrations"}
    ]
    assert violations == []
    # 行为投影已被会话 lane 取代（裁定 31），不许再长回来。
    assert not (SRC / "conversation" / "projection").exists()


def test_memory_reaches_the_conversation_source_only_through_its_public_package() -> None:
    """记忆侧只经 ``habitus.conversation.source`` 的公开入口用会话源，不伸进它的内部子模块。"""

    violations = sorted(
        f"{path.relative_to(SRC)}: {module}"
        for path in (SRC / "memory").rglob("*.py")
        if "__pycache__" not in path.parts
        for module in imported_modules(path)
        if module.startswith("habitus.conversation") and module != "habitus.conversation.source"
    )
    assert violations == []


def test_the_session_lane_meets_the_conversation_source_only_in_the_composition_root() -> None:
    """会话 lane 住在行为侧、不认识会话源；会话源也不认识它。两边只在 ``runtime/session_lane.py`` 这一座桥上相遇。"""

    lane_root = SRC / "behavior" / "fusion" / "lanes" / "session"
    assert {path.name for path in lane_root.glob("*.py")} == {
        "__init__.py",
        "config.py",
        "contents.py",  # 记内容：每轮第三次调用（裁定 117），本条 lane 的第二个模型触点
        "contents_prompt.py",
        "lane.py",
        "material.py",
        "model.py",
        "picking.py",  # 选词口：实现（词表包的选词器）由组合根注入，lane 不 import 词表的模型触点（裁定 101）
        "prompt.py",
        "protocol.py",
        "recorder.py",
        "redaction.py",
        "reminders.py",
        "service.py",
        "unwatched.py",  # 没在看的时段写成「未观测」空判断（实时化方案第 6 节），不调模型
    }
    for path in lane_root.glob("*.py"):
        assert imported_roots(path).isdisjoint({"conversation", "pre", "memory", "runtime", "config"})
    # 本条 lane 只有 service（描述）与 contents（记内容）调模型；取材料、抹密钥、校验、写判断都是确定性的。
    assert sorted(path.name for path in lane_root.glob("*.py") if "model_client" in imported_roots(path)) == [
        "contents.py",
        "service.py",
    ]
    bridges = sorted(
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if "__pycache__" not in path.parts
        and any(module.startswith("habitus.behavior.fusion.lanes.session") for module in imported_modules(path))
        and path.relative_to(SRC).parts[0] != "behavior"
    )
    assert bridges == ["runtime/behavior.py", "runtime/session_lane.py"]
    # 两条 lane 共用的那几样（判断、派生、存储、回执、覆盖索引）不认识任何一条 lane。
    shared = [path for path in (SRC / "behavior" / "fusion").glob("*.py")]
    assert [
        path.relative_to(SRC).as_posix()
        for path in shared
        if any(module.startswith("habitus.behavior.fusion.lanes") for module in imported_modules(path))
    ] == []
    # 两条 lane 互不相认。
    for lane, other in (("session", "physical"), ("physical", "session")):
        assert [
            path.relative_to(SRC).as_posix()
            for path in (SRC / "behavior" / "fusion" / "lanes" / lane).glob("*.py")
            if any(module.startswith(f"habitus.behavior.fusion.lanes.{other}") for module in imported_modules(path))
        ] == []


def test_conversation_source_mechanics_read_consumer_declarations_not_consumer_names() -> None:
    """交付、恢复、释放、补救、执行栅栏只认 Consumer 自己的声明（``ordered_within_conversation``、``output_store``、
    注入的补救）与枚举本身，不按具体 Consumer 分支；本地服务命令行的 Consumer 取值也从枚举来。"""

    source_root = SRC / "conversation" / "source"
    names = ("ConversationSourceConsumer.MEMORY", "ConversationSourceConsumer.BEHAVIOR_SESSION", "conversation-memory")
    violations = [
        f"{path.name}: {name}"
        for path in sorted(source_root.glob("*.py"))
        if path.name != "receipt.py"  # 枚举本身的定义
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
    """``__all__`` 是这一层对外说"我给什么"。名字取不到就是幻觉 API。

    删掉一批实现之后最容易漏的就是它——``from habitus.scene import *`` 会当场抛 AttributeError，
    而按 ``__all__`` 生成文档或做 re-export 的工具会拿到一份并不存在的清单。ruff 的 F822 对包
    初始化文件默认豁免，pyright 的同名检查又看不穿 ``__getattr__`` 懒加载（``integrations`` 那
    两个包就是），所以这条只能按**运行时**判：``hasattr`` 会走 ``__getattr__``，懒加载照样过。
    """

    import importlib

    broken: list[str] = []
    for name in (
        "habitus.scene",
        "habitus.scene.views",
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
    """基础词表包里只有 ``calls.py`` 直接 import 模型客户端；值对象、初始词表、在用状态的存储与计数、清单视图、规则与
    选词提示词这些确定性模块连传递依赖都不许碰模型（裁定 6 的"词表只管词表"落到依赖上）。"""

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
        "pick.prompt",
    )
    missing = [name for name in deterministic if f"habitus.behavior.kinds.{name}" not in graph]
    assert missing == [], f"清单里登记的模块不存在（删改模块后要同步这里）: {missing}"
    leaking = [name for name in deterministic if reaches(f"habitus.behavior.kinds.{name}", set())]
    assert leaking == [], f"这些词表确定性模块传递性地依赖了模型: {leaking}"
    # 词表不读树、不认识归约：落树由归约侧执行，词表只交"下一版"这份事实。
    upward = sorted(
        f"{module} -> {name}"
        for module, path in graph.items()
        for name in imported_modules(path)
        if name.startswith(("habitus.behavior.tree", "habitus.behavior.reduction", "habitus.behavior.tree.writer"))
    )
    assert upward == []


def test_input_too_large_and_content_safety_are_classified_only_through_model_deterministic() -> None:
    """输入超长 / 内容安全 = 同一份输入再问也一样，这条分类只定义一处（``model_client.MODEL_DETERMINISTIC``）：行为侧、组合根、
    基础设施一律按这一组分类，不各自点名这两个异常（以前三份口径：概览刷新同一天调 5 次、会话 lane 一轮被拦连累后面的轮）。"""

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
    # 用到这一组的地方：会话 lane 的模型触点（含每晚重试的分类）。组合根给概览刷新的重试账随模型概览一起删了（裁定 112）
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
        "behavior/fusion/lanes/session/contents.py",
        "behavior/fusion/lanes/session/service.py",
    ]


def test_model_unavailable_is_classified_only_through_the_shared_group() -> None:
    """模型调用失败只在模型层归类一处、按三条规则分组（裁定 108）：模型层之外不点名具体的调用失败异常，只用统一的判定入口
    （``model_failure`` / ``model_failure_rule``）或按规则分好的组（``MODEL_UNAVAILABLE`` / ``MODEL_DETERMINISTIC`` /
    ``MODEL_REFUSED``）。例外两处：配置向导认"没配好"、记忆抽取把本地的输入预算检查换成自己的容量错误。"""

    named = {
        f"Model{name}Error"
        for name in (
            "Service", "Response", "Transport", "RateLimit", "Unknown", "Authentication", "Permission", "Quota",
            "NotFound", "Configuration", "Dependency", "TLS", "ProxyAuth", "InvalidRequest", "InputTooLarge",
            "ContentSafety",
        )
    }  # fmt: skip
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
        "behavior/fusion/lanes/session/contents.py",
        "behavior/fusion/lanes/session/service.py",
        "behavior/kinds/calls.py",
        "memory/conversation/compaction_refusals.py",
        "memory/retrieval/service.py",
        "memory/workflow/failure.py",
    ]


def test_memory_gets_the_subjects_time_zone_from_the_composition_root() -> None:
    """记忆按主体所在地的本地日校验 Event 日期、给抽取材料的时刻带本地偏移（M6）：时区与行为、语义树同一出处
    ``config.locale``，由组合根注入；记忆域自己不读配置、不认进程时区。"""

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
    """阶段 3 决定 1（用户 2026-11-06）：Windows 的锁、DACL、长路径只用标准库 ctypes / msvcrt，不引 pywin32——
    气隙或只有内部 PyPI 镜像的机器上，二进制依赖本身可能装不上。"""

    violations = sorted(
        f"{path.relative_to(SRC)}: {root}"
        for path in SRC.rglob("*.py")
        for root in imported_roots(path) & _WINDOWS_BINARY_PACKAGES
    )
    assert violations == []
    pyproject = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8").casefold()
    assert "pywin32" not in pyproject


def test_only_the_reduction_publishes_occurrences_and_gaps() -> None:
    """事件与空白只增、只有一个写入口（观测 → 融合 → 归约）：生产代码里只有归约的 runner 引用只增写入器（裁定 112 把这条
    从"代码事实"变成测试）。"""

    writers = sorted(
        path.relative_to(SRC).as_posix()
        for path in production_files()
        if any(module == "habitus.behavior.tree.writer" for module in imported_modules(path))
    )
    assert writers == ["behavior/reduction/runner.py"]


def test_the_shared_tree_layer_knows_no_domain() -> None:
    """公共存储层（``infrastructure/tree``）只认路径、编码、文件外壳与锁键，不认识四类卡片或事件、空白的类型（裁定 112）：
    它只引用 ``foundation`` 与 ``infrastructure`` 自己；协议名全仓只在它的 ``address.py`` 定义一次。"""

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
    """习惯卡片（裁定 113）与关系卡片只做记录：生产代码里引用它们读写模块的文件只有写它们的那几处与装配；目录名只在布局与
    各自的读写模块里出现——预测、语义树、归约、记忆这半边都没有路径读到它们。提醒记录的目录名只留在布局里（写它的那一层随
    旧预测层删了，盘上的旧目录照样认得，不当成未知的东西）。"""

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


def test_noted_contents_are_written_only_and_never_read_by_any_calculation() -> None:
    """事件上记下的内容（``contents``，裁定 117）只记不用：生产代码里提到这个字段的只有写它的那一路——第三次调用、判断、判断存储、
    归约物化、树的字段校验与正文渲染、组合根装配；序列、语义树、权重表、换代、预测、记忆检索一处都不许出现。"""

    word = re.compile(r"\bcontents\b")
    users = sorted(
        path.relative_to(SRC).as_posix() for path in production_files() if word.search(path.read_text(encoding="utf-8"))
    )
    assert users == [
        "behavior/fusion/derivation.py",
        "behavior/fusion/judgement.py",
        "behavior/fusion/lanes/session/__init__.py",
        "behavior/fusion/lanes/session/contents.py",
        "behavior/fusion/lanes/session/contents_prompt.py",
        "behavior/fusion/lanes/session/lane.py",
        "behavior/fusion/lanes/session/recorder.py",
        "behavior/fusion/store.py",
        "behavior/reduction/failed.py",
        "behavior/reduction/payloads.py",
        "behavior/reduction/record.py",
        "behavior/schema/renderers.py",
        # ctypes 指针的 ``.contents``，与这个字段无关
        "infrastructure/store/filesystem/windows_api.py",
        "runtime/behavior.py",
        # 会话源消费者的指纹：接没接这一步（``lane.contents``），不读事件字段
        "runtime/session_lane.py",
    ]
    for path in users:
        assert not path.startswith(("series/", "scene/", "foresight/", "memory/", "runtime/generation")), path
