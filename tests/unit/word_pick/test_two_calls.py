"""会话一支每轮只调两次模型（描述、选词），判断记录与落树的事件上没有"记下的内容"那一栏（裁定 126）。

经真实组合根 ``build_runtime`` 记一轮，模型是确定性替身。替身对描述、选词以外的任何调用都答一份合格的空清单：
要是还有第三次调用，它会被记下、判断和事件上也会多出那一栏。所有对话都是造的。
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from habitus.behavior.fusion.lanes.session import SessionMessage, SessionMessageRole, TurnDisposition, split_turns
from habitus.behavior.model import BehaviorKind
from habitus.model_client import ModelResponse
from tests.unit.word_pick.site import Router, Word, at, config, runtime_of

DAY = date(2026, 4, 13)


class _AnswersAnyThirdCall(Router):
    """描述、选词照 ``Router``；别的调用答 ``{"contents": []}``（旧的第三次调用认它是"记了、这一轮没有"）。"""

    async def complete_async(self, prepared: Any) -> ModelResponse:
        response = await super().complete_async(prepared)
        if self.calls[-1].kind != "other":
            return response
        return ModelResponse(
            content='{"contents": []}', model=self.model, provider=self.provider_name, finish_reason="stop"
        )


def test_a_turn_costs_two_model_calls_and_nothing_extra_is_stored(tmp_path: Path) -> None:
    router = _AnswersAnyThirdCall()
    router.pick_default = Word("s-k0002")
    runtime, _ = runtime_of(config(tmp_path), router)
    try:
        session = runtime.components.behavior.session
        moment = at(DAY, 9)
        (turn,) = split_turns(
            "conv-1",
            [
                SessionMessage(0, moment, SessionMessageRole.PROMPT, "帮我写本周周报，周五前要交"),
                SessionMessage(1, moment + timedelta(minutes=1), SessionMessageRole.COMPLETION, "好的，写好了。"),
            ],
        )
        (outcome,) = asyncio.run(session.fusion.consume((turn,)))
        assert outcome.disposition is TurnDisposition.RECORDED
        assert [call.kind for call in router.calls] == ["describe", "pick"]

        (stored,) = [dict(item) for item in session.judgements.list()]
        assert stored["schema_version"] == "behavior_judgement_v5"
        assert "contents" not in stored

        asyncio.run(session.reduction_runner.run_once())
        tree = session.tree
        (document,) = [tree.read(address) for address in tree.list_addresses(BehaviorKind.OCCURRENCE)]
        assert document.fields["kind_token"] == "s-k0002"
        assert "contents" not in document.fields
        assert "压在他身上" not in document.markdown_body
    finally:
        asyncio.run(runtime.close())
