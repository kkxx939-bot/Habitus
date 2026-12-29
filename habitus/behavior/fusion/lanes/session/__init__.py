"""会话 lane 的融合：读一轮对话，写一条"这一轮在做什么"的判断。"""

# TODO(BHV-SESSION-LANE-001): 挡不住脚本调起的会话；人一开口时服务不知道这一轮开始了。

from habitus.behavior.fusion.lanes.session.config import SessionLaneConfig
from habitus.behavior.fusion.lanes.session.lane import SessionLane, TurnDisposition, TurnHandler, TurnOutcome
from habitus.behavior.fusion.lanes.session.material import render_turn, split_turns
from habitus.behavior.fusion.lanes.session.model import SessionMessage, SessionMessageRole, SessionTurn
from habitus.behavior.fusion.lanes.session.picking import NOTICE_DESCRIPTION, TurnPick, TurnPicker
from habitus.behavior.fusion.lanes.session.prompt import (
    SESSION_PROMPT_VERSION,
    SESSION_SYSTEM_PROMPT,
    TurnDescription,
    assemble_description,
    session_json_schema,
)
from habitus.behavior.fusion.lanes.session.protocol import SESSION_PROTOCOL
from habitus.behavior.fusion.lanes.session.recorder import SESSION_FUSION_VERSION, SessionTurnRecorder, session_observer
from habitus.behavior.fusion.lanes.session.redaction import redact
from habitus.behavior.fusion.lanes.session.reminders import (
    AnsweredQuestion,
    NoReminders,
    PendingReminder,
    ReminderFeedback,
    ReminderResponse,
    ScopedReminderFeedback,
)
from habitus.behavior.fusion.lanes.session.service import DescribedTurn, SessionTurnDescriber
from habitus.behavior.fusion.lanes.session.unwatched import SessionUnwatchedRecorder, UnwatchedVerdict, judge_unwatched

__all__ = [
    "NOTICE_DESCRIPTION",
    "SESSION_FUSION_VERSION",
    "SESSION_PROMPT_VERSION",
    "SESSION_PROTOCOL",
    "SESSION_SYSTEM_PROMPT",
    "AnsweredQuestion",
    "DescribedTurn",
    "NoReminders",
    "PendingReminder",
    "ReminderFeedback",
    "ReminderResponse",
    "ScopedReminderFeedback",
    "SessionLane",
    "SessionLaneConfig",
    "SessionMessage",
    "SessionMessageRole",
    "SessionTurn",
    "SessionTurnDescriber",
    "SessionTurnRecorder",
    "SessionUnwatchedRecorder",
    "TurnDescription",
    "TurnDisposition",
    "TurnHandler",
    "TurnOutcome",
    "TurnPick",
    "TurnPicker",
    "UnwatchedVerdict",
    "assemble_description",
    "redact",
    "render_turn",
    "session_json_schema",
    "judge_unwatched",
    "session_observer",
    "split_turns",
]
