"""一支的下游管线（裁定 102：两条 lane 各一整套）：这一支的行为部件、语义树、换代的那一眼与模型队列。换代那一眼由这一支的
归约循环带动（``runtime.behavior_loop``，裁定 121）。

代码一套，按支各装一份、各用各的根（``<scene_root>/<lane>``）。两支只共用模型队列的常驻 worker（每一轮依次做两支，会话在前）、
当地日历与提醒出口（出口只有宿主里的会话一个，账按支记）。
"""

from __future__ import annotations

from dataclasses import dataclass

from habitus.runtime.behavior import BehaviorRuntimeComponents
from habitus.runtime.generation_runner import GenerationRunner
from habitus.runtime.model_queue import ModelQueue
from habitus.runtime.scene_night import SceneNightlyRun


@dataclass(frozen=True)
class ScenePipeline:
    behavior: BehaviorRuntimeComponents
    scene: SceneNightlyRun
    #: 这一支换代的那一眼（这一支的归约循环每一轮归约之后调它）。
    generation: GenerationRunner
    queue: ModelQueue

    def __post_init__(self) -> None:
        """实例同一性：这一支的换代、队列读的都是这一支的行为树与写锁。接错了进程照常、健康全绿，一处都不报错。"""

        generation = self.generation.generation
        tree = self.behavior.tree
        if generation.behavior_tree is not tree or self.scene.behavior_tree is not tree:
            raise ValueError(f"the {self.lane} generation must read the {self.lane} behaviour tree")
        if generation.scene is not self.scene or self.queue.scene is not self.scene:
            raise ValueError(f"the {self.lane} generation and model queue must work on the {self.lane} scene")
        if self.queue.lane != self.lane:
            raise ValueError(f"the {self.lane} branch must drive its own model queue")
        # 语义树写锁两边必须是同一把：各持各的话，换代读语义树时队列照写
        if self.queue.scene_lock is not generation.scene_lock:
            raise ValueError("the model queue and the generation must share one scene write lock")

    @property
    def lane(self) -> str:
        return self.behavior.lane.value


__all__ = ["ScenePipeline"]
