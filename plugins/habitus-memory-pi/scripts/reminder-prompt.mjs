// Pi 路径 Y 提醒指令渲染（委托共享 reminder-prompt.mjs，保留 Pi 专属自然改写 + 强制 id=request_id 能力配置）。

import { renderPathYReminderInstruction } from "./shared/reminder-prompt.mjs";

export function renderPiReminderInstruction(reminders, questionTool) {
  return renderPathYReminderInstruction(reminders, {
    questionTool: questionTool || "ask_user",
    supportsQuestionId: true,
    allowNaturalQuestion: true,
    supportsHeader: false,
    supportsDescription: true,
  });
}
