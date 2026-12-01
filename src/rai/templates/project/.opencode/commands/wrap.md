---
description: "Record unrecorded writer commitments, summarise this conversation via wrap_session, and review sleep-time tending or working notes"
---
We are ending this conversation. Follow these three steps:

1. **Record unrecorded commitments.** For anything I decided, dismissed, deferred,
   said I read, or decided about a candidate (`resolve_objection`, `record_decision`,
   `set_reading_status`, `decide_candidate`), record it now in my words. Never log
   your own suggestions as decisions.

2. **Summarise the conversation** by calling `wrap_session` (strictly covering this
   session):
   - `title`: 3-8 words naming the session's main topic (for example "Deactivation
     and rider autonomy"), so sessions can be told apart later.
   - `discussed`: 3-8 plain sentences in chronological order, citing IDs (`O12`,
     `C3`, `D4`, `K5`) and report paths where applicable.
   - `understandings`: new insights, connections, or corrections that emerged
     (omit decisions; leave empty if none). Give each as
     `{"text": "...", "author": "writer"}` for my idea or `{"text": "...",
     "author": "agent"}` for yours, so mine are kept as mine.
   - `left_off`: where we stopped, planned next steps, and any open question.
   - `reports`: paths created/updated under `reports/` during this session.
   - `notes`: any `K*` working-memory node IDs created or revised during the session.
   - `agent`: your agent name (`peer` or `critic`).

3. **Report staged tending and check whether anything else should be remembered.**
   - `wrap_session` automatically triggers sleep-time tending analysis when needed and
     returns any `pending_tend` count. If proposals were staged, mention how many are
     waiting and offer `/tend`.
   - Ask briefly: "Anything else to capture in working memory before we close?" Do NOT
     create a `K*` node unless I ask. If I ask (and you are `peer`), search existing
     notes first with `search_notes`, save/revise via `save_note`/`revise_note`, and
     re-call `wrap_session` with `replaces` set to the earlier episode ID (`K*`).
     (`critic` cannot edit working memory and should tell the writer to switch to
     `peer` if needed.)

Show a concise summary (at most 12 lines) and invite any corrections. $ARGUMENTS
