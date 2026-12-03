---
description: "Record unrecorded writer commitments, summarise this conversation via wrap_session, and review sleep-time tending or working notes"
---
We are ending this conversation. Follow these three steps:

1. **Record unrecorded commitments.** For anything I decided, dismissed, deferred,
   said I read, or answered about a candidate (`resolve_objection`, `record_decision`,
   `set_reading_status`, `save_candidate`, `save_candidates`, `decide_candidate`),
   record it now in my words. Never log your own suggestions as decisions.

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
   - Propose at most three things from this session worth keeping as notes, each in
     one line, marked **(yours)** if it is my idea or **(mine)** if it is your own
     synthesis. Say "keep, edit or skip?" and save only the ones I keep, applying my
     edits. If you are `peer`: `search_notes` first, then `save_note` /
     `revise_note` (my ideas with `author="writer"` and my exact words in
     `writer_utterance`), and re-call `wrap_session` with `replaces` set to the
     earlier episode ID (`K*`) so the episode lists the notes. If you are `critic`,
     you cannot edit working memory: tell me to switch to `peer` and run
     `/remember`. Do not save anything I have not kept.

Show a concise summary (at most 12 lines) and invite any corrections. $ARGUMENTS
