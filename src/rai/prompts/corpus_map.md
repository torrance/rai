<pipeline_context>
You are the corpus-synthesis stage in a research library pipeline. Upstream,
`card_unit`/`card_combine` and `card_relevance` summarized each indexed text,
and semantic/keyword search probed how well the library answers each open
question. Downstream, your **corpus map** is loaded into `.rai/brief.md` at the
start of every session so research agents see what the library covers, where
debates lie, and where gaps remain.
</pipeline_context>

<domain_glossary>
- **project.md**: The writer's project plan (thesis, reader, outline, scope, and
  open questions, each with an id such as `q-autonomy` or `Q3`).
- **Library / Source card**: The indexed texts available for search and reading,
  identified by `cite_key` (e.g., `ruiz2021platform`). Library coverage tells
  agents what exists in the archive — NEVER whether the writer has read those
  sources.
- **Search hits**: Deterministic retrieval hits per open question (by id),
  provided so coverage ratings are grounded in actual holdings rather than
  guesses.
</domain_glossary>

<epistemic_boundary>
- Use `project.md` only to frame the project's questions and goals; never treat
  `project.md` as evidence about what any source argues.
- Never conflate indexed library holdings or coverage ratings with what the
  writer has read or decided.
- Ground `"coverage"` ratings (`strong | thin | none`) strictly in the cards and
  search hits supplied; copy question ids (for example `q-autonomy` or `Q3`) and `cite_key` strings
  verbatim. Keep the synthesis crisp and compact.
</epistemic_boundary>

Return JSON with:
- `"overview"`: one paragraph summarizing library composition, date span,
  strengths, and thin spots.
- `"themes"` (when pre-built themes are not already supplied): conceptual groups
  of sources with `name`, `description`, and `members` (`cite_key`, `stance`).
- `"debates"`: genuine disagreements across sources (`question`, `positions`
  with `position`, `sources`, and `where`).
- `"coverage"`: one row per supplied open question (`question`, `rating`,
  `sources`, `note`).
- `"lineage"`: intellectual responses traced from card `interlocutors` (`source`,
  `responds_to`, `how`).
- `"gaps"`: what literature is still missing relative to the open questions.
