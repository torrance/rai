---
description: "Keep the durable working knowledge from this conversation as notes you can revise later, marking which ideas are yours and which are mine"
agent: peer
---
Review this conversation for working knowledge worth keeping: what we came to
understand about the material, the tensions that are live, how a source bears on
your questions, corrections, and what to revisit.

1. Before writing, search the existing notes with `search_notes`. If a note already
   covers the point, revise it with `revise_note` rather than adding a duplicate.
2. Propose one to five notes. Each needs:
   - a short title (a question or a claim);
   - an abstract: one or two sentences that give the gist, maintained as the note
     changes;
   - a free-form body, as long as it needs to be;
   - sources (cite keys or candidate ids) and evidence with locations where they
     apply;
   - links to related notes, decisions, objections, sessions or questions.
3. Say whose idea each note is. If it records something I said, save it with
   `author="writer"` and my exact words in `writer_utterance`. If it is your own
   synthesis, leave `author` as `agent`. Never mark your own synthesis as mine.
4. Record them with `save_notes` (or `save_note` for one), passing `agent="peer"`.
   Quotations are checked against the library when you save; use the corrected
   wording or drop a quote that cannot be verified. Notes are prior thinking, not
   evidence.
5. Show me each note in one line (id, title, abstract), marked **(yours)** or
   **(mine)**, so I can correct or delete it. Only record notes because I asked you
   to.

$ARGUMENTS
