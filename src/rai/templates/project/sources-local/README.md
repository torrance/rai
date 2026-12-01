# Local sources

Your own notes, transcripts or interviews that aren't in Zotero. Supported:
.pdf .epub .html .md .txt. For each file you can add a sidecar named
`<file>.yaml`, e.g. `interview-04.md.yaml`:

    title: Interview with a delivery rider
    authors: [Your Name]
    year: 2026
    cite_key: interview04
    role: writer_notes

`role` says what the file is: `writer_notes` for your own writing (your notes,
fieldwork jottings, thinking-aloud), which agents then treat as your words rather
than a source's; or `primary`, `secondary` or `theory`. Leave it out for an
ordinary source.

Then run `rai ingest --local` (or `rai refresh`).
