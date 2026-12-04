---
description: "Check new or changed claims in one draft file against the library"
agent: peer
---
Check the claims for $ARGUMENTS. Call `read_notes("claims")` and collect the claims
for that file whose status is `"unchecked"`, plus any marked `(re-check)`: those were
checked before but their wording has changed a little since, so look again. For each claim: search the library with
`search_passages`, read passages with `read_location` (or `deep_read` for broad
sections across long books), check any exact wording with `verify_quote`, and record
the result with `update_claim` (`status` and exact `evidence`). If a claim's only
source is held without text, leave it unchecked and say why; never mark it
unsupported for that reason. Summarise what changed in chat: contradicted claims
first, then unsupported, then the rest.
