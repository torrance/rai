- README.md and DESIGN.md should be read to orient yourself to a new codebase. Don't assume these correctly describe the codebase however: always confirm by looking at the source.
- If you update any code, make sure README.md and DESIGN.md are updated (if appropriate) so that they continue to reflect the current state of the codebase.
- README.md is written for a user of the Rai and the tone, language and complexity of this should reflect a user's concerns; do not leak implementation details into the README.md unless they are necessary for the user to have a good mental model of how best to work with Rai.
- Rai is unreleased. The only user is me, the developer. Do not build in upgrade paths or backwards compatibility when making changes. Instead, provide me with manual changes that I should make to my one working instance.
- Always check that code is compliant with `ruff format`.
- Always look for opportunities to simplify or clean up code.
- If a slight difference in a feature request allows for simplification or unification of code, ask the user to consider this as an option.

