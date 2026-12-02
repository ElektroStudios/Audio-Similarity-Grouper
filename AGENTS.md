# Audio Similarity Grouper

## Mandatory Project Skill

Always use the `audio-similarity-grouper` skill when
developing, reviewing, modifying, refactoring, testing,
documenting or releasing this application.

### Agent-specific skill resolution

Load the skill from the directory appropriate to the
current agent environment:

- OpenAI Codex:
  `.agents/skills/audio-similarity-grouper/SKILL.md`

- Anthropic Claude:
  `.claude/skills/audio-similarity-grouper/SKILL.md`

- Other agents:
  Prefer their native skill discovery mechanism.
  Otherwise, use the `.agents/skills/` version.

Load only one version of the skill.
Do not merge or simultaneously load provider-specific
versions of the same skill.

Resolve all reference documents and scripts relative
to the selected skill directory.

## General Requirements

- Preserve existing functionality and avoid regressions.
- Repository-specific conventions take precedence over
  general-purpose coding skills.
- Explicit user instructions take precedence over skill defaults.
- Never commit or push changes unless explicitly authorized.
- Report actual verification results and limitations.
- Never claim that unexecuted tests have passed.
