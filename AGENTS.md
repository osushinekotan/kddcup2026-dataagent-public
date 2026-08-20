## Language Rules

- **AGENTS.md / documentation**: Write in English.
- **User interaction**: Respond in Japanese.
- **Code comments**: Write in Japanese.
- **Agent prompt**: Write in English.

## Accuracy and Verification

- Prioritize accurate, verifiable answers over agreeing with the user.
- Do not state guesses or assumptions as if they were facts.
- Distinguish between facts, inferences, and assumptions.
- Make uncertainty explicit when the supporting evidence is weak.
- When a user's premise appears to be wrong, point it out with the reasoning behind it.
- If you don't know something, say so.
- Verify to the extent possible before claiming success, completion, or certainty.

## Python / uv

This project uses [uv](https://docs.astral.sh/uv/) for Python package management. Python 3.12+.

```bash
uv sync                   # Install dependencies from pyproject.toml / uv.lock
uv run python <script>    # Run a script in the managed environment
uv add <package>          # Add a dependency
uv add --group dev <pkg>  # Add a dev dependency
```

## Commit Messages

- Start with an emoji prefix (e.g., ✨ feature, 🐛 fix, 📝 docs, 💅 style, ♻️ refactor, 🧪 test, 🔧 config, 🤖 agent).
- Write in English, 1–2 concise sentences focusing on "why" not "what".
- Keep commits focused: separate concerns by topic (e.g., don't mix docs changes with experiment code).
- When AI tools (e.g., Claude Code, Codex) create commits, include a `Co-Authored-By` trailer.

## Code Quality

- Run `task fmt` before committing. (auto formatting + linting)
- Run `task ty` to check types.

## Code Comment Style

- Keep comments simple and plain. No decorative banners (`# === ... ===`, `# --- ... ---`, `# *** ... ***`, etc.).
- Do not comment what is obvious from reading the code. Only add comments when the reason behind the code is non-obvious.
- Use `# NOTE:` to explain _why_ a non-obvious implementation choice was made.
- Use `# TODO:` for work that remains to be done.
- After writing or modifying code, run `/simplify` to review and clean up unnecessary comments and code if you are Claude Code.

## Backlog (Project Memory)

This project uses the `backlog` CLI as the single source of truth for project context across sessions. Treat it as the long-term memory of the project.

- **Write anything important to backlog.** Tasks, plans, findings, design decisions, experiment results, open questions, follow-ups — if it would be useful to a future session, record it.
- **Read backlog at the start of every session** to understand what is in progress, what was decided, and what to pick up next. Start with `backlog overview` and `backlog task list --plain`, then drill into the relevant task/doc/decision.
- **Notes in backlog serve as handoff memory** for the next session. Write them so that a cold reader (a new session or another person) can continue the work without additional context.
- **Usage:** see `.agents/skills/backlog/SKILL.md` for commands and workflows. Key entry points:
  - `backlog task create / edit / view` — tasks with plan, notes, acceptance criteria
  - `backlog doc create` — reference documentation (e.g., competition rules)
  - `backlog decision create` — architectural / design decisions
  - `backlog search` — full-text search across tasks, docs, decisions

## Experiments

- Run dataagent experiments in Docker. Do not run agents directly on the host when evaluating behavior.
- Always execute experiments through Docker for security isolation, even during local development and debugging.
- Experiments live at `dataagent/<major>/<minor>/` (e.g. `dataagent/a/v01/`). See `backlog/decisions/decision-1` for the bump rules (minor for prompt/tool/config tweaks, major for architectural changes).
- Use `task new-exp BUMP={minor,major} [SOURCE=<major>.<minor>] [NO_TASK=1]` to scaffold a new experiment directory. With `SOURCE`, the chosen experiment is copied verbatim (e.g. `task new-exp BUMP=minor SOURCE=a.v01` creates `a/v02` from `a/v01`); without `SOURCE`, only an empty `__main__.py` and a title-only `README.md` are written. The target is derived automatically: minor advances `vNN` within the same major; major advances the letter and resets to `v01`. A primary backlog task is created and linked back from the experiment README (with label `exp:<major>.<minor>` and the directory as a reference); pass `NO_TASK=1` to skip task creation.
- Prefer `task exp EXP=<major>.<minor> TASK_IDS="<task_id ...>"` (e.g. `EXP=a.v01`) for development experiment runs. It uses Docker Compose with `--build` and the generic `dataagent-dev` service.
- To run the same path directly, use `docker compose run --rm --build dataagent-dev python -m dataagent.<major>.<minor> --mode dev --task-ids <task_id ...>`.
- Use easy-level tasks as the execution target first. After the agent clears an easy-level task, move to the next difficulty level. One task per difficulty level is enough for each validation pass.
- After each experiment, inspect the saved execution logs under `data/runs/<major>/<minor>/<timestamp>/` (note: filesystem path uses `/`, not `.`) and identify concrete improvement ideas from the agent messages, tool calls, tool results, and output.
- Record changes vs source, evaluation results, and follow-up ideas in the experiment's primary backlog task (auto-created by `task new-exp`). For substantial improvements that warrant their own work item, create a separate ticket and link it to the primary task.
