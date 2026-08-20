---
name: prompt-improvement
description: Use when improving, reviewing, or rewriting agent prompts in this repository, especially data-analysis prompts that interact with tools, harness normalization, output schemas, runtime context, or benchmark scoring.
---

# Prompt Improvement

Use this skill for prompt changes where correctness depends on the contract between the prompt, tools, runner, output schema, and evaluator. Keep the prompt general, agent-facing, and tied to actual implementation behavior.

## Workflow

1. Inspect the current prompt and adjacent code before editing.
   - Read the prompt composition function, tool docstrings, output schema, runner, evaluator, and any normalization or validation code that affects the agent-facing contract.
   - Check experiment notes and backlog tasks for known failures, but treat them as evidence to generalize, not as examples to encode directly.

2. Separate responsibilities.
   - Prompt: what the agent should reason about, inspect, compute, verify, and return.
   - Tools: exact capabilities, available paths, runtime state, persistence rules, and error handling.
   - Harness/evaluator: what is normalized, ignored, compared, or penalized outside the agent.
   - Do not expose implementation details that only add cognitive load and do not change the agent's behavior.

3. Make the task context easy to understand.
   - Put the user question in a prominent section.
   - Include only useful runtime metadata. Avoid task ids, difficulty labels, estimated counts, output filenames, or internal paths unless the agent needs them.
   - Prefer a concise relative file manifest when directory structure matters. Tell the agent how to profile deeper only when needed.
   - If task knowledge is short enough for the active context budget, keep it in the prompt instead of forcing tool retrieval.
   - When generic document search/read tools exist, prompt the agent to use them to verify uncertain or ambiguous details, not as mandatory boilerplate before every analysis step.

4. State an actual analysis procedure.
   - The procedure should be ordered and executable: inspect data, decide output shape, compute deterministically, apply only justified transformations, verify, then submit.
   - Avoid vague reminders that do not tell the agent what to do next.
   - Keep examples generic. If a rule came from a concrete failure, rewrite it as a data-analysis principle rather than naming the public task, domain, column, or literal value.

5. Align final-output guidance with the actual API.
   - If the agent returns a structured tool/object, describe that object, not a human-facing markdown table.
   - Explain how final table cells are evaluated only to the degree needed for better behavior.
   - If the harness normalizes values, say which cosmetic formatting work the agent can skip. Keep the agent focused on correct rows, columns, joins, filters, and source values.
   - Be precise about column selection: return necessary and sufficient columns, with no helper/debug/explanatory columns unless requested.

6. Review for overfitting and stale assumptions.
   - Remove dataset-specific names, public-task examples, exact known-answer patterns, and column names that are not part of the implementation contract.
   - Avoid pattern-matching sanitizers or content rewrites that trigger on task wording, candidate values, column names, or previously failed examples; they tend to encode benchmark-specific failures and create brittle overfit. Prefer changing the agent-facing responsibility boundary, output contract, or verification procedure in the prompt.
   - Do not add deterministic reviewers or guards that infer correctness from brittle text patterns such as source semantics, context columns, visible rows, non-null filters, hardcoded identifiers, or past failure signatures. If a failure is real, generalize it into evidence collection, final-output contract, or verification responsibilities.
   - Avoid references to libraries or tools that are not installed or not exposed.
   - Ensure JSON, CSV, SQLite, Markdown, and text guidance describes possible shapes without assuming one schema.

7. Validate the prompt change.
   - Reread the final prompt from the agent's perspective: can it tell what to inspect, which tools exist, what the final answer should contain, and what the harness handles?
   - Run the repo's normal formatting and type checks when code changed.
   - Do not add prompt snapshot tests unless the user asks for them or the repo already requires them for the edited prompt surface.
   - Do not add unit tests that assert prompt wording or prompt composition details unless the prompt is a stable public contract; prefer behavioral/tool tests for code changes around the prompt.

## Final Review Checklist

- The prompt is English, concise, and agent-facing.
- It has no public-task or failure-specific overfit examples.
- It explains relevant harness normalization/evaluation behavior without leaking unnecessary files or runner internals.
- It distinguishes required output columns from helper columns.
- It tells the agent how to use runtime paths and directory structure without hardcoded repository paths.
- It covers final verification before submission and matches the actual output schema.
