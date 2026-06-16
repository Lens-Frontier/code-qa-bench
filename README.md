<p align="center">
  <img src="assets/logo.png" alt="Code-QA-Bench logo" width="160">
</p>

<h1 align="center">Code-QA-Bench</h1>

<p align="center">
  <a href="tasks/"><img src="https://img.shields.io/badge/tasks-628-blue" alt="Tasks"></a>
  <a href="https://arxiv.org/abs/2605.29277"><img src="https://img.shields.io/badge/paper-arXiv-red" alt="Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-orange" alt="License"></a>
</p>

Code-QA-Bench is a fully automated repository-level code understanding benchmark for evaluating whether AI agents can read, navigate, and explain real codebases. The benchmark is designed to separate genuine code comprehension from documentation recall and pretraining memorization.

## Core Contribution

Code-QA-Bench contributes two main methodological ideas:

1. **Answer-first task generation.** Each task starts from a selected documentation chunk, which serves as the topic guide for generation. A tool-equipped agent then explores the source code and writes a verified gold answer with concrete file, function, class, and control-flow evidence; the answer is checked against the source documentation and, for code-derivable tasks, audited for doc-leakage before the question and rubric are derived. This keeps tasks documentation-grounded while ensuring code-derivable tasks are ultimately answerable from source code.

2. **Three-condition evaluation.** Each task can be evaluated under:

| Paper condition | CLI condition | Agent input | What it measures |
|---|---|---|---|
| Closed-book | `closed-book` | Question only, no repository access | Memorization and prior knowledge |
| Code-only (primary) | `stripped` | Question plus code-only repository | Code-structural reasoning |
| Documented | `original` | Question plus full repository with docs | Code reasoning plus documentation use |

The key deltas are:

- Code-only - Closed-book: the value of reading code beyond memorization.
- Documented - Code-only: the utility of documentation.
- Per-category deltas: where documentation helps or distracts across question types.

## What "Code-Only" Means

The code-only condition removes natural-language documentation while preserving executable source:

- Python docstrings are removed with AST parsing.
- Comments are removed with `tokenize`.
- Documentation files and directories are removed, including `docs/`, `doc/`, `README*`, `*.md`, `*.rst`, `CHANGELOG*`, and `CONTRIBUTING*`.
- Imports, identifiers, type annotations, string literals, and executable logic remain intact.
- If stripping a docstring would leave an empty body, the stripper inserts `pass` to keep the file syntactically valid.

This measures practical code-structural reasoning: the ability to infer behavior from code structure, naming, imports, signatures, and control flow without docstrings, comments, or prose documentation.

## Task Sets

The paper reports two task sets:

| Task set | Count | Purpose | Gold answer source |
|---|---:|---|---|
| Code-derivable | 528 | Primary benchmark; answers should be recoverable from the code-only repository | Selected documentation chunks plus agentic code exploration and code-only verification |
| Doc-dependent | 100 | Measures documentation utility | Documentation-only generation from documentation chunks, intentionally not code-only verified |
| Total | 628 | Full paper evaluation suite | Mixed |

Checked-in task files:

| File | Tasks | Notes |
|---|---:|---|
| `tasks/tasks.json` | 528 | Code-derivable task set used as the default CLI task file |
| `tasks/tasks_doc_dependent.json` | 100 | Doc-dependent task set; pass with `--tasks` when running or judging |

### Repository Allocation

The benchmark uses 10 SWE-Bench Python repositories. Flask and Requests are disabled in `repos.json` because the paper excludes them for insufficient documentation volume.

| Repository | Domain | `.py` files in paper | Commit prefix | Code-derivable tasks | Doc-dependent tasks |
|---|---|---:|---|---:|---:|
| `django` | Web framework | 2,894 | `856c9153` | 72 | 10 |
| `pylint` | Static code analysis | 2,366 | `b715af6c` | 72 | 10 |
| `sympy` | Symbolic mathematics | 1,589 | `693a559a` | 72 | 10 |
| `scikit_learn` | Machine learning | 993 | `f3182980` | 48 | 10 |
| `astropy` | Astronomy library | 987 | `30686862` | 48 | 10 |
| `matplotlib` | Plotting / visualization | 913 | `cc6cead6` | 48 | 10 |
| `sphinx` | Documentation generator | 774 | `cc7c6f43` | 48 | 10 |
| `pytest` | Testing framework | 262 | `8ecf49ec` | 48 | 10 |
| `xarray` | N-D labeled arrays | 237 | `92601de1` | 48 | 10 |
| `seaborn` | Statistical visualization | 151 | `32088bbc` | 24 | 10 |
| **Total** |  |  |  | **528** | **100** |

### Category and Subtype Balance

The code-derivable set is balanced across the SWE-QA four-type taxonomy:

| Category | Count |
|---|---:|
| `what` | 132 |
| `why` | 132 |
| `where` | 132 |
| `how` | 132 |

It is also balanced across 12 subtypes, with 44 tasks each:

`architecture_exploration`, `concept_definition`, `dependency_tracing`, `design_rationale`, `purpose_exploration`, `performance`, `data_control_flow`, `feature_location`, `identifier_location`, `system_design`, `algorithm_implementation`, and `api_framework_support`.

The doc-dependent set has 100 tasks, 10 per repository. In the checked-in file its category distribution is 30 `what`, 30 `why`, 20 `where`, and 20 `how`.

## Generation Pipeline

The code-derivable task pipeline has five stages. The doc-dependent task set uses a separate documentation-only generation branch.

1. **Documentation chunk extraction.** Extract chunks from README files, `docs/` and `doc/` files, and Python docstrings. Markdown and reStructuredText headings are both supported; docstring extraction is fine-grained by module, top-level class, and top-level function.

2. **Chunk scoring and selection.** Score chunks with deterministic signals such as length, code references, behavioral keywords, structured parameter/return sections, doctest examples, deep module paths, and penalties for generic, test, vendored, or markup-heavy content. Chunks are selected according to repository size tiers with at most two chunks per source file, and categories are assigned by round-robin for balance.

3. **Agentic gold answer generation.** A task-generation agent receives the selected documentation chunk as a topic guide, then explores the real source using `read_file`, `list_directory`, and `search_code`. It must go beyond the seed documentation, trace at least one related callee, parent class, or module, and return structured JSON with a detailed answer, key files, and at least three code-evidence items.

4. **Verification and code-only audit.** A fact-checking LLM verifies the answer against the source documentation. For code-derivable tasks, a separate code-only auditor removes or rewrites claims that are only recoverable from documentation after documentation removal.

5. **Question generation.** The agent derives a short, natural developer question and rubric from the verified answer. Questions avoid file paths and academic phrasing, while rubrics preserve the concrete facts needed for judging.

The result is a task object containing a question, gold answer, rubric, repository key, category, subtype, source documentation reference, key files, and verification metadata.

## Evaluation and Scoring

Agent answers are judged by an LLM on three 0-5 axes:

| Axis | Meaning |
|---|---|
| Accuracy | Factual correctness relative to the code and gold answer |
| Completeness | Coverage of rubric points |
| Specificity | Use of concrete files, functions, classes, and code patterns |

Per-question score:

```text
(accuracy + completeness + specificity) / 15
```

Overall score is the simple mean across tasks. Category, repository, and condition breakdowns are diagnostic and do not change the aggregate score.

## Quick Start

Install the package:

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Create `config.json` from `config.json.example` and add model credentials or an OpenAI-compatible endpoint.

Prepare repositories:

```bash
code-qa-bench setup-repos
code-qa-bench strip-repos
```

Run the default code-derivable benchmark:

The paper conditions map to CLI values as follows: Code-only uses `--condition stripped`, Documented uses `--condition original`, and Closed-book uses `--condition closed-book`.

```bash
code-qa-bench run --model my-model --condition stripped
code-qa-bench run --model my-model --condition original
code-qa-bench run --model my-model --condition closed-book
```

Run the doc-dependent task set:

```bash
code-qa-bench run --model my-model --condition stripped --tasks tasks/tasks_doc_dependent.json
code-qa-bench run --model my-model --condition original --tasks tasks/tasks_doc_dependent.json
code-qa-bench run --model my-model --condition closed-book --tasks tasks/tasks_doc_dependent.json
```

Judge and report results:

```bash
code-qa-bench judge results/my-model.json --judge-model judge-model
code-qa-bench report results/my-model_judged_by_judge-model.json
```

Generate new tasks:

```bash
code-qa-bench extract-chunks
code-qa-bench select-chunks
code-qa-bench generate-tasks --model my-generator
code-qa-bench generate-tasks --model my-generator --doc-dependent --output tasks/tasks_doc_dependent.json
```

## CLI Commands

| Command | Description |
|---|---|
| `setup-repos` | Clone enabled repositories from `repos.json` into `repos/` |
| `strip-repos` | Build code-only repositories under `repos_stripped/` |
| `extract-chunks` | Extract and score documentation chunks |
| `show-chunks` | Inspect extracted chunks |
| `select-chunks` | Select chunks for task generation |
| `show-selected` | Inspect selected chunks |
| `generate-tasks` | Generate code-derivable or doc-dependent tasks |
| `verify-tasks` | Verify existing tasks against source documentation |
| `run` | Run an agent under Code-only (`stripped`), Documented (`original`), or Closed-book (`closed-book`) |
| `judge` | Score saved agent answers with an LLM judge |
| `report` | Summarize judged results |
| `list-models` | Show configured model aliases |
| `stats` | Show repository, chunk, task, verification, and LOC statistics |

## Tests

```bash
uv run pytest tests/ -v
```

## Requirements

- Python 3.10 or newer.
- API access to at least one model provider for generation, running, and judging.
- Git and network access for `setup-repos`.

## License

This project is released under the [MIT License](LICENSE).
