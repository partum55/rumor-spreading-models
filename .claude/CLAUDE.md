# Rumor Spreading Models in Social Networks

Course team project: math analysis and simulation of rumor spreading (ISS compartmental models).
Full requirements and grading: `.claude/project-requirements.md`. Open work vs rubric: `.claude/todo.md`.

## Priorities (from the grading rubric, 15 pts total)

1. Mathematics: weight 0.4, 6 pts. Derivations, thresholds, stability, $R_\infty$, sensitivity analysis beat extra code.
2. Depth: 0.2. Every keyword must be covered somewhere: rumor spreading, compartmental models,
   Daley–Kendall, Maki–Thompson, ISS model, mean-field approximation, social network diffusion, sensitivity analysis.
3. Presentation: 0.2. Clear plots and slides.
4. Relevance: 0.2. Real-world motivation and applications ("why does anyone need this").

Defense is a 15–20 min talk. Everything we produce should fit into that story.

## Layout

- `research/` — math docs in Ukrainian. `mathematical_foundation.md` is the source of truth for notation,
  `model_specification.md` is the contract for code, `references.bib` holds all sources.
- `theory/theory.md` — clean full write-up of the core math for the defense (model through mean-field and networks), every step spelled out.
- `theory/talk.md` — plan of the 12-min theory part of the talk: definitions, statements, one-line proof ideas, what to say.
- `src/rumor_spreading_models/` — `models/`, `simulation/` (ODE, Gillespie, Monte Carlo), `analysis/`, `visualization/`.
- `tests/` — pytest.
- `presentation/` — Beamer slides (`main.tex`, build: `latexmk -xelatex main.tex`), figures come from `../figures/`. `presentation/old/` holds the earlier cream-theme skeleton (`make` there).

## Commands

```sh
uv run pytest
uv run ruff format --check
uv run ruff check
```

## Rules

- Docs: `.claude/rules/docs.md`
- Python code and tests: `.claude/rules/python.md`
- After every change to code or docs, update `.claude/todo.md` in the same step: tick finished items, add new open items and findings, refresh the status line at the top.
