# Archive — Retired Prototypes, Refuted Engines & Archived `v1` Tracks

This directory holds retired `v1` experimental tracks, refuted engines, and task-specific `v1` scripts moved out of the active workspace so branch **`v2`** remains clean and focused on building a **single general-purpose unified neuron architecture and learning algorithm**.

---

## Subdirectories

| Directory | Contents | Reason |
|---|---|---|
| `legacy_js_prototype/` | Stage-0 JS/browser prototype (`experiment/`, `server.js`, etc.) | Superseded by Python `rpn/`. |
| `refuted_crfn_maze_extras/` | Maze telemetry, CLI player, launcher, `.pkl` cache (`B-31`/`B-32` REFUTED) | Refuted maze extras removed from active workspace. |
| `refuted_experiments/` | `crfn_b47_*`, `crfn_b48_*`, `word_formation*` (`REFUTED` / falsified) | Refuted/self-falsified prototypes kept for traceability. |
| `v1_tracks/biophysics/` | Wave-4 standalone track modules & benchmarks (`B-33..B-37`) | Task-specific standalone tracks superseded by `v2`. |
| `v1_tracks/capn/` | Wave-4 CAPN modules, benchmarks & unit tests (`B-38..B-46`) | Task-specific standalone modules superseded by `v2`. |
| `v1_tracks/rpn_crfn_legacy/` | Unpinned legacy RPN/CRFN stress, Kuramoto, and Stage 1–5 files | Old exploration scripts no longer needed for `v2`. |
| `dmcn_v1/benchmarks/` | Task-specific `v1` DMCN/PDNC benchmark & plotting scripts | Superseded on `v2` (`main` retains full `v1` snapshot). |

---

## Why Specific Legacy Files Stay Outside `archive/`

Per `GEMINI.md` §14, `.integrity/` and `rpn/tests/integrity/` are locked (`LOCK.sha256`) and cannot be altered without explicit human owner approval (`INTEGRITY_HUMAN_APPROVED=1`):

1. **`results/`**: Retained as immutable pre-registered experiment records (`results/dmcn_*`, `docs/CLAIMS.md`).
2. **16 legacy `*result*.json` files** (root `experiment_results.json` and `rpn/*.json`): Pinned at their paths by `.integrity/legacy_results.txt`.
3. **34 legacy Python modules/benchmarks/tests** inside `rpn/neuron_v2/{core,crfn,substrate}/`, `rpn/benchmarks/`, and `rpn/tests/`: Either directly/transitively imported by locked `rpn/tests/integrity/` or grandfathered by exact file path in `.integrity/lint_baseline.json`. Keeping those exact 34 paths untouched keeps `python .integrity/run_gates.py` (`--fast` and `--full`) 100% green without editing locked gate files.
4. **`rpn/neuron_v2/dmcn/` + `rpn/tests/test_dmcn.py`**: Retained cleanly as the `v1` reference baseline for `v1` vs. `v2` regression comparisons.
