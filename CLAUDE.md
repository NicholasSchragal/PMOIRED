# PMOIRED: Standing Directives

PMOIRED is a package for parametric modeling of astrophysical scenes in optical and near-infrared interferometry data.

## Primary goal

Speed up this package. Its current functionality must be preserved exactly. Speed is the only goal of this work, not new features or model changes.

Acceptable approaches include:
- Rewriting hot paths with vectorized NumPy.
- Using JAX or Numba to accelerate numerical kernels.
- Replacing hand-written code with equivalent, better-optimized routines from astropy or scipy when they provide the same functionality.

## Rules for modifying existing code

1. **Do not rewrite existing code in place.** Do not replace or restructure the original implementations in this package.
2. **New faster code lives outside the existing code.** Put new implementations in new modules or files (for example, a dedicated speedup module). Existing modules should only gain thin hooks that call into those new functions.
3. **Keep changes to existing code minimal.** Inside current functions, add only small `if` switches that select between the original path and the new fast path.
4. **Gate every fast path on the `PMOIRED_SPEEDUP` environment variable.** `PMOIRED_SPEEDUP=1` turns it on. Unset or `0` runs the original code. Read the variable in one place (`_speedup_enabled()`); do not scatter raw `os.environ` lookups.
5. **The original path must remain intact and working** when the switch is off. It is the reference implementation.

## Verification expectations

- A fast path must produce the same results as the original within floating-point tolerance. Verify by comparing outputs with the switch on and off.
- Before reporting a speedup, measure it. Report the benchmark method and the numbers.
- Note any dependency added (JAX, Numba, astropy, scipy). Keep new dependencies optional where practical, so the package runs without them when `PMOIRED_SPEEDUP` is off.

## Scope

- The current scope is the **elliptical stellar fit** only. Companion-search results are out of scope: their switch-off path is not reproducible run to run.
- Fixes must be model-agnostic. Anything added for the ellipse case must also apply to every model passed to the fitting procedure.
- When a speedup would change numerical behaviour beyond tolerance, or would alter the public interface, stop and ask before proceeding.

## Working style

- Make changes that are easy to review and easy to undo.
- Put scratch files, logs, profiler output and other temporary files in `.tmp/` at the repo root, not in `/tmp`. Keep them out of git.
- Do not run `test-scripts/equiv_suite.py run` on a reference case without asking. It overwrites the saved pickles that the best-fit report depends on. Use a script in `.tmp/` for refit comparisons.

## Notes and handoff

- `claude-notes/` at the repo root is the note-taking directory for findings that outlive a session: profiling results, benchmark numbers, rejected approaches, open questions, and the roadmap.
- `claude-notes/handoff.md` is the standard file for handing context between sessions. Keep it current when stopping work. A new session should be able to start from that file alone.
- Current roadmap, status table, results and test-script list: `claude-notes/roadmap.md`.
- Profiling history: `claude-notes/profiling.md`.
