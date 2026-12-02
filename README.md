[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/cervus-snoopy/bp-nonogram-9x2m/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/cervus-snoopy/bp-nonogram-9x2m/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver — BP-guided search

A nonogram solver for make.fun's [“Build the best nonogram solver, 2 December 2026” bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202) ($150 in USDC).

Single entrypoint `main.ts` (Node 22, no dependencies, no installs). It reads
every `puzzle.txt` under `MAKEFUN_INPUT_DIR` (default `/input`) and writes a
`solution.txt` (`#` filled / `.` empty, one line per row) for each instance
under `MAKEFUN_OUTPUT_DIR` (default `/output`).

## Method

- Exact per-line DP solver (forward/backward feasibility, O(1) block checks
  via prefix sums) → forced cells; propagation queue to a fixed point.
- Loopy belief propagation over exact weighted line marginals (log-space
  forward/backward DP) with cavity division and damping.
- BP-guided DFS: branch on the most extreme marginal cell, likelier value
  first; deterministic restarts with complementary BP settings.
- Deterministic work budgets only (node + BP-sweep counters, with a fair
  share per puzzle and a reserve for the big puzzles still to come). No wall
  clock, no randomness: two runs write identical bytes.

## Local results (practice set, kit)

- 10/10 puzzles solved (score 1,000,000), ~24 s total on this machine.
- Fresh generated sets (same generator, seeds 1–3): 7/10, 9/10, 9/10.
- Baseline line-guess 1.0.0 scores 200,000 on the practice set.

## Run

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
