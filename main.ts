// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
// Written from scratch in-session. Techniques (standard, own implementation):
//  - exact per-line DP solver (forward/backward feasibility) with O(1) block
//    checks via prefix sums -> forced cells, no placement enumeration
//  - propagation queue to a fixed point (seeded, incremental inside DFS)
//  - loopy belief propagation over exact weighted line marginals (log-space
//    forward/backward DP) with cavity division and damping
//  - BP-guided DFS: branch on the most extreme marginal cell, likelier value
//    first; deterministic restarts with complementary BP settings
//  - deterministic work budgets only (node + BP-sweep counters). No wall
//    clock, no randomness: two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------- puzzle parsing ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------- exact line solving (unweighted) ----------
// Prefix sums: F[i] = #cells in [0..i) that cannot be filled,
// E[i] = #cells in [0..i) that cannot be empty.
function prefixSums(cells, n) {
  const F = new Int16Array(n + 1), E = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) {
    F[i + 1] = F[i] + (cells[i] === 2 ? 1 : 0);
    E[i + 1] = E[i] + (cells[i] === 1 ? 1 : 0);
  }
  return { F, E };
}

// A[i][j]: first j blocks placeable within cells [0..i).
// B[i][j]: blocks b[j..] placeable within cells [i..n).
function lineDP(cells, clue, F, E) {
  const n = cells.length, k = clue.length;
  const W = k + 1;
  const A = new Uint8Array((n + 1) * W);
  const B = new Uint8Array((n + 1) * W);
  const eA = (p) => E[p + 1] === E[p];
  const fillOk = (s, L) => F[s + L] === F[s];
  A[0] = 1;
  for (let i = 1; i <= n; i++) A[i * W] = (A[(i - 1) * W] && eA(i - 1)) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const L = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (eA(i - 1) && A[(i - 1) * W + j]) v = 1;
      else if (i >= L && fillOk(i - L, L) && (i - L === 0 || eA(i - L - 1))) {
        const prev = i - L - 1;
        if (prev < 0 ? j === 1 : A[prev * W + j - 1]) v = 1;
      }
      A[i * W + j] = v;
    }
  }
  B[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) B[i * W + k] = (B[(i + 1) * W + k] && eA(i)) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const L = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (eA(i) && B[(i + 1) * W + j]) v = 1;
      else if (i + L <= n && fillOk(i, L) && (i + L === n || eA(i + L))) {
        const nxt = i + L + 1;
        if (nxt > n ? j + 1 === k : B[nxt * W + j + 1]) v = 1;
      }
      B[i * W + j] = v;
    }
  }
  return { A, B, feasible: !!A[n * W + k] };
}

// Solve one line in place: returns {status:'ok'|'contradiction', changed}
function solveLine(cells, clue) {
  const n = cells.length, k = clue.length;
  const { F, E } = prefixSums(cells, n);
  const { A, B, feasible } = lineDP(cells, clue, F, E);
  if (!feasible) return { status: 'contradiction', changed: false };
  const W = k + 1;
  const eA = (p) => E[p + 1] === E[p];
  const fillOk = (s, L) => F[s + L] === F[s];
  const diff = new Int16Array(n + 1);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (!fillOk(s, L)) continue;
      if (s > 0 && !eA(s - 1)) continue;
      const pre = s === 0 ? (j === 0 ? 1 : 0) : A[(s - 1) * W + j];
      if (!pre) continue;
      const e = s + L;
      const suf = e === n ? (j + 1 === k ? 1 : 0) : (eA(e) ? B[(e + 1) * W + j + 1] : 0);
      if (!suf) continue;
      diff[s]++; diff[e]--;
    }
  }
  let changed = false, run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (cells[p] !== 0) continue;
    const canFill = run > 0;
    let canEmpty = false;
    if (eA(p)) {
      for (let j = 0; j <= k; j++) {
        if (A[p * W + j] && B[(p + 1) * W + j]) { canEmpty = true; break; }
      }
    }
    if (!canFill && !canEmpty) return { status: 'contradiction', changed };
    if (canFill && !canEmpty) { cells[p] = 1; changed = true; }
    else if (canEmpty && !canFill) { cells[p] = 2; changed = true; }
  }
  return { status: 'ok', changed };
}

// ---------- weighted line marginals (log-space) ----------
const NEG = -1e100;
function logAdd(a, b) {
  if (a <= NEG / 2) return b;
  if (b <= NEG / 2) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}
function logSub(a, b) { // log(exp(a)-exp(b)), a>=b; -inf when ~equal
  if (b <= NEG / 2) return a;
  const d = b - a;
  if (d >= -1e-12) return NEG;
  return a + Math.log1p(-Math.exp(d));
}

// Weighted log-space forward/backward placement weights for one line.
// Returns {logF, logB, Z, n, k} or null if infeasible.
function lineCountDP(cells, clue, logW) {
  const n = cells.length, k = clue.length;
  const W = k + 1;
  const F = new Int16Array(n + 1), E = new Int16Array(n + 1);
  const lW = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    F[i + 1] = F[i] + (cells[i] === 2 ? 1 : 0);
    E[i + 1] = E[i] + (cells[i] === 1 ? 1 : 0);
    lW[i + 1] = lW[i] + (logW ? logW[i] : 0);
  }
  const eA = (p) => E[p + 1] === E[p];
  const fillOk = (s, L) => F[s + L] === F[s];
  const blockW = (s, L) => lW[s + L] - lW[s];
  const logF = new Float64Array((n + 1) * W).fill(NEG);
  const logB = new Float64Array((n + 2) * W).fill(NEG);
  logF[0] = 0;
  for (let i = 1; i <= n; i++) logF[i * W] = eA(i - 1) ? logF[(i - 1) * W] : NEG;
  for (let j = 1; j <= k; j++) {
    const L = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = eA(i - 1) ? logF[(i - 1) * W + j] : NEG;
      if (i >= L && fillOk(i - L, L) && (i - L === 0 || eA(i - L - 1))) {
        const prev = i - L - 1;
        v = logAdd(v, (prev < 0 ? (j === 1 ? 0 : NEG) : logF[prev * W + j - 1]) + blockW(i - L, L));
      }
      logF[i * W + j] = v;
    }
  }
  const Z = logF[n * W + k];
  if (Z <= NEG / 2) return null;
  logB[(n + 1) * W + k] = 0;
  for (let i = n; i >= 0; i--) logB[i * W + k] = i === n ? 0 : (eA(i) ? logB[(i + 1) * W + k] : NEG);
  for (let j = k - 1; j >= 0; j--) {
    const L = clue[j];
    for (let i = n; i >= 0; i--) {
      let v = i < n && eA(i) ? logB[(i + 1) * W + j] : NEG;
      if (i + L <= n && fillOk(i, L) && (i + L === n || eA(i + L))) {
        const nxt = i + L + 1;
        v = logAdd(v, (nxt > n ? (j + 1 === k ? 0 : NEG) : logB[nxt * W + j + 1]) + blockW(i, L));
      }
      logB[i * W + j] = v;
    }
  }
  return { logF, logB, Z, n, k, lW };
}

// P(filled) per cell for one line under weights logW. Null if infeasible.
function lineMarginals(cells, clue, logW) {
  const n = cells.length, k = clue.length;
  const out = new Float64Array(n);
  const dp = lineCountDP(cells, clue, logW);
  if (!dp) return null;
  const { logF, logB, Z } = dp;
  const W = k + 1;
  const F = new Int16Array(n + 1), E = new Int16Array(n + 1);
  const lW = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    F[i + 1] = F[i] + (cells[i] === 2 ? 1 : 0);
    E[i + 1] = E[i] + (cells[i] === 1 ? 1 : 0);
    lW[i + 1] = lW[i] + (logW ? logW[i] : 0);
  }
  const eA = (p) => E[p + 1] === E[p];
  const fillOk = (s, L) => F[s + L] === F[s];
  const blockW = (s, L) => lW[s + L] - lW[s];
  const getF = (i, j) => (i < 0 ? (j === 0 ? 0 : NEG) : logF[i * W + j]);
  const getB = (i, j) => (i > n ? (j === k ? 0 : NEG) : logB[i * W + j]);
  const pref = new Float64Array(k * (n + 1));
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    let acc = NEG;
    for (let s = 0; s + L <= n; s++) {
      let v = NEG;
      if (fillOk(s, L) && (s === 0 || eA(s - 1))) {
        const e = s + L;
        if (e === n || eA(e)) {
          v = getF(s - 1, j) + blockW(s, L) + getB(e + 1, j + 1);
        }
      }
      acc = logAdd(acc, v);
      pref[j * (n + 1) + s] = acc;
    }
    for (let s = n - L + 1; s <= n; s++) pref[j * (n + 1) + s] = acc;
  }
  for (let p = 0; p < n; p++) {
    if (cells[p] === 1) { out[p] = 1; continue; }
    if (cells[p] === 2) { out[p] = 0; continue; }
    let s = NEG;
    for (let j = 0; j < k; j++) {
      const L = clue[j];
      const lo = Math.max(0, p - L + 1), hi = Math.min(p, n - L);
      if (lo > hi) continue;
      const row = j * (n + 1);
      const tot = pref[row + hi];
      const before = lo > 0 ? pref[row + lo - 1] : NEG;
      s = logAdd(s, logSub(tot, before));
    }
    out[p] = Math.exp(s - Z);
  }
  return out;
}

// ---------- propagation + belief propagation ----------
// Grid values: 0 unknown, 1 filled, 2 empty.
const CLIPLO = 12; // clip log-odds to [-12, 12]
function clipLO(x) { return x > CLIPLO ? CLIPLO : x < -CLIPLO ? -CLIPLO : x; }
function p2lo(p) { const q = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(q / (1 - q)); }
function lo2p(lo) { if (lo >= 0) { const e = Math.exp(-lo); return 1 / (1 + e); } const e = Math.exp(lo); return e / (1 + e); }

class Solver {
  constructor(puzzle, budget) {
    this.W = puzzle.width; this.H = puzzle.height;
    this.rows = puzzle.rows; this.cols = puzzle.cols;
    this.budget = budget;
    this.nodes = 0;
    this.lineSolves = 0;
    this.exhausted = false;
  }
  // Propagate grid to fixed point. seed: optional {rows:[y...], cols:[x...]}
  // lines to start from (incremental: only those lines may have changed).
  // Returns 'ok' | 'contradiction' | 'solved'.
  propagate(g, seed) {
    const { W, H } = this;
    const rQ = [], cQ = [];
    const rowQ = new Uint8Array(H), colQ = new Uint8Array(W);
    const seedRows = seed ? seed.rows : null, seedCols = seed ? seed.cols : null;
    if (seedRows) { for (const y of seedRows) if (!rowQ[y]) { rowQ[y] = 1; rQ.push(y); } }
    else for (let y = 0; y < H; y++) { rQ.push(y); rowQ[y] = 1; }
    if (seedCols) { for (const x of seedCols) if (!colQ[x]) { colQ[x] = 1; cQ.push(x); } }
    else for (let x = 0; x < W; x++) { cQ.push(x); colQ[x] = 1; }
    const line = new Int8Array(Math.max(W, H));
    while (rQ.length || cQ.length) {
      while (rQ.length) {
        const y = rQ.pop(); rowQ[y] = 0;
        const off = y * W;
        for (let x = 0; x < W; x++) line[x] = g[off + x];
        this.lineSolves++;
        const r = solveLine(line.subarray(0, W), this.rows[y]);
        if (r.status === 'contradiction') return 'contradiction';
        if (r.changed) {
          for (let x = 0; x < W; x++) {
            if (g[off + x] !== line[x]) { g[off + x] = line[x]; if (!colQ[x]) { colQ[x] = 1; cQ.push(x); } }
          }
        }
      }
      while (cQ.length) {
        const x = cQ.pop(); colQ[x] = 0;
        for (let y = 0; y < H; y++) line[y] = g[y * W + x];
        this.lineSolves++;
        const r = solveLine(line.subarray(0, H), this.cols[x]);
        if (r.status === 'contradiction') return 'contradiction';
        if (r.changed) {
          for (let y = 0; y < H; y++) {
            if (g[y * W + x] !== line[y]) { g[y * W + x] = line[y]; if (!rowQ[y]) { rowQ[y] = 1; rQ.push(y); } }
          }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === 0) return 'ok';
    return 'solved';
  }
}

class BpSolver extends Solver {
  constructor(puzzle, budget, bpSweeps = 20) {
    super(puzzle, budget);
    this.bpSweeps = bpSweeps;
    this.P = null;
    this.margNodes = 0;
    this.bpRuns = 0;
    this.bpSweepsUsed = 0;
    this.damp = 0.5;
  }
  // Loopy belief propagation with true factor->variable messages (cavity
  // division). msgR/msgC are log-odds arrays. Returns P or null.
  runBP(g) {
    this.bpRuns++;
    const { W, H } = this;
    const N = W * H;
    const msgR = new Float64Array(N), msgC = new Float64Array(N);
    const line = new Int8Array(Math.max(W, H));
    const logW = new Float64Array(Math.max(W, H));
    let sweepsUsed = 0;
    for (let s = 0; s < this.bpSweeps; s++) {
      if (this.shared && this.shared.sweeps >= this.shared.sweepCap) break;
      if (this.shared) this.shared.sweeps++;
      sweepsUsed++;
      let maxCh = 0;
      // Rows: weights = msgC; belief = weighted marginal; new msgR = belief - msgC.
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { line[x] = g[y * W + x]; logW[x] = msgC[y * W + x]; }
        const m = lineMarginals(line.subarray(0, W), this.rows[y], logW.subarray(0, W));
        if (!m) return null;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (g[i] !== 0) continue;
          const nm = clipLO((1 - this.damp) * msgR[i] + this.damp * clipLO(p2lo(m[x]) - msgC[i]));
          maxCh = Math.max(maxCh, Math.abs(nm - msgR[i]));
          msgR[i] = nm;
        }
      }
      // Columns: weights = msgR; new msgC = belief - msgR.
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { line[y] = g[y * W + x]; logW[y] = msgR[y * W + x]; }
        const m = lineMarginals(line.subarray(0, H), this.cols[x], logW.subarray(0, H));
        if (!m) return null;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (g[i] !== 0) continue;
          const nm = clipLO((1 - this.damp) * msgC[i] + this.damp * clipLO(p2lo(m[y]) - msgR[i]));
          maxCh = Math.max(maxCh, Math.abs(nm - msgC[i]));
          msgC[i] = nm;
        }
      }
      if (maxCh < 0.01) break;
    }
    this.bpSweepsUsed += sweepsUsed;
    if (sweepsUsed === 0) return null; // sweep budget exhausted: keep stale P
    const P = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      if (g[i] !== 0) { P[i] = g[i] === 1 ? 1 : 0; continue; }
      P[i] = lo2p(clipLO(msgR[i] + msgC[i]));
    }
    this.P = P;
    return P;
  }
}

class NonogramSolver extends BpSolver {
  constructor(puzzle, budget, bpSweeps = 5, shared = null) {
    super(puzzle, budget, bpSweeps);
    this.maxBpRuns = 80;
    this.refresh = 25;
    this.shared = shared;
    this.bpRootSweeps = bpSweeps;
    this.bpRefreshSweeps = 10;
  }

  branchCell(g) {
    if (!this.P || this.nodes - this.margNodes > this.refresh) {
      if (this.bpRuns >= this.maxBpRuns) {
        if (!this.P) return -2; // no marginals at all: fallback branching
        this.margNodes = this.nodes;
      } else {
        this.bpSweeps = this.P ? this.bpRefreshSweeps : this.bpRootSweeps;
        const ok = this.runBP(g);
        if (!ok) {
          if (!this.P) return -2; // no marginals at all: fallback branching
          // sweep budget exhausted: reuse stale P
        }
        this.margNodes = this.nodes;
      }
    }
    if (!this.P) return -2;
    let bestExtreme = -1, bestExtremeD = 0.48;
    let bestUncertain = -1, bestUncertainD = 2;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== 0) continue;
      const d = Math.abs(this.P[i] - 0.5);
      if (d > 0.48 && d > bestExtremeD) { bestExtremeD = d; bestExtreme = i; }
      if (d < bestUncertainD) { bestUncertainD = d; bestUncertain = i; }
    }
    return bestExtreme >= 0 ? bestExtreme : bestUncertain;
  }

  // DFS with incremental propagation: `changed` is the cell index set by the
  // parent branch (or -1 for the root call, which propagates everything).
  dfs(g, changed = -1) {
    this.nodes++;
    if (this.shared) this.shared.nodes++;
    if (this.nodes > this.budget || (this.shared && this.shared.nodes > this.shared.nodeCap)) { this.exhausted = true; return null; }
    const seed = changed < 0 ? null : { rows: [Math.floor(changed / this.W)], cols: [changed % this.W] };
    const st = this.propagate(g, seed);
    if (st === 'contradiction') return null;
    if (st === 'solved') return g;
    let cell = this.branchCell(g);
    if (cell === -1) return null;
    if (cell === -2) {
      // Fallback: first unknown cell, filled first (no marginals available).
      cell = -1;
      for (let i = 0; i < g.length; i++) if (g[i] === 0) { cell = i; break; }
      if (cell < 0) return null;
    }
    const p = this.P ? this.P[cell] : 0.5;
    const order = p >= 0.5 ? [1, 2] : [2, 1];
    for (const v of order) {
      const trial = g.slice();
      trial[cell] = v;
      const r = this.dfs(trial, cell);
      if (r) return r;
      if (this.exhausted) return null;
    }
    return null;
  }

  solve() {
    // Deterministic restarts: complementary BP settings; each attempt gets a
    // fixed node budget. First attempt to solve wins.
    // [rootSweeps, refreshSweeps, refreshEveryNodes, nodeBudget]
    const attempts = [[40, 20, 50, 1000], [5, 5, 25, 1500]];
    let last = null;
    for (let ai = 0; ai < attempts.length; ai++) {
      if (this.shared && (this.shared.nodes > this.shared.nodeCap || this.shared.sweeps > this.shared.sweepCap)) break;
      const [rootSweeps, refreshSweeps, refresh, budget] = attempts[ai];
      this.bpRootSweeps = rootSweeps; this.bpRefreshSweeps = refreshSweeps;
      this.bpSweeps = rootSweeps; this.refresh = refresh; this.budget = budget;
      this.nodes = 0; this.exhausted = false; this.P = null; this.margNodes = 0;
      this.bpRuns = 0; this.bpSweepsUsed = 0;
      const g = new Int8Array(this.W * this.H);
      const st = this.propagate(g);
      if (st === 'solved') return { grid: g, solved: true };
      if (st === 'contradiction') continue;
      if (!this.runBP(g)) continue;
      this.margNodes = 0;
      const r = this.dfs(g);
      last = { grid: r, solved: !!r };
      if (r) return last;
    }
    return last || { grid: null, solved: false };
  }
}

// ---------- driver ----------
// Global work budgets (no wall clock anywhere): the whole set must finish
// inside the 60 s grader wall, so total work is capped in node + BP-sweep
// counts. Small puzzles are nearly free; big puzzles share what is left,
// with a reserve kept for the big puzzles still to come so one hard puzzle
// cannot starve the rest.
const GLOBAL_NODES = 7000;
const GLOBAL_SWEEPS = 2000;

function gridText(puzzle, grid) {
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let s = '';
    for (let x = 0; x < puzzle.width; x++) s += grid[y * puzzle.width + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort().filter((id) => {
    try { return statSync(join(I, id)).isDirectory(); } catch { return false; }
  });
  // Parse everything first, then solve smallest first (cheap puzzles bank
  // their points before the global budget is spent on the big ones).
  const puzzles = ids.map((id) => ({ id, puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
  puzzles.sort((a, b) => {
    const sa = Math.max(a.puzzle.width, a.puzzle.height), sb = Math.max(b.puzzle.width, b.puzzle.height);
    if (sa !== sb) return sa - sb;
    const aa = a.puzzle.width * a.puzzle.height, bb = b.puzzle.width * b.puzzle.height;
    if (aa !== bb) return aa - bb;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  const bigLeft = () => puzzles.filter((q) => !q.done && Math.max(q.puzzle.width, q.puzzle.height) >= 55).length;
  let remNodes = GLOBAL_NODES, remSweeps = GLOBAL_SWEEPS;
  for (const q of puzzles) {
    const side = Math.max(q.puzzle.width, q.puzzle.height);
    const big = side >= 55;
    const resN = 1200 * (bigLeft() - (big ? 1 : 0)), resS = 300 * (bigLeft() - (big ? 1 : 0));
    let capN, capS;
    if (big) { capN = Math.max(800, Math.min(3000, remNodes - resN)); capS = Math.max(300, Math.min(700, remSweeps - resS)); }
    else if (side >= 30) { capN = Math.min(600, Math.max(100, remNodes - resN)); capS = Math.min(250, Math.max(50, remSweeps - resS)); }
    else { capN = Math.min(100, Math.max(50, remNodes - resN)); capS = Math.min(50, Math.max(20, remSweeps - resS)); }
    const shared = { nodes: 0, sweeps: 0, nodeCap: capN, sweepCap: capS };
    const solver = new NonogramSolver(q.puzzle, 3000, 5, shared);
    const result = solver.solve();
    remNodes -= shared.nodes; remSweeps -= shared.sweeps;
    q.done = true;
    let grid = result.grid;
    if (!grid) {
      // Fallback: propagation-only grid (valid format, scores 0 if unsolved).
      grid = new Int8Array(q.puzzle.width * q.puzzle.height);
      solver.propagate(grid);
    }
    mkdirSync(join(O, q.id), { recursive: true });
    writeFileSync(join(O, q.id, 'solution.txt'), gridText(q.puzzle, grid));
  }
}

main();
