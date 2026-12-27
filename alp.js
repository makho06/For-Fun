/*
 * LP version 2 in the browser: the going-out DP (python/costmodel.py solve_dp) and the cut ALP's
 * card prices and usage (python/alpprices.py), in plain JavaScript.
 *
 * DP   exact over the subsets of a starting hand: VL(S) and VN(S), the tricks the opponents control
 *      before I go out from S, in control and not. Ported line by line.
 * ALP  the ALP's dual LP (one column per play and role, lead / beat / last lead / last beat, plus
 *      the opponents' bucketed leads and the chain of classes), with clique cuts by cutting planes
 *      as in Python (lp.js's port of the separation). Then, as Python's exactly regularized QPs
 *      converge to: the minimum-norm optimal dual (the prices, theta_L, theta_N, the cuts' duals)
 *      and the minimum-norm optimal usage. The usage is solved on the columns the prices leave at
 *      zero reduced cost, the only ones any optimal usage can use.
 *
 * Solvers: a dense two-phase simplex (Dantzig's rule, Bland's after a run of degenerate pivots);
 * a primal active-set method for minimum-norm points with sparse constraint rows and an
 * incrementally kept orthonormal basis of the working set. Where the LP's optimum is unique (and so
 * the cuts are the same) this gives Python's prices and usage to about 1e-7.
 *
 *   const alp = Big2ALP.makeALP(rates);   // rates: { p_lead, p_f, w } by class (182 numbers each)
 *   const ap = alp.hand(cards, 'L');      // prices (Map card -> pi), thetaL, thetaN, usage, cuts, ...
 *   const dp = alp.dp(startingHand);      // { cards, index, VL, VN }
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./engine.js'), require('./lp.js'));
  else { root.Big2ALP = factory(root.Big2Engine, root.Big2LP); (root.Big2Factories = root.Big2Factories || {}).alp = factory; }
})(typeof self !== 'undefined' ? self : this, function (E, LP) {
  'use strict';

  const BIG = 1e6;                         // "never goes out" (costmodel.BIG)
  const N_CLASSES = 182;
  const TYPE_RANGES = [[0, 52], [52, 104], [104, 117], [117, 182]];   // single, pair, triple, five
  const TWO_OF_SPADES = 51;
  const ROLES = ['lead', 'beat', 'last_lead', 'last_beat'];
  const EPS0 = 1e-3, MIN_EPS = 1e-6;     // alpprices.ALPPriceModel's eps0 and min_eps

  /** costmodel._hand_plays: every play of the (sorted) hand with its card mask, class and size. */
  function handPlays(cards) {
    const index = new Map(cards.map((c, i) => [c, i]));
    const plays = E.allPlays(cards);
    const masks = plays.map(p => p.cards.reduce((m, c) => m | (1 << index.get(c)), 0));
    const classes = plays.map(p => LP.classOf(p));
    const sizes = plays.map(p => p.cards.length);
    const lone2 = index.has(TWO_OF_SPADES) ? 1 << index.get(TWO_OF_SPADES) : -1;
    return { plays, masks, classes, sizes, lone2 };
  }

  function popcount(x) {
    let n = 0;
    while (x) { x &= x - 1; n++; }
    return n;
  }

  // ---------------------------------------------------------------- the going-out DP

  /**
   * costmodel.solve_dp: VL and VN over the subsets of the sorted hand, indexed by bit mask.
   *   VL(S) = 0 if S is itself a play (not a lone 2s), else min over plays j in S of
   *           p_lead(j) VL(S\j) + (1 - p_lead(j)) (1 + VN(S\j))
   *   VN(S) = the least V with V = sum_c w_c min(1 + V, h_c(S)), h_c the best beat of a lead of class c
   */
  function solveDP(cards, rates) {
    cards = E.sortCards(cards);
    const n = cards.length, full = 1 << n;
    const { masks, classes, sizes, lone2 } = handPlays(cards);
    const P = masks.length;
    const pl = classes.map(c => rates.p_lead[c]), pf = classes.map(c => rates.p_f[c]);
    const active = [];
    for (let c = 0; c < N_CLASSES; c++) if (rates.w[c] > 0) active.push(c);
    const VL = new Float64Array(full).fill(BIG), VN = new Float64Array(full).fill(BIG);
    VL[0] = VN[0] = 0;
    const g = new Float64Array(N_CLASSES), h = new Float64Array(N_CLASSES);
    const finite = [];
    for (let S = 1; S < full; S++) {           // every proper subset of S has a smaller mask
      const k = popcount(S);
      let vl = BIG;
      g.fill(BIG);
      for (let j = 0; j < P; j++) {
        const m = masks[j];
        if ((S & m) !== m) continue;
        let vlead, vfol;
        if (sizes[j] === k) vlead = vfol = m === lone2 ? BIG : 0;     // j = S: going out
        else {
          const R = S ^ m;
          vlead = Math.min(pl[j] * VL[R] + (1 - pl[j]) * (1 + VN[R]), BIG);
          vfol = Math.min(pf[j] * VL[R] + (1 - pf[j]) * (1 + VN[R]), BIG);
        }
        if (vlead < vl) vl = vlead;
        if (vfol < g[classes[j]]) g[classes[j]] = vfol;
      }
      for (const [lo, hi] of TYPE_RANGES) {     // h_c: the best beat among strictly higher classes
        let best = BIG;
        for (let c = hi - 1; c >= lo; c--) { h[c] = best; if (g[c] < best) best = g[c]; }
      }
      VL[S] = vl;
      // _solve_no_lead: V = min over k of (G_k + 1 - W_k) / W_k over the k smallest h (stable order).
      finite.length = 0;
      for (const c of active) if (h[c] < BIG) finite.push(c);
      finite.sort((a, b) => (h[a] - h[b]) || (a - b));
      let W = 0, G = 0, V = BIG;
      for (const c of finite) {
        W += rates.w[c];
        G += rates.w[c] * h[c];
        const v = (G + 1 - W) / W;
        if (v < V) V = v;
      }
      VN[S] = Math.min(V, BIG);
    }
    return { cards, VL, VN };
  }

  // ---------------------------------------------------------------- the ALP's dual LP

  /** alpprices._DualLP: columns (usage and flow variables), equality rows A lam = c, cost b. */
  function buildDual(cards, rates, start) {
    const n = cards.length, full = (1 << n) - 1;
    const { plays, masks, classes, lone2 } = handPlays(cards);
    const P = plays.length;
    const inner = [], canEnd = [];
    for (let j = 0; j < P; j++) {
      if (masks[j] !== full) inner.push(j);
      if (masks[j] !== lone2) canEnd.push(j);
    }
    const pl = j => rates.p_lead[classes[j]], pf = j => rates.p_f[classes[j]];
    const playClasses = [...new Set(classes)].sort((a, b) => a - b);
    const buckets = new Map();       // id -> { lo, key, weight }: opponents' leads by the lowest class of mine above them
    const chainNext = new Map();
    for (const [lo, hi] of TYPE_RANGES) {
      const mine = playClasses.filter(d => lo <= d && d < hi);
      for (let i = 0; i + 1 < mine.length; i++) chainNext.set(mine[i], mine[i + 1]);
      for (let c = lo; c < hi; c++) {
        if (!(rates.w[c] > 0)) continue;
        const above = mine.find(d => d > c);
        const key = above === undefined ? null : above;
        const id = `${lo}:${key}`;
        if (!buckets.has(id)) buckets.set(id, { lo, key, weight: 0 });
        buckets.get(id).weight += rates.w[c];
      }
    }
    const chain = [...chainNext.keys()];
    const chainPrev = new Map([...chainNext].map(([a, b]) => [b, a]));

    const cols = new Map(), cost = [];
    const col = (key, c) => { cols.set(key, cost.length); cost.push(c); };
    for (const j of inner) { col(`lead:${j}`, 1 - pl(j)); col(`beat:${j}`, 1 - pf(j)); }
    for (const j of canEnd) { col(`last_lead:${j}`, 0); col(`last_beat:${j}`, 0); }
    for (const [id, bk] of buckets) { col(`pass:${id}`, 1); if (bk.key !== null) col(`up:${id}`, 0); }
    for (const d of chain) col(`chain:${d}`, 0);
    col('t', 0);

    const ncol = cost.length;
    const colRows = Array.from({ length: ncol }, () => []);   // [row, coef] per column
    const rhs = [], rowIndex = new Map();
    let nrow = 0;
    const row = (name, value, terms) => {
      for (const [key, coef] of terms) if (cols.has(key)) colRows[cols.get(key)].push([nrow, coef]);
      rowIndex.set(name, nrow++);
      rhs.push(value);
    };
    for (let i = 0; i < n; i++) {
      const terms = [];
      for (let j = 0; j < P; j++) if (masks[j] >> i & 1) for (const r of ROLES) terms.push([`${r}:${j}`, 1]);
      row(`pi:${i}`, 1, terms);
    }
    row('theta_L', start === 'L' ? 1 : 0,
      inner.map(j => [`lead:${j}`, 1 - pl(j)]).concat(canEnd.map(j => [`last_lead:${j}`, 1]),
        inner.map(j => [`beat:${j}`, -pf(j)])));
    row('theta_N', start === 'N' ? 1 : 0,
      [['t', 1]].concat(inner.map(j => [`lead:${j}`, -(1 - pl(j))]), inner.map(j => [`beat:${j}`, -(1 - pf(j))]),
        [...buckets.keys()].map(id => [`pass:${id}`, -1])));
    for (const [id, bk] of buckets) row(`a:${id}`, 0, [[`pass:${id}`, 1], [`up:${id}`, 1], ['t', -bk.weight]]);
    for (const d of playClasses) {
      const terms = inner.filter(j => classes[j] === d).map(j => [`beat:${j}`, 1])
        .concat(canEnd.filter(j => classes[j] === d).map(j => [`last_beat:${j}`, 1]));
      terms.push([`chain:${d}`, 1]);
      if (chainPrev.has(d)) terms.push([`chain:${chainPrev.get(d)}`, -1]);
      const lo = TYPE_RANGES.find(([a, b]) => a <= d && d < b)[0];
      terms.push([`up:${lo}:${d}`, -1]);
      row(`e:${d}`, 0, terms);
    }
    // usage of each play: the columns of its roles
    const playCols = plays.map((_, j) => ROLES.map(r => cols.get(`${r}:${j}`)).filter(c => c !== undefined));
    const colPlay = new Int32Array(ncol).fill(-1);
    playCols.forEach((cs, j) => cs.forEach(c => { colPlay[c] = j; }));
    return { cards, plays, masks, classes, cols, cost, colRows, rhs, rowIndex, nrow, ncol, playCols, colPlay };
  }

  // ---------------------------------------------------------------- simplex

  /**
   * min cost.lam  s.t.  A lam = rhs (rhs >= 0),  sum of lam over each cut's columns <= 1,  lam >= 0.
   * Dense two-phase tableau. Returns { status: 'optimal', x, value, y } (y: duals of the equality
   * rows, then of the cut rows) or { status: 'infeasible' }.
   */
  function simplex(lp, cutCols) {
    const m = lp.nrow, k = cutCols.length, R = m + k, n = lp.ncol;
    const N = n + k + m;                   // columns: lam, cut slacks, artificials
    const T = Array.from({ length: R }, () => new Float64Array(N + 1));
    for (let j = 0; j < n; j++) for (const [r, v] of lp.colRows[j]) T[r][j] = v;
    cutCols.forEach((cs, q) => { for (const j of cs) T[m + q][j] += 1; T[m + q][n + q] = 1; T[m + q][N] = 1; });
    for (let r = 0; r < m; r++) { T[r][n + k + r] = 1; T[r][N] = lp.rhs[r]; }
    const basis = [];
    for (let r = 0; r < m; r++) basis.push(n + k + r);
    for (let q = 0; q < k; q++) basis.push(n + q);
    const artificial = j => j >= n + k;

    const pivot = (r, e, d) => {
      const row = T[r], p = row[e];
      for (let c = 0; c <= N; c++) row[c] /= p;
      for (let rr = 0; rr < R; rr++) {
        if (rr === r) continue;
        const f = T[rr][e];
        if (f === 0) continue;
        const other = T[rr];
        for (let c = 0; c <= N; c++) other[c] -= f * row[c];
      }
      const f = d[e];
      if (f !== 0) for (let c = 0; c <= N; c++) d[c] -= f * row[c];
      basis[r] = e;
    };
    // d: reduced costs (d[N] = minus the objective), for a cost vector over the columns
    const reducedCosts = cost => {
      const d = new Float64Array(N + 1);
      for (let j = 0; j < N; j++) d[j] = cost(j);
      for (let r = 0; r < R; r++) {
        const cb = cost(basis[r]);
        if (cb === 0) continue;
        for (let c = 0; c <= N; c++) d[c] -= cb * T[r][c];
      }
      return d;
    };
    const run = (d, allowed) => {
      let degenerate = 0;
      for (let iter = 0; ; iter++) {
        if (iter > 50000) throw new Error('alp.js: simplex did not converge');
        let e = -1;
        if (degenerate < 50) {
          let most = -1e-9;
          for (let j = 0; j < N; j++) if (d[j] < most && allowed(j)) { most = d[j]; e = j; }
        } else {
          for (let j = 0; j < N; j++) if (d[j] < -1e-9 && allowed(j)) { e = j; break; }
        }
        if (e < 0) return;
        let r = -1, best = Infinity;
        for (let rr = 0; rr < R; rr++) {
          const a = T[rr][e];
          if (a <= 1e-11) continue;
          const ratio = Math.max(0, T[rr][N]) / a;
          if (ratio < best - 1e-12 || (Math.abs(ratio - best) <= 1e-12 && basis[rr] < basis[r])) { best = ratio; r = rr; }
        }
        if (r < 0) throw new Error('alp.js: LP unbounded');
        degenerate = best <= 1e-12 ? degenerate + 1 : 0;
        pivot(r, e, d);
      }
    };
    // Phase 1: minimize the artificials.
    const d1 = reducedCosts(j => (artificial(j) ? 1 : 0));
    run(d1, j => !artificial(j));
    let infeas = 0;
    for (let r = 0; r < R; r++) if (artificial(basis[r])) infeas += Math.max(0, T[r][N]);
    if (infeas > 1e-9) return { status: 'infeasible' };
    // Drive the artificials out of the basis (a row with no other entry is redundant and stays).
    const dummy = new Float64Array(N + 1);
    for (let r = 0; r < R; r++) {
      if (!artificial(basis[r])) continue;
      let e = -1, big = 1e-9;
      for (let j = 0; j < n + k; j++) if (Math.abs(T[r][j]) > big) { big = Math.abs(T[r][j]); e = j; }
      if (e >= 0) pivot(r, e, dummy);
    }
    // Phase 2.
    const cost = j => (j < n ? lp.cost[j] : 0);
    const d = reducedCosts(cost);
    run(d, j => !artificial(j));
    const x = new Float64Array(n);
    for (let r = 0; r < R; r++) if (basis[r] < n) x[basis[r]] = Math.max(0, T[r][N]);
    let value = 0;
    for (let j = 0; j < n; j++) value += lp.cost[j] * x[j];
    // Duals: the reduced cost of a unit column of cost 0 is minus its row's dual.
    const y = new Float64Array(R);
    for (let r = 0; r < m; r++) y[r] = -d[n + k + r];
    for (let q = 0; q < k; q++) y[m + q] = -d[n + q];
    return { status: 'optimal', x, value, y };
  }

  // ---------------------------------------------------------------- projections

  /**
   * The point of { y : g_i.y = h_i (i < nEq),  g_i.y <= h_i (i >= nEq) } nearest to u0, by a primal
   * active-set method from the feasible point y0. rows[i] = { idx, val } (sparse). The working
   * set's rows are kept as an orthonormal basis Q (Gram-Schmidt applied twice) with R = Q' G_W,
   * updated when a row is added and rebuilt past a dropped one. Equality rows are always in the
   * working set (dependent ones are passed over). At the end y is recomputed from the working set
   * (y = Q s + (I - QQ') u0 with R's = h_W), which removes the drift of the steps; u0 may be far
   * away (|u0| ~ 1 / eps). Returns { y, converged }.
   */
  function project(rows, h, u0, y0, nEq = 0) {
    const d = y0.length, nr = rows.length;
    const y = Float64Array.from(y0);
    const sdot = (i, v) => { const { idx, val } = rows[i]; let s = 0; for (let t = 0; t < idx.length; t++) s += val[t] * v[idx[t]]; return s; };
    const rowNorm = rows.map(({ val }) => { let s = 0; for (let t = 0; t < val.length; t++) s += val[t] * val[t]; return Math.sqrt(s); });
    const dot = (a, b) => { let s = 0; for (let t = 0; t < d; t++) s += a[t] * b[t]; return s; };
    let W = [], Q = [], Rc = [];          // Rc[a][i] = Q[i] . g_{W[a]}, i <= a
    const residual = i => {               // g_i minus its projection on span(Q), and the coefficients
      const v = new Float64Array(d);
      const { idx, val } = rows[i];
      for (let t = 0; t < idx.length; t++) v[idx[t]] += val[t];
      const r = new Float64Array(Q.length + 1);
      for (let pass = 0; pass < 2; pass++) {
        for (let a = 0; a < Q.length; a++) {
          const q = Q[a], s = dot(q, v);
          r[a] += s;
          for (let t = 0; t < d; t++) v[t] -= s * q[t];
        }
      }
      return { v, r, norm: Math.sqrt(dot(v, v)) };
    };
    const add = i => {
      if (Q.length >= d) return false;
      const { v, r, norm } = residual(i);
      if (norm <= 1e-9 * rowNorm[i]) return false;
      for (let t = 0; t < d; t++) v[t] /= norm;
      r[Q.length] = norm;
      Q.push(v); Rc.push(r); W.push(i);
      return true;
    };
    const independent = i => Q.length < d && residual(i).norm > 1e-8 * rowNorm[i];
    const drop = a => {
      const rest = W.slice(a + 1);
      W = W.slice(0, a); Q = Q.slice(0, a); Rc = Rc.slice(0, a);
      for (const i of rest) add(i);
    };
    for (let i = 0; i < nEq; i++) add(i);
    const inW = new Uint8Array(nr);
    W.forEach(i => { inW[i] = 1; });

    const polish = () => {
      const L = W.length, s = new Float64Array(L);
      for (let a = 0; a < L; a++) {
        let v = h[W[a]];
        for (let b = 0; b < a; b++) v -= Rc[a][b] * s[b];
        s[a] = v / Rc[a][a];
      }
      const z = Float64Array.from(u0);
      for (let a = 0; a < L; a++) {
        const q = Q[a], c = s[a] - dot(q, u0);
        for (let t = 0; t < d; t++) z[t] += c * q[t];
      }
      let worst = 0;
      for (let i = 0; i < nr; i++) {
        const g = sdot(i, z) - h[i];
        worst = Math.max(worst, i < nEq ? Math.abs(g) : g);
      }
      if (worst <= 1e-9) y.set(z);
    };

    let stalled = 0;
    const r = new Float64Array(d), p = new Float64Array(d);
    for (let iter = 0; iter < 50 * (nr + d); iter++) {
      // p = r - Q Q' r, r = u0 - y: the step to the nearest point of the working set's face.
      for (let t = 0; t < d; t++) r[t] = u0[t] - y[t];
      const qr = Q.map(q => dot(q, r));
      p.set(r);
      for (let a = 0; a < Q.length; a++) { const q = Q[a], c = qr[a]; for (let t = 0; t < d; t++) p[t] -= c * q[t]; }
      if (Q.length >= d) p.fill(0);
      const scale = Math.max(1, Math.sqrt(dot(r, r)), Math.sqrt(dot(y, y)));
      const pNorm = Math.sqrt(dot(p, p));
      if (pNorm <= 1e-12 * scale) {
        // Multipliers: R mu = Q' r. Optimal if no inequality's is negative; else drop one.
        const L = W.length, mu = new Float64Array(L);
        for (let a = L - 1; a >= 0; a--) {
          let v = qr[a];
          for (let b = a + 1; b < L; b++) v -= Rc[b][a] * mu[b];
          mu[a] = v / Rc[a][a];
        }
        let out = -1;
        for (let a = 0; a < L; a++) {
          if (W[a] < nEq || mu[a] >= -1e-11 * scale) continue;
          if (out < 0 || (stalled > 50 ? W[a] < W[out] : mu[a] < mu[out])) out = a;
        }
        if (out < 0) { polish(); return { y, converged: true }; }
        drop(out);
        inW.fill(0);
        W.forEach(i => { inW[i] = 1; });
        stalled++;
        continue;
      }
      // Step along p to the first constraint it would cross (lowest-numbered among ties); one
      // that depends on the working set cannot block and is passed over.
      const candidates = [];
      for (let i = nEq; i < nr; i++) {
        if (inW[i]) continue;
        const gp = sdot(i, p);
        if (gp <= 1e-12 * pNorm * rowNorm[i]) continue;
        const a = Math.max(0, h[i] - sdot(i, y)) / gp;
        if (a < 1) candidates.push([a, i]);
      }
      candidates.sort((x, z) => (Math.abs(x[0] - z[0]) <= 1e-14 ? x[1] - z[1] : x[0] - z[0]));
      let alpha = 1, blocking = -1;
      for (const [a, i] of candidates) if (independent(i)) { alpha = a; blocking = i; break; }
      stalled = alpha > 1e-12 ? 0 : stalled + 1;
      for (let t = 0; t < d; t++) y[t] += alpha * p[t];
      if (blocking >= 0 && add(blocking)) inW[blocking] = 1;
    }
    return { y, converged: false };
  }

  /** Solve (H + delta I) x = g for a symmetric positive semidefinite H (dense rows), by Cholesky. */
  function cholSolve(H, g) {
    const n = g.length;
    let maxDiag = 1;
    for (let i = 0; i < n; i++) maxDiag = Math.max(maxDiag, H[i][i]);
    for (let delta = 1e-13 * maxDiag; ; delta *= 100) {
      const L = H.map(row => Float64Array.from(row));
      let ok = true;
      for (let j = 0; j < n && ok; j++) {
        let s = L[j][j] + delta;
        for (let t = 0; t < j; t++) s -= L[j][t] * L[j][t];
        if (!(s > 0)) { ok = false; break; }
        const d = Math.sqrt(s);
        L[j][j] = d;
        for (let i = j + 1; i < n; i++) {
          let v = L[i][j];
          for (let t = 0; t < j; t++) v -= L[i][t] * L[j][t];
          L[i][j] = v / d;
        }
      }
      if (!ok) continue;
      const x = Float64Array.from(g);
      for (let i = 0; i < n; i++) { for (let t = 0; t < i; t++) x[i] -= L[i][t] * x[t]; x[i] /= L[i][i]; }
      for (let i = n - 1; i >= 0; i--) { for (let t = i + 1; t < n; t++) x[i] -= L[t][i] * x[t]; x[i] /= L[i][i]; }
      return x;
    }
  }

  /**
   * The usage QP at eps (alpprices._usage_qp):  min b'lam + (eps/2)|lam|^2  s.t.  A lam = c,
   * G lam <= 1, lam >= 0,  through its dual in u = (v, w), w <= 0:
   *     max  c'v + 1'w - (1/2eps) |(M'u - b)_+|^2,   lam = (M'u - b)_+ / eps,
   * with M's columns cols[j] (sparse over the m equality rows and the k cuts) and rhs = (c, 1).
   * Semismooth Newton with an exact line search (the objective is piecewise quadratic along a
   * line); the cuts' duals by an active set (free, or fixed at 0). From u0. Returns { lam, u }.
   */
  function usageQP(cols, b, rhs, m, k, eps, u0) {
    const n = cols.length, dim = m + k;
    const u = Float64Array.from(u0);
    const free = new Uint8Array(dim).fill(1);
    for (let q = 0; q < k; q++) if (!(u[m + q] < 0)) { u[m + q] = 0; free[m + q] = 0; }
    const s = new Float64Array(n), lam = new Float64Array(n), grad = new Float64Array(dim);
    const evaluate = () => {
      grad.set(rhs);
      for (let j = 0; j < n; j++) {
        const { idx, val } = cols[j];
        let v = -b[j];
        for (let t = 0; t < idx.length; t++) v += val[t] * u[idx[t]];
        s[j] = v;
        lam[j] = v > 0 ? v / eps : 0;
        if (v > 0) for (let t = 0; t < idx.length; t++) grad[idx[t]] -= val[t] * lam[j];
      }
      let g = 0;
      for (let i = 0; i < dim; i++) if (free[i]) g = Math.max(g, Math.abs(grad[i]));
      return g;
    };
    const newton = () => {
      for (let it = 0; it < 200; it++) {
        const gmax = evaluate();
        if (gmax <= 1e-12) return;
        const F = [], pos = new Int32Array(dim).fill(-1);
        for (let i = 0; i < dim; i++) if (free[i]) { pos[i] = F.length; F.push(i); }
        const H = F.map(() => new Float64Array(F.length));
        for (let j = 0; j < n; j++) {
          if (s[j] <= -1e-12) continue;          // active columns, and those at the kink
          const { idx, val } = cols[j];
          for (let a = 0; a < idx.length; a++) {
            const pa = pos[idx[a]];
            if (pa < 0) continue;
            for (let c = 0; c < idx.length; c++) {
              const pc = pos[idx[c]];
              if (pc >= 0) H[pa][pc] += val[a] * val[c] / eps;
            }
          }
        }
        const step = cholSolve(H, Float64Array.from(F, i => grad[i]));
        const D = new Float64Array(dim);
        F.forEach((i, a) => { D[i] = step[a]; });
        // Exact line search: phi'(t) = rhs.D - sum_j gD_j (s_j + t gD_j)_+ / eps, nonincreasing.
        const gD = new Float64Array(n);
        let alpha = 0, beta = 0;
        for (let i = 0; i < dim; i++) alpha += rhs[i] * D[i];
        const events = [];
        for (let j = 0; j < n; j++) {
          const { idx, val } = cols[j];
          let v = 0;
          for (let t = 0; t < idx.length; t++) v += val[t] * D[idx[t]];
          gD[j] = v;
          const on = s[j] > 0 || (s[j] === 0 && v > 0);
          if (on) { alpha -= v * s[j] / eps; beta += v * v / eps; }
          if (v !== 0) {
            const tj = -s[j] / v;
            if (tj > 0 && (on ? v < 0 : v > 0)) events.push([tj, j, on]);
          }
        }
        events.sort((x, z) => x[0] - z[0]);
        let t = Infinity, from = 0;
        for (const [tj, j, on] of events) {
          if (alpha - beta * tj <= 0) break;      // the root lies before this breakpoint
          const v = gD[j];
          if (on) { alpha += v * s[j] / eps; beta -= v * v / eps; }     // column j leaves
          else { alpha -= v * s[j] / eps; beta += v * v / eps; }        // column j enters
          from = tj;
        }
        t = beta > 0 ? alpha / beta : from;
        if (!(t > 0) || !isFinite(t)) return;
        for (let i = 0; i < dim; i++) u[i] += t * D[i];
      }
    };
    for (let outer = 0; outer < 4 * k + 4; outer++) {
      newton();
      evaluate();
      let fix = -1, release = -1, worst = 1e-12, worstViol = 1e-10;
      for (let q = 0; q < k; q++) {
        if (free[m + q] && u[m + q] > worst) { worst = u[m + q]; fix = q; }
        if (!free[m + q] && -grad[m + q] > worstViol) { worstViol = -grad[m + q]; release = q; }   // G_q lam - 1 > 0
      }
      if (fix >= 0) { free[m + fix] = 0; u[m + fix] = 0; continue; }
      if (release >= 0) { free[m + release] = 1; continue; }
      break;
    }
    evaluate();
    return { lam: Float64Array.from(lam), u };
  }

  const sparseRow = (idx, val) => ({ idx: Int32Array.from(idx), val: Float64Array.from(val) });

  // ---------------------------------------------------------------- the ALP price model

  function makeALP(rates, cacheSize = 20000) {
    const cache = new Map(), dpCache = new Map();

    function hopeless(lp, start) {
      const zero = () => new Float64Array(lp.plays.length);
      return { hand: lp.cards, start, plays: lp.plays, prices: new Map(lp.cards.map(c => [c, 0])), thetaL: 0, thetaN: 0,
               cuts: [], cutDuals: [], usage: { lead: zero(), beat: zero(), last_lead: zero(), last_beat: zero() },
               value: BIG, hopeless: true, delta: 0, totalUsage: zero() };
    }

    function solveHand(cards, start) {
      const lp = buildDual(cards, rates, start);
      const P = lp.plays.length;
      const share = (i, j) => (lp.masks[i] & lp.masks[j]) !== 0;
      const usageOf = x => {
        const U = new Float64Array(P);
        lp.playCols.forEach((cs, j) => { let s = 0; for (const c of cs) s += x[c]; U[j] = s; });
        return U;
      };
      // 1. The LP with clique cuts, by cutting planes (as alpprices.py: at most 50 rounds).
      let cuts = [], sol = null;
      for (let round = 0; round < 50; round++) {
        sol = simplex(lp, cuts.map(q => q.flatMap(j => lp.playCols[j])));
        if (sol.status !== 'optimal') return hopeless(lp, start);
        const fresh = LP.violatedCliques(usageOf(sol.x), share);
        if (!fresh.length) break;
        cuts = cuts.concat(fresh);
      }
      const z = sol.value, m = lp.nrow, k = cuts.length, dim = m + k;
      const inCut = cuts.map(q => { const s = new Uint8Array(lp.ncol); for (const j of q) for (const c of lp.playCols[j]) s[c] = 1; return s; });

      // 2. Prices: the ALP regularized, max c'v + 1'w - (eps/2)(|v|^2 + |w|^2)  s.t.  A'v + G'w <= b,
      //    w <= 0: the projection of (c, 1) / eps onto that set. eps from 1e-3, divided by 10 while
      //    the LP value lost exceeds 1e-6 relative (down to 1e-6), as alpprices.py.
      const rows = [], h = [];
      for (let j = 0; j < lp.ncol; j++) {
        const idx = lp.colRows[j].map(([r]) => r), val = lp.colRows[j].map(([, v]) => v);
        for (let q = 0; q < k; q++) if (inCut[q][j]) { idx.push(m + q); val.push(1); }
        rows.push(sparseRow(idx, val)); h.push(lp.cost[j]);
      }
      const colsM = rows.slice();
      for (let q = 0; q < k; q++) { rows.push(sparseRow([m + q], [1])); h.push(0); }
      const target = new Float64Array(dim);          // (c, 1)
      for (let r = 0; r < m; r++) target[r] = lp.rhs[r];
      for (let q = 0; q < k; q++) target[m + q] = 1;
      const y0 = new Float64Array(dim);
      y0.set(sol.y.subarray(0, Math.min(dim, sol.y.length)));
      const tol = 1e-6 * Math.max(1, Math.abs(z));
      let u, eps = EPS0, priceLoss = [];
      for (;;) {
        const pr = project(rows, h, target.map(t => t / eps), y0);
        if (!pr.converged && typeof console !== 'undefined') console.warn('alp.js: price QP did not converge for', cards.join(','), start, eps);
        u = pr.y;
        let value = 0;
        for (let i = 0; i < dim; i++) value += target[i] * u[i];
        priceLoss.push(Math.abs(z - value));
        if (Math.abs(z - value) <= tol || eps / 10 < MIN_EPS) break;
        eps /= 10;
      }
      const priceEps = eps, usageLoss = [];

      // 3. Usage: min b'lam + (eps/2)|lam|^2  s.t.  A lam = c, G lam <= 1, lam >= 0; the same eps rule.
      let lam, ue = y0;
      for (eps = EPS0; ; eps /= 10) {
        const res = usageQP(colsM, lp.cost, target, m, k, eps, ue);
        lam = res.lam;
        ue = res.u;
        let value = 0;
        for (let j = 0; j < lp.ncol; j++) value += lp.cost[j] * lam[j];
        usageLoss.push(Math.abs(value - z));
        if (Math.abs(value - z) <= tol || eps / 10 < MIN_EPS) break;
      }

      const prices = new Map(cards.map((c, i) => [c, u[lp.rowIndex.get(`pi:${i}`)]]));
      const usage = {};
      for (const role of ROLES) {
        const arr = new Float64Array(P);
        for (let j = 0; j < P; j++) { const c = lp.cols.get(`${role}:${j}`); if (c !== undefined) arr[j] = lam[c]; }
        usage[role] = arr;
      }
      const totalUsage = new Float64Array(P);
      for (const role of ROLES) for (let j = 0; j < P; j++) totalUsage[j] += usage[role][j];
      const thetaL = u[lp.rowIndex.get('theta_L')], thetaN = u[lp.rowIndex.get('theta_N')];
      return { hand: cards, start, plays: lp.plays, prices, thetaL, thetaN, cuts, cutDuals: Array.from(u.subarray(m)),
               usage, totalUsage, value: z, hopeless: false, delta: thetaN - thetaL,
               eps: priceEps, usageEps: eps, priceLoss, usageLoss };
    }

    return {
      rates,
      /** The cut ALP for a hand in state start ('L' in control, 'N' not), cached. */
      hand(cards, start = 'L') {
        const sorted = E.sortCards(cards);
        const key = start + sorted.join(',');
        let ap = cache.get(key);
        if (!ap) {
          if (cache.size >= cacheSize) cache.clear();
          ap = solveHand(sorted, start);
          cache.set(key, ap);
        }
        return ap;
      },
      /** The going-out DP on a starting hand: { cards, index (card -> bit), VL, VN }, cached. */
      dp(cards) {
        const sorted = E.sortCards(cards);
        const key = sorted.join(',');
        let r = dpCache.get(key);
        if (!r) {
          if (dpCache.size >= 64) dpCache.clear();
          const { VL, VN } = solveDP(sorted, rates);
          r = { cards: sorted, index: new Map(sorted.map((c, i) => [c, i])), VL, VN };
          dpCache.set(key, r);
        }
        return r;
      },
    };
  }

  return { BIG, makeALP, solveDP, buildDual, simplex, project, usageQP, handPlays };
});
