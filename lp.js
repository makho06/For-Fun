/*
 * Card prices for Big 2: the partition LP of python/prices.py, in plain JavaScript.
 *
 * For a hand H the columns are every play H can make, each costing 1 + (1 - p), with p the
 * play's trick-win rate (python/trickstats.py). The LP is
 *     min sum_c cost(c) x_c   s.t.  sum_{c contains k} x_c = 1  for each card k,  x >= 0,
 * tightened by clique cuts (sets of plays that pairwise share a card: sum x_c <= 1), found by
 * cutting planes exactly as in Python (networkx's maximum-weight-clique search, ported line by
 * line). The card prices are the minimum-norm optimal dual, which is unique.
 *
 * Solvers: a dense simplex with Bland's rule, started from the all-singles basis (always
 * feasible); an active-set method for the minimum-norm dual, started from the simplex's dual.
 * Where the LP's optimum is unique this gives the same cuts and prices as Gurobi does in Python.
 *
 *   const pm = Big2LP.makePriceModel(rates);    // rates: trick-win rate by class (182 numbers)
 *   const hp = pm.hand([0, 5, 9, ...]);         // cost, prices, partition, plays, costs, cuts, ...
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./engine.js'));
  else { root.Big2LP = factory(root.Big2Engine); (root.Big2Factories = root.Big2Factories || {}).lp = factory; }
})(typeof self !== 'undefined' ? self : this, function (E) {
  'use strict';

  // ---------------------------------------------------------------- trick-win rates

  /** Class of a play in the trick-win table (python/trickstats.py class_of). */
  function classOf(play) {
    if (play.type === 'single') return play.cards[0];
    if (play.type === 'pair') return 52 + play.cards[1];
    if (play.type === 'triple') return 104 + E.rankOf(play.cards[0]);
    const top = Math.floor(Math.floor(play.strength / 4) / 28561) % 13;   // 13^4 = 28561
    return 117 + E.FIVE_KINDS.indexOf(play.kind) * 13 + top;
  }

  // ---------------------------------------------------------------- small linear algebra

  /** Solve M z = b (n x n, row arrays) by Gaussian elimination with partial pivoting. */
  function solve(M, b) {
    const n = b.length;
    const A = M.map((row, i) => row.slice().concat([b[i]]));
    for (let col = 0; col < n; col++) {
      let best = col;
      for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[best][col])) best = r;
      if (Math.abs(A[best][col]) < 1e-14) throw new Error('singular system');
      [A[col], A[best]] = [A[best], A[col]];
      const piv = A[col][col];
      for (let r = 0; r < n; r++) {
        if (r === col || A[r][col] === 0) continue;
        const f = A[r][col] / piv;
        for (let c = col; c <= n; c++) A[r][c] -= f * A[col][c];
      }
    }
    return A.map((row, i) => row[n] / row[i]);
  }

  // ---------------------------------------------------------------- the partition LP

  /**
   * min cost.x  s.t.  card rows: sum of plays containing the card = 1;  cut rows: sum <= 1;  x >= 0.
   * cols[j]: the card rows of play j. Returns { x, value, basis, y } with y the duals of all rows
   * (card rows, then cut rows), or throws if it does not converge.
   */
  function solveLP(m, cols, cost, cuts) {
    const n = cols.length, k = cuts.length, R = m + k, N = n + k;
    // Dense tableau over plays and the cut rows' slacks.
    const T = Array.from({ length: R }, () => new Float64Array(N + 1));
    for (let j = 0; j < n; j++) for (const r of cols[j]) T[r][j] = 1;
    cuts.forEach((q, i) => { for (const j of q) T[m + i][j] = 1; T[m + i][n + i] = 1; });
    for (let r = 0; r < R; r++) T[r][N] = 1;
    const c = new Float64Array(N);
    for (let j = 0; j < n; j++) c[j] = cost[j];
    // Start from the singles (columns 0..m-1 cover rows 0..m-1) and the slacks.
    const basis = [];
    for (let r = 0; r < m; r++) basis.push(r);
    for (let i = 0; i < k; i++) basis.push(n + i);
    const pivot = (r, e) => {
      const row = T[r], p = row[e];
      for (let cc = 0; cc <= N; cc++) row[cc] /= p;
      for (let rr = 0; rr < R; rr++) {
        if (rr === r) continue;
        const f = T[rr][e];
        if (f === 0) continue;
        const other = T[rr];
        for (let cc = 0; cc <= N; cc++) other[cc] -= f * row[cc];
      }
      basis[r] = e;
    };
    for (let r = 0; r < R; r++) pivot(r, basis[r]);   // canonical form for the starting basis
    const reduced = () => {
      const d = Float64Array.from(c);
      for (let r = 0; r < R; r++) {
        const cb = c[basis[r]];
        if (cb === 0) continue;
        for (let j = 0; j < N; j++) d[j] -= cb * T[r][j];
      }
      return d;
    };
    let d = reduced();
    let degenerate = 0;              // pivots in a row that did not move: then Bland's rule, which cannot cycle
    for (let iter = 0; ; iter++) {
      if (iter > 20000) throw new Error('simplex did not converge');
      let e = -1;
      if (degenerate < 50) {
        let most = -1e-9;
        for (let j = 0; j < N; j++) if (d[j] < most) { most = d[j]; e = j; }   // most negative reduced cost
      } else {
        for (let j = 0; j < N; j++) if (d[j] < -1e-9) { e = j; break; }       // Bland: lowest index
      }
      if (e < 0) break;
      let r = -1, best = Infinity;
      for (let rr = 0; rr < R; rr++) {
        const a = T[rr][e];
        if (a <= 1e-11) continue;
        const ratio = Math.max(0, T[rr][N]) / a;
        if (ratio < best - 1e-12 || (Math.abs(ratio - best) <= 1e-12 && basis[rr] < basis[r])) { best = ratio; r = rr; }
      }
      if (r < 0) throw new Error('LP unbounded');
      degenerate = best <= 1e-12 ? degenerate + 1 : 0;
      pivot(r, e);
      const f = d[e];
      for (let j = 0; j < N; j++) d[j] -= f * T[r][j];
    }
    // Clean values from the final basis: B x_B = 1 and B' y = c_B.
    const colOf = j => {
      const v = new Array(R).fill(0);
      if (j < n) {
        for (const r of cols[j]) v[r] = 1;
        cuts.forEach((q, i) => { if (q.includes(j)) v[m + i] = 1; });
      } else v[m + (j - n)] = 1;
      return v;
    };
    const B = basis.map(colOf);                       // B[r] = column of the r-th basic variable
    const Bmat = Array.from({ length: R }, (_, i) => basis.map((_, r) => B[r][i]));
    const xb = solve(Bmat, new Array(R).fill(1));
    const y = solve(B, basis.map(j => c[j]));         // rows of B' are the basic columns
    const x = new Float64Array(n);
    basis.forEach((j, r) => { if (j < n) x[j] = Math.abs(xb[r]) < 1e-12 ? 0 : xb[r]; });
    let value = 0;
    for (let j = 0; j < n; j++) value += cost[j] * x[j];
    return { x, value, y };
  }

  // ---------------------------------------------------------------- clique cuts

  /** Python's round(): halves go to the even integer. */
  function pyRound(v) {
    const f = Math.floor(v), diff = v - f;
    if (diff > 0.5) return f + 1;
    if (diff < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  /**
   * networkx.max_weight_clique, ported: nodes (in insertion order), integer weights, adjacency.
   * Returns [clique, weight] with the same choice among ties as networkx.
   */
  function maxWeightClique(nodes, weight, adj) {
    let incumbent = [], incumbentWeight = 0;
    const greedyIndependentSet = P => {
      const out = [];
      P = P.slice();
      while (P.length) {
        const v = P[0];
        out.push(v);
        P = P.filter(w => v !== w && !adj(v, w));
      }
      return out;
    };
    const findBranchingNodes = (P, target) => {
      const residual = new Map(P.map(v => [v, weight.get(v)]));
      let total = 0;
      P = P.slice();
      while (P.length) {
        const ind = greedyIndependentSet(P);
        const minW = Math.min(...ind.map(v => residual.get(v)));
        total += minW;
        if (total > target) break;
        for (const v of ind) residual.set(v, residual.get(v) - minW);
        P = P.filter(v => residual.get(v) !== 0);
      }
      return P;
    };
    const expand = (C, Cw, P) => {
      if (Cw > incumbentWeight) { incumbent = C.slice(); incumbentWeight = Cw; }
      const branching = findBranchingNodes(P, incumbentWeight - Cw);
      while (branching.length) {
        const v = branching.pop();
        P.splice(P.indexOf(v), 1);
        const newP = P.filter(w => adj(v, w));
        expand(C.concat([v]), Cw + weight.get(v), newP);
      }
    };
    const degree = new Map(nodes.map(v => [v, nodes.reduce((s, w) => s + (w !== v && adj(v, w) ? 1 : 0), 0)]));
    const pos = new Map(nodes.map((v, i) => [v, i]));
    const order = nodes.slice().sort((a, b) => degree.get(b) - degree.get(a) || pos.get(a) - pos.get(b))
      .filter(v => weight.get(v) > 0);
    expand([], 0, order);
    return [incumbent, incumbentWeight];
  }

  /** prices.py _violated_cliques: up to maxCuts violated clique inequalities for the solution x. */
  function violatedCliques(x, share, maxCuts = 10) {
    const n = x.length;
    let nodes = [];
    for (let j = 0; j < n; j++) if (x[j] > 1e-6 && x[j] < 1 - 1e-6) nodes.push(j);
    const weight = new Map(nodes.map(j => [j, pyRound(x[j] * 1e6)]));
    const adj = (i, j) => share(i, j);
    const byX = Array.from({ length: n }, (_, j) => j).sort((a, b) => (x[b] - x[a]) || (a - b));
    const cuts = [];
    while (nodes.length && cuts.length < maxCuts) {
      const [clique, w] = maxWeightClique(nodes, weight, adj);
      if (w <= 1e6 + 10) break;
      const q = new Set(clique);
      for (const j of byX) {
        if (q.has(j)) continue;
        let all = true;
        for (const i of q) if (!share(j, i)) { all = false; break; }
        if (all) q.add(j);
      }
      cuts.push([...q].sort((a, b) => a - b));
      const gone = new Set(clique);
      nodes = nodes.filter(j => !gone.has(j));
    }
    return cuts;
  }

  // ---------------------------------------------------------------- minimum-norm dual

  /**
   * The minimum-norm point of { y : G y <= h } (rows G[i], bounds h[i]), by a primal active-set
   * method started from the feasible point y0. The working set's rows are kept as an orthonormal
   * basis (Gram-Schmidt, applied twice), which stays accurate when they are nearly dependent.
   * Returns { y, converged }; y is always feasible, and the minimum-norm point if converged.
   */
  function minNorm(G, h, y0) {
    const d = y0.length, rows = G.length;
    const dot = (a, b) => { let s = 0; for (let i = 0; i < d; i++) s += a[i] * b[i]; return s; };
    const y = Float64Array.from(y0);

    // Q R = G_W' (columns: the working set's rows); null if a row depends on the others.
    function factor(W) {
      const Q = [], R = W.map(() => new Float64Array(W.length));
      for (let j = 0; j < W.length; j++) {
        const v = Float64Array.from(G[W[j]]);
        for (let pass = 0; pass < 2; pass++) {
          for (let i = 0; i < j; i++) {
            const r = dot(Q[i], v);
            R[i][j] += r;
            for (let t = 0; t < d; t++) v[t] -= r * Q[i][t];
          }
        }
        const norm = Math.sqrt(dot(v, v));
        if (norm <= 1e-9 * Math.sqrt(dot(G[W[j]], G[W[j]]))) return null;
        R[j][j] = norm;
        for (let t = 0; t < d; t++) v[t] /= norm;
        Q.push(v);
      }
      return { Q, R };
    }
    const independentOf = (Q, i) => {
      const v = Float64Array.from(G[i]);
      for (let pass = 0; pass < 2; pass++) {
        for (const q of Q) { const r = dot(q, v); for (let t = 0; t < d; t++) v[t] -= r * q[t]; }
      }
      return Math.sqrt(dot(v, v)) > 1e-8 * Math.sqrt(dot(G[i], G[i]));
    };

    // Working set: a linearly independent subset of the constraints active at y0.
    let W = [];
    let fac = factor(W);
    for (let i = 0; i < rows && W.length < d; i++) {
      if (Math.abs(h[i] - dot(G[i], y)) > 1e-9) continue;
      if (independentOf(fac.Q, i)) { W.push(i); fac = factor(W); }
    }

    let stalled = 0;
    for (let iter = 0; iter < 20 * (rows + d); iter++) {
      fac = fac || factor(W);
      const { Q, R } = fac;
      // p = -(y - Q Q' y): the step to the minimum-norm point of the working set's face.
      const qy = Q.map(q => dot(q, y));
      const p = new Float64Array(d);
      if (W.length < d) {
        for (let t = 0; t < d; t++) {
          let s = y[t];
          for (let a = 0; a < Q.length; a++) s -= qy[a] * Q[a][t];
          p[t] = -s;
        }
      }
      const pNorm = Math.sqrt(dot(p, p));
      if (pNorm <= 1e-9 * Math.max(1, Math.sqrt(dot(y, y)))) {
        // Multipliers: G_W' lambda = -y, i.e. R lambda = -Q' y. Optimal if none is negative;
        // otherwise drop one: the most negative, or after many steps without progress the
        // lowest-numbered (Bland's rule).
        const lambda = new Float64Array(W.length);
        for (let a = W.length - 1; a >= 0; a--) {
          let s = -qy[a];
          for (let b = a + 1; b < W.length; b++) s -= R[a][b] * lambda[b];
          lambda[a] = s / R[a][a];
        }
        let drop = -1;
        for (let a = 0; a < W.length; a++) {
          if (lambda[a] >= -1e-10) continue;
          if (drop < 0 || (stalled > 50 ? W[a] < W[drop] : lambda[a] < lambda[drop])) drop = a;
        }
        if (drop < 0) return { y, converged: true };
        W = W.filter((_, a) => a !== drop);
        fac = null;
        stalled++;
        continue;
      }
      // Step along p to the first constraint it would cross (lowest-numbered among ties). A
      // constraint that depends on the working set cannot block (only rounding makes it seem
      // to), and adding it would make the working set singular, so it is passed over.
      const inW = new Set(W);
      const candidates = [];
      for (let i = 0; i < rows; i++) {
        if (inW.has(i)) continue;
        const gp = dot(G[i], p);
        if (gp <= 1e-10 * pNorm) continue;
        const a = Math.max(0, h[i] - dot(G[i], y)) / gp;
        if (a < 1) candidates.push([a, i]);
      }
      candidates.sort((s, t) => (Math.abs(s[0] - t[0]) <= 1e-14 ? s[1] - t[1] : s[0] - t[0]));
      let alpha = 1, blocking = -1;
      for (const [a, i] of candidates) if (independentOf(Q, i)) { alpha = a; blocking = i; break; }
      stalled = alpha > 1e-12 ? 0 : stalled + 1;
      for (let t = 0; t < d; t++) y[t] += alpha * p[t];
      if (blocking >= 0) { W.push(blocking); fac = null; }
    }
    return { y, converged: false };
  }

  // ---------------------------------------------------------------- the price model

  function makePriceModel(rates, cacheSize = 20000) {
    const p = play => rates[classOf(play)];
    const playCost = play => 1 + (1 - p(play));
    const cache = new Map();

    function solveHand(cards) {
      const plays = E.allPlays(cards);
      const n = plays.length, m = cards.length;
      const costs = plays.map(playCost);
      const row = new Map(cards.map((c, i) => [c, i]));
      const cols = plays.map(pl => pl.cards.map(c => row.get(c)));
      // share(i, j): plays i and j have a card in common.
      const share01 = new Uint8Array(n * n);
      const byCard = cards.map(() => []);
      cols.forEach((rs, j) => rs.forEach(r => byCard[r].push(j)));
      for (const list of byCard) for (const i of list) for (const j of list) share01[i * n + j] = 1;
      const share = (i, j) => share01[i * n + j] === 1;

      // Cutting planes, as in prices.py.
      // Should an LP with more cuts ever fail numerically, the last round that solved is kept.
      let cuts = [], lp = null;
      for (let round = 0; round < 50; round++) {
        let next;
        try {
          next = solveLP(m, cols, costs, cuts);
        } catch (err) {
          if (!lp) throw err;
          cuts = lp.cuts;
          break;
        }
        lp = Object.assign(next, { cuts });
        const fresh = violatedCliques(lp.x, share);
        if (!fresh.length) break;
        cuts = cuts.concat(fresh);
      }
      const value = lp.value;
      const x = lp.x.map(v => Math.max(0, v));

      // Minimum-norm prices among the optimal duals: variables (card prices, clique prices).
      const k = cuts.length, dim = m + k;
      const G = [], h = [];
      for (let j = 0; j < n; j++) {
        const g = new Float64Array(dim);
        for (const r of cols[j]) g[r] = 1;
        G.push(g); h.push(costs[j]);
      }
      cuts.forEach((q, i) => { for (const j of q) G[j][m + i] = 1; });
      for (let i = 0; i < k; i++) { const g = new Float64Array(dim); g[m + i] = 1; G.push(g); h.push(0); }
      const all = new Float64Array(dim).fill(-1);
      G.push(all); h.push(-(value - 1e-9 * Math.max(1, Math.abs(value))));
      const y0 = Float64Array.from(lp.y.length === dim ? lp.y : lp.y.concat(new Array(dim - lp.y.length).fill(0)));
      const { y, converged } = minNorm(G, h, y0);
      if (!converged && typeof console !== 'undefined') console.warn('lp.js: minimum-norm prices did not converge for', cards.join(','));
      const prices = new Map(cards.map((c, i) => [c, y[i]]));
      const cliquePrices = Array.from(y.slice(m));

      const integral = x.every(v => v < 1e-6 || v > 1 - 1e-6);
      return { hand: cards.slice(), plays, costs, cost: value, prices, cuts, cliquePrices, x, integral,
               partition: roundSplit(plays, x, cards) };
    }

    /** prices.py _round: the plays with x = 1, or a greedy rounding by x. */
    function roundSplit(plays, x, cards) {
      const order = Array.from(x, (_, j) => j).sort((a, b) => (x[b] - x[a]) || (a - b));
      const chosen = [], used = new Set();
      for (const j of order) {
        if (x[j] < 1e-6) break;
        if (plays[j].cards.every(c => !used.has(c))) {
          chosen.push(plays[j]);
          plays[j].cards.forEach(c => used.add(c));
        }
      }
      for (const c of cards) if (!used.has(c)) chosen.push(E.classify([c]));
      return chosen;
    }

    return {
      p, playCost, classOf,
      hand(cards) {
        const sorted = E.sortCards(cards);
        const key = sorted.join(',');
        let hp = cache.get(key);
        if (!hp) {
          if (cache.size >= cacheSize) cache.clear();
          hp = solveHand(sorted);
          cache.set(key, hp);
        }
        return hp;
      },
    };
  }

  return { classOf, makePriceModel, solveLP, violatedCliques, maxWeightClique, minNorm };
});
