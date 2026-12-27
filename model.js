/*
 * The trained Big 2 transformer in the browser: python/features.py's state encoding and
 * python/model.py's network, ported to plain JavaScript, plus a player for the game.
 *
 *   const net = Big2Model.load(Big2Models.v2_dpres);  // models/<id>.js, written by python/export_web.py
 *   const agent = new Big2Model.ModelAgent(net);      // act(observation, legalActions), like ai.js's players
 *
 * The encoder needs the LP card prices of the hand (lp.js; for the v2 arm, the cut ALP and the
 * going-out DP of alp.js) and the heuristic's helpers (ai.js). Everything comes from the
 * observation, so the player sees only what its seat can see. Heads: mlp, dp and dp+res
 * (model.py).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory(require('./engine.js'), require('./ai.js'), require('./lp.js'), require('./alp.js'));
  } else {
    root.Big2Model = factory(root.Big2Engine, root.Big2AI, root.Big2LP, root.Big2ALP);
    (root.Big2Factories = root.Big2Factories || {}).model = factory;
  }
})(typeof self !== 'undefined' ? self : this, function (E, AI, LP, ALP) {
  'use strict';

  const HISTORY = 12;
  const CONTROL = 44;     // cards 44..51 are the aces and 2s
  const PASS_ARMS = { pass: [true, true, true], pass_noread: [true, true, false], v2: [true, true, true] };
  const ARMS = { both: [true, true], tokens: [true, false], moves: [false, true], neither: [false, false] };

  function armOptions(arm) {
    const [tokens, moves] = PASS_ARMS[arm] ? PASS_ARMS[arm].slice(0, 2) : ARMS[arm];
    const extras = !!PASS_ARMS[arm];
    return { tokens, moves, extras, readPasses: extras && PASS_ARMS[arm][2], passTable: extras, v2: arm === 'v2' };
  }

  const DP_CLIP = 50, ALP_CLIP = 8;     // features.py
  const clip = (v, c = ALP_CLIP) => Math.min(Math.max(v, -c), c);

  const cardsKey = cards => E.sortCards(cards).join(',');

  // ---------------------------------------------------------------- state encoding (features.py)

  function makeEncoder(W, priceModel, alp) {
    const opts = armOptions(W.arm);
    if (opts.v2 && !alp) throw new Error('the v2 arm needs the ALP model (alp.js)');
    if (!opts.tokens || !opts.moves) throw new Error('only arms with both LP paths are ported');
    const KIND = Object.fromEntries(W.kinds.map((k, i) => [k, i]));
    const COMBO = Object.fromEntries(W.combos.map((k, i) => [k, i]));
    const F = Object.fromEntries(W.features.map((k, i) => [k, i]));
    const FA = Object.fromEntries(W.action_features.map((k, i) => [k, i]));
    const NO_CARD = 52, NO_SEAT = W.no_seat, NO_GROUP = W.no_group;
    const pm = priceModel;

    function controlFeatures(obs, unseen) {
      let minePlayed = 0;
      for (const h of obs.history) if (h.seat === obs.seat && h.type === 'play') for (const c of h.cards) if (c >= CONTROL) minePlayed++;
      const topUnseen = unseen.length ? Math.max(...unseen) : -1;
      const count = (cs, f) => cs.reduce((s, c) => s + (f(c) ? 1 : 0), 0);
      return {
        my_controls: count(obs.hand, c => c >= CONTROL) / 8,
        controls_out: count(unseen, c => c >= CONTROL) / 8,
        controls_mine_played: minePlayed / 8,
        controls_opp_played: (count(obs.played, c => c >= CONTROL) - minePlayed) / 8,
        boss_singles: count(obs.hand, c => c > topUnseen) / 4,
      };
    }

    function passReads(obs) {
      const reads = [];
      for (let s = 0; s < obs.numPlayers; s++) reads.push({ single: 1, pair: 1, triple: 1, five: 1, count: 0 });
      let onTable = null, trick = null;
      for (const h of obs.history) {
        if (h.trick !== trick) { onTable = null; trick = h.trick; }
        const r = reads[h.seat];
        if (h.type === 'play') {
          onTable = E.classify(h.cards);
          r[onTable.type] = 1;
        } else {
          r.count++;
          if (onTable) r[onTable.type] = Math.min(r[onTable.type], AI.percentile(onTable));
        }
      }
      return reads;
    }

    /**
     * LP version 2 for a decision (features.py v2_state): the cut ALP of my hand in my state (in
     * control when leading; a hopeless state falls back to in control) and the going-out DP of my
     * starting hand (my hand plus the cards I have played), with each play's usage and whether it
     * is a sure winner (only for plays the ALP uses).
     */
    function v2State(obs, unseen, maxOpp) {
      let ap = alp.hand(obs.hand, obs.currentPlay ? 'N' : 'L');
      if (ap.hopeless) ap = alp.hand(obs.hand, 'L');
      const initial = obs.hand.slice();
      for (const h of obs.history) if (h.seat === obs.seat && h.type === 'play') initial.push(...h.cards);
      const dp = alp.dp(initial);
      const bits = cs => cs.reduce((m, c) => m | (1 << dp.index.get(c)), 0);
      const U = ap.totalUsage;
      const boss = ap.plays.map((p, j) => (U[j] > 1e-6 && AI.isBoss(p, unseen, maxOpp) ? 1 : 0));
      let total = 0, sure = 0;
      for (let j = 0; j < U.length; j++) { total += U[j]; sure += U[j] * boss[j]; }
      return { ap, bits, VL: dp.VL, VN: dp.VN, U, boss, total, sure, hmask: bits(obs.hand) };
    }

    function encode(obs) {
      const n = obs.numPlayers, me = obs.seat;
      const rel = seat => ((seat - me) % n + n) % n;
      const rows = [];   // [kind, card, seat, combo, group, {feature: value}]
      const unseen = AI.unseenCards(obs);
      const oppCounts = [];
      for (let k = 1; k < n; k++) oppCounts.push(obs.handCounts[(me + k) % n]);
      const maxOpp = Math.max(...oppCounts);
      const passed = new Set();
      if (obs.currentPlay) {
        for (let i = obs.history.length - 1; i >= 0; i--) {
          if (obs.history[i].type === 'play') break;
          passed.add(obs.history[i].seat);
        }
      }
      const hp = opts.v2 ? null : pm.hand(obs.hand);
      const v2 = opts.v2 ? v2State(obs, unseen, maxOpp) : null;
      const boss = play => AI.isBoss(play, unseen, maxOpp);

      const context = {
        cards_left: obs.hand.length / 13, leading: obs.currentPlay ? 0 : 1, must_3d: obs.mustInclude3D ? 1 : 0,
        next_one_card: obs.handCounts[(me + 1) % n] === 1 ? 1 : 0, passes: obs.passesInRow / 3, trick: obs.trick / 20,
      };
      if (hp) Object.assign(context, { lp_cost: hp.cost / 13, lp_combos: hp.partition.length / 13 });
      if (opts.extras) {
        Object.assign(context, controlFeatures(obs, unseen));
        context.penalty = E.cardPenalty(obs.hand.length) / 39;
        context.ten_plus = obs.hand.length >= 10 ? 1 : 0;
        if (hp) {
          const sure = hp.partition.filter(boss).length;
          context.split_sure = sure / 13;
          context.split_losers = (hp.partition.length - sure) / 13;
          context.race = (hp.partition.length - Math.min(...oppCounts)) / 13;
        }
      }
      if (v2) {
        const { ap, VL, VN, hmask } = v2;
        Object.assign(context, {
          lp_cost: Math.min(ap.value, DP_CLIP) / 13, lp_combos: v2.total / 13, control_value: clip(ap.delta, 13) / 13,
          dp_in_control: Math.min(VL[hmask], DP_CLIP) / 13, dp_not_in_control: Math.min(VN[hmask], DP_CLIP) / 13,
        });
        if (opts.extras) {
          context.split_sure = v2.sure / 13;
          context.split_losers = (v2.total - v2.sure) / 13;
          context.race = (v2.total - Math.min(...oppCounts)) / 13;
        }
      }
      rows.push([KIND.context, NO_CARD, NO_SEAT, 0, NO_GROUP, context]);

      const reads = opts.readPasses ? passReads(obs) : null;
      for (let k = 1; k < n; k++) {
        const seat = (me + k) % n, count = obs.handCounts[seat];
        const f = { cards_left: count / 13, one_card: count === 1 ? 1 : 0, two_cards: count === 2 ? 1 : 0,
                    passed: passed.has(seat) ? 1 : 0 };
        if (opts.extras) {
          let played = 0;
          for (const h of obs.history) if (h.seat === seat && h.type === 'play') for (const c of h.cards) if (c >= CONTROL) played++;
          f.controls_opp_played = played / 8;
        }
        if (reads) {
          const r = reads[seat];
          Object.assign(f, { passed_single: r.single, passed_pair: r.pair, passed_triple: r.triple,
                             passed_five: r.five, pass_count: r.count / 10 });
        }
        rows.push([KIND.opponent, NO_CARD, k, 0, NO_GROUP, f]);
      }

      if (v2) {
        // Each card: its price, its reduced cost as a single (leading), the usage-weighted features
        // of the plays that use it, its expected uses by role; group and type: its most-used play.
        const { ap, U } = v2;
        const pLead = alp.rates.p_lead;
        const using = new Map(obs.hand.map(c => [c, []]));
        ap.plays.forEach((p, j) => p.cards.forEach(c => { if (using.has(c)) using.get(c).push(j); }));
        const main = new Map();
        for (const [c, js] of using) {
          let best = js[0];
          for (const j of js) if (U[j] > U[best]) best = j;     // the first of equal usages, as Python's max
          main.set(c, best);
        }
        const order = [...new Set(main.values())].sort((a, b) =>
          (COMBO[ap.plays[a].kind] - COMBO[ap.plays[b].kind]) || (ap.plays[a].strength - ap.plays[b].strength));
        const gid = new Map(order.map((j, g) => [j, g]));
        for (const c of obs.hand) {
          const js = using.get(c);
          let tot = 0, cost = 0, win = 0, size = 0, unb = 0, lead = 0, beat = 0, last = 0;
          for (const j of js) {
            const u = U[j], pl = pLead[LP.classOf(ap.plays[j])];
            tot += u; cost += u * (1 - pl); win += u * pl; size += u * ap.plays[j].size; unb += u * v2.boss[j];
            lead += ap.usage.lead[j]; beat += ap.usage.beat[j]; last += ap.usage.last_lead[j] + ap.usage.last_beat[j];
          }
          tot = tot || 1;
          const price = ap.prices.get(c);
          rows.push([KIND.hand, c, 0, COMBO[ap.plays[main.get(c)].kind], gid.get(main.get(c)), {
            strength: c / 51, price: clip(price), orphan_cost: clip((1 - pLead[c]) * (1 + ap.delta) - price),
            combo_cost: cost / tot, combo_win: win / tot, combo_size: size / 5 / tot, unbeatable: unb / tot,
            use_lead: lead, use_beat: beat, use_last: last,
          }]);
        }
      } else {
        const order = hp.partition.slice().sort((a, b) => (COMBO[a.kind] - COMBO[b.kind]) || (a.strength - b.strength));
        const groups = new Map();
        order.forEach((play, g) => play.cards.forEach(c => groups.set(c, [g, play])));
        for (const c of obs.hand) {
          const [g, play] = groups.get(c);
          const price = hp.prices.get(c);
          rows.push([KIND.hand, c, 0, COMBO[play.kind], g, {
            strength: c / 51, price, orphan_cost: pm.playCost(E.classify([c])) - price,
            combo_cost: pm.playCost(play), combo_win: pm.p(play), combo_size: play.size / 5, unbeatable: boss(play) ? 1 : 0,
          }]);
        }
      }

      if (obs.currentPlay) {
        const play = obs.currentPlay;
        const f = { combo_cost: pm.playCost(play), combo_win: pm.p(play), combo_size: play.size / 5,
                    strength: AI.percentile(play) };
        for (const c of play.cards) rows.push([KIND.table, c, rel(obs.lastPlayer), COMBO[play.kind], NO_GROUP, f]);
      }

      const recent = obs.history.slice(-HISTORY);
      for (let age = 0; age < recent.length; age++) {
        const h = recent[recent.length - 1 - age];
        const f = { age: age / HISTORY, this_trick: h.trick === obs.trick ? 1 : 0 };
        let combo;
        if (h.type === 'pass') {
          f.passed = 1;
          combo = COMBO.pass;
        } else {
          const play = E.classify(h.cards);
          Object.assign(f, { combo_cost: pm.playCost(play), combo_win: pm.p(play), combo_size: play.size / 5,
                             strength: AI.percentile(play) });
          combo = COMBO[play.kind];
        }
        rows.push([KIND.history, NO_CARD, rel(h.seat), combo, NO_GROUP, f]);
      }

      for (const c of unseen) rows.push([KIND.unseen, c, NO_SEAT, 0, NO_GROUP, { strength: c / 51 }]);

      const nf = W.features.length;
      const x = new Float32Array(rows.length * nf);      // float32, as in Python
      rows.forEach((r, i) => { for (const [name, v] of Object.entries(r[5])) x[i * nf + F[name]] = v; });
      return {
        kind: rows.map(r => r[0]), card: rows.map(r => r[1]), seat: rows.map(r => r[2]),
        combo: rows.map(r => r[3]), group: rows.map(r => r[4]), x, hp, v2, unseen, maxOpp,
      };
    }

    function passFeatures(obs, row, tokens) {
      const n = obs.numPlayers, leader = obs.lastPlayer;
      row[FA.penalty_after] = E.cardPenalty(obs.hand.length) / 39;
      row[FA.ends_trick] = obs.currentPlay && obs.passesInRow === n - 2 ? 1 : 0;
      if (leader >= 0) {
        row[FA.leader_left] = obs.handCounts[leader] / 13;
        row[FA.leader_danger] = obs.handCounts[leader] <= 2 ? 1 : 0;
      }
      if (obs.currentPlay) row[FA.table_unbeatable] = AI.isBoss(obs.currentPlay, tokens.unseen, tokens.maxOpp) ? 1 : 0;
      const ctl = controlFeatures(obs, tokens.unseen);
      row[FA.pass_controls] = ctl.my_controls;
      row[FA.pass_controls_out] = ctl.controls_out;
      row[FA.pass_boss_singles] = ctl.boss_singles;
      if (tokens.hp) row[FA.pass_losers] = tokens.hp.partition.filter(p => !AI.isBoss(p, tokens.unseen, tokens.maxOpp)).length / 13;
    }

    /** The state tokens plus every legal move's type, card positions and features (features.py sample). */
    function sample(obs, legal) {
      const tokens = encode(obs);
      const { hp, v2, unseen, maxOpp } = tokens;
      const handPos = new Map();
      tokens.kind.forEach((k, i) => { if (k === KIND.hand) handPos.set(tokens.card[i], i); });
      const tablePos = [];
      tokens.kind.forEach((k, i) => { if (k === KIND.table && tablePos.length < 5) tablePos.push(i); });
      const plays = (hp || v2.ap).plays;
      const column = new Map(plays.map((p, j) => [cardsKey(p.cards), j]));
      const cutSum = new Float64Array(plays.length);
      if (hp) hp.cuts.forEach((q, i) => q.forEach(j => { cutSum[j] += hp.cliquePrices[i]; }));
      else v2.ap.cuts.forEach((q, i) => q.forEach(j => { cutSum[j] += v2.ap.cutDuals[i]; }));
      const inSplit = hp ? new Set(hp.partition.map(p => cardsKey(p.cards))) : null;
      const dpQ = new Float64Array(legal.length);
      const following = !!obs.currentPlay;

      const na = W.action_features.length;
      const aCombo = [], aCards = [], aX = new Float32Array(legal.length * na);
      const extraCosts = [], passRows = [];
      legal.forEach((action, i) => {
        const row = aX.subarray(i * na, (i + 1) * na);
        const cards = [-1, -1, -1, -1, -1];
        if (action.type === 'pass') {
          aCombo.push(COMBO.pass);
          row[FA.is_pass] = 1;
          row[FA.cards_left_after] = obs.hand.length / 13;
          if (hp) row[FA.rest_cost] = hp.cost / 13;
          if (v2) {
            const { ap, VL, VN, hmask } = v2;
            row[FA.rest_cost] = Math.min(ap.value, DP_CLIP) / 13;
            dpQ[i] = Math.min(1 + VN[hmask], DP_CLIP);
            row[FA.dp_rest_in] = Math.min(VL[hmask], DP_CLIP) / 13;
            row[FA.dp_rest_out] = Math.min(VN[hmask], DP_CLIP) / 13;
          }
          if (opts.extras) { passRows.push(i); passFeatures(obs, row, tokens); }
          if (opts.passTable) tablePos.forEach((p, t) => { cards[t] = p; });
          aCards.push(cards);
          return;
        }
        const play = action.play || E.classify(action.cards);
        aCombo.push(COMBO[play.kind]);
        play.cards.forEach((c, t) => { cards[t] = handPos.get(c); });
        aCards.push(cards);
        row[FA.cost] = pm.playCost(play);
        row[FA.win] = pm.p(play);
        row[FA.size] = play.size / 5;
        row[FA.strength] = AI.percentile(play);
        row[FA.goes_out] = play.size === obs.hand.length ? 1 : 0;
        row[FA.unbeatable] = AI.isBoss(play, unseen, maxOpp) ? 1 : 0;
        row[FA.cards_left_after] = (obs.hand.length - play.size) / 13;
        if (opts.extras) row[FA.penalty_after] = E.cardPenalty(obs.hand.length - play.size) / 39;
        const played = new Set(play.cards);
        if (v2) {
          const { ap, U, VL, VN, hmask, bits } = v2;
          const j = column.get(cardsKey(play.cards));
          const cls = LP.classOf(play), pl = alp.rates.p_lead[cls], pf = alp.rates.p_f[cls];
          let priceSum = cutSum[j];
          for (const c of play.cards) priceSum += ap.prices.get(c);
          row[FA.price_sum] = clip(priceSum);
          row[FA.reduced_cost] = clip((1 - pl) * (1 + ap.delta) - priceSum);    // slack of j's lead row
          row[FA.in_split] = U[j];
          let breaks = 0;
          ap.plays.forEach((other, k) => { if (k !== j && other.cards.some(c => played.has(c))) breaks += U[k]; });
          row[FA.breaks_split] = breaks;
          const rest = obs.hand.filter(c => !played.has(c));
          if (rest.length) {
            // The ALP's value of the rest in control; a cut counts only while one of its plays still fits.
            const left = new Set(rest);
            let live = 0;
            ap.cuts.forEach((q, i) => { if (q.some(k => ap.plays[k].cards.every(c => left.has(c)))) live += ap.cutDuals[i]; });
            let v = ap.thetaL + live;
            for (const c of rest) v += ap.prices.get(c);
            row[FA.rest_cost] = Math.min(v, DP_CLIP) / 13;
          }
          const R = hmask ^ bits(play.cards);
          if (R) {
            const p = following ? pf : pl;
            dpQ[i] = Math.min(p * VL[R] + (1 - p) * (1 + VN[R]), DP_CLIP);
            row[FA.dp_rest_in] = Math.min(VL[R], DP_CLIP) / 13;
            row[FA.dp_rest_out] = Math.min(VN[R], DP_CLIP) / 13;
          }
          return;
        }
        let priceSum = 0;
        for (const c of played) priceSum += hp.prices.get(c);
        const orphans = [];
        for (const p of hp.partition) {
          if (p.cards.some(c => played.has(c))) for (const k of p.cards) if (!played.has(k)) orphans.push(k);
        }
        let orphan = 0;
        for (const k of orphans) orphan += pm.playCost(E.classify([k])) - hp.prices.get(k);
        const j = column.get(cardsKey(play.cards));
        row[FA.price_sum] = priceSum;
        row[FA.reduced_cost] = hp.costs[j] - priceSum - cutSum[j];
        row[FA.orphan_charge] = orphan;
        row[FA.breaks_split] = orphans.length ? 1 : 0;
        row[FA.in_split] = inSplit.has(cardsKey(play.cards)) ? 1 : 0;
        row[FA.rest_cost] = (hp.cost - priceSum + orphan) / 13;
        extraCosts.push(row[FA.reduced_cost] + orphan);
      });
      if (v2 && legal.length) {
        const lo = Math.min(...dpQ);
        legal.forEach((_, i) => { aX[i * na + FA.dp_q] = dpQ[i] / 13; aX[i * na + FA.dp_gap] = (dpQ[i] - lo) / 13; });
        const playsQ = [];
        legal.forEach((a, i) => { if (a.type !== 'pass') playsQ.push(dpQ[i]); });
        for (const i of passRows) {
          aX[i * na + FA.pass_losers] = (v2.total - v2.sure) / 13;
          if (playsQ.length) aX[i * na + FA.best_alt_extra] = (Math.min(...playsQ) - dpQ[i]) / 13;
        }
      }
      if (extraCosts.length) {
        const best = Math.min(...extraCosts);
        for (const i of passRows) aX[i * na + FA.best_alt_extra] = best;
      }
      return { tokens, aCombo, aCards, aX };
    }

    return { encode, sample };
  }

  // ---------------------------------------------------------------- the network (model.py)

  // One ALP model (and its caches) for every v2 network with the same rates: the opponents' and the
  // hint's networks then share the solved hands.
  const sharedALP = new Map();
  function alpFor(rates) {
    const key = JSON.stringify(rates);
    if (!sharedALP.has(key)) sharedALP.set(key, ALP.makeALP(rates));
    return sharedALP.get(key);
  }

  function decode(b64) {
    let bytes;
    if (typeof Buffer !== 'undefined') bytes = Buffer.from(b64, 'base64');
    else {
      const s = atob(b64);
      bytes = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    }
    const buf = new ArrayBuffer(bytes.length);
    new Uint8Array(buf).set(bytes);
    return new Float32Array(buf);
  }

  /** erf to double precision: a positive series for |x| <= 3, a continued fraction beyond. */
  function erf(x) {
    const ax = Math.abs(x);
    if (ax > 6) return Math.sign(x);
    if (ax <= 3) {
      let term = ax, sum = ax;
      for (let k = 1; k < 200; k++) {
        term *= 2 * ax * ax / (2 * k + 1);
        sum += term;
        if (term < 1e-17 * sum) break;
      }
      return Math.sign(x) * 2 / Math.sqrt(Math.PI) * Math.exp(-ax * ax) * sum;
    }
    let K = ax;
    for (let k = 60; k >= 1; k--) K = ax + (k / 2) / K;
    return Math.sign(x) * (1 - Math.exp(-ax * ax) / (Math.sqrt(Math.PI) * K));
  }
  const gelu = v => 0.5 * v * (1 + erf(v / Math.SQRT2));

  /** y = W x + b for a PyTorch Linear (W: out x in, row-major). */
  function linear(Wt, b, x, out, inDim, xOff = 0) {
    const y = new Float64Array(out);
    for (let o = 0; o < out; o++) {
      let s = b ? b[o] : 0;
      const base = o * inDim;
      for (let i = 0; i < inDim; i++) s += Wt[base + i] * x[xOff + i];
      y[o] = s;
    }
    return y;
  }

  function layerNorm(x, gamma, beta, eps) {
    const n = x.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (x[i] - mean) * (x[i] - mean);
    const inv = 1 / Math.sqrt(v / n + eps);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
    return y;
  }

  function load(W) {
    const P = {};
    for (const [name, t] of Object.entries(W.tensors)) P[name] = decode(t.data);
    const width = W.width, heads = W.heads, hd = width / heads, eps = W.eps;
    const nf = W.features.length, na = W.action_features.length;
    const priceModel = LP.makePriceModel(W.rates);       // the trick-win rates (and, before v2, the LP)
    const alp = W.arm === 'v2' ? alpFor(W.alp_rates) : null;
    const encoder = makeEncoder(W, priceModel, alp);
    const head = W.head || 'mlp';
    if (!['mlp', 'dp', 'dp+res'].includes(head)) throw new Error('unknown head ' + head);
    const F = Object.fromEntries(W.features.map((k, i) => [k, i]));
    const FA = Object.fromEntries(W.action_features.map((k, i) => [k, i]));
    const HAND = W.kinds.indexOf('hand'), OPP = W.kinds.indexOf('opponent'), PASS = W.combos.indexOf('pass');
    const sigmoid = v => 1 / (1 + Math.exp(-v));

    function forwardTokens(t) {
      const T = t.kind.length;
      let h = [];
      for (let i = 0; i < T; i++) {
        const v = linear(P['x.weight'], P['x.bias'], t.x, width, nf, i * nf);
        for (const [emb, idx] of [['kind', t.kind[i]], ['card', t.card[i]], ['seat', t.seat[i]],
                                  ['combo', t.combo[i]], ['group', t.group[i]]]) {
          const e = P[emb + '.weight'];
          for (let d = 0; d < width; d++) v[d] += e[idx * width + d];
        }
        h.push(v);
      }
      for (let l = 0; l < W.layers; l++) {
        const pre = `encoder.layers.${l}.`;
        const a = h.map(v => layerNorm(v, P[pre + 'norm1.weight'], P[pre + 'norm1.bias'], eps));
        const qkv = a.map(v => linear(P[pre + 'self_attn.in_proj_weight'], P[pre + 'self_attn.in_proj_bias'], v, 3 * width, width));
        const att = Array.from({ length: T }, () => new Float64Array(width));
        const scale = 1 / Math.sqrt(hd);
        for (let hh = 0; hh < heads; hh++) {
          const qo = hh * hd, ko = width + hh * hd, vo = 2 * width + hh * hd;
          for (let i = 0; i < T; i++) {
            const s = new Float64Array(T);
            let mx = -Infinity;
            for (let j = 0; j < T; j++) {
              let dot = 0;
              for (let d = 0; d < hd; d++) dot += qkv[i][qo + d] * qkv[j][ko + d];
              s[j] = dot * scale;
              if (s[j] > mx) mx = s[j];
            }
            let z = 0;
            for (let j = 0; j < T; j++) { s[j] = Math.exp(s[j] - mx); z += s[j]; }
            for (let j = 0; j < T; j++) {
              const w = s[j] / z;
              for (let d = 0; d < hd; d++) att[i][qo + d] += w * qkv[j][vo + d];
            }
          }
        }
        h = h.map((v, i) => {
          const o = linear(P[pre + 'self_attn.out_proj.weight'], P[pre + 'self_attn.out_proj.bias'], att[i], width, width);
          for (let d = 0; d < width; d++) o[d] += v[d];
          return o;
        });
        h = h.map(v => {
          const b = layerNorm(v, P[pre + 'norm2.weight'], P[pre + 'norm2.bias'], eps);
          const f1 = linear(P[pre + 'linear1.weight'], P[pre + 'linear1.bias'], b, 2 * width, width);
          for (let d = 0; d < f1.length; d++) if (f1[d] < 0) f1[d] = 0;     // relu
          const f2 = linear(P[pre + 'linear2.weight'], P[pre + 'linear2.bias'], f1, width, 2 * width);
          for (let d = 0; d < width; d++) f2[d] += v[d];
          return f2;
        });
      }
      return h.map(v => layerNorm(v, P['norm.weight'], P['norm.bias'], eps));
    }

    const mlp = (name, feat) => {
      const hidden = linear(P[name + '.0.weight'], P[name + '.0.bias'], feat, width, 3 * width).map(gelu);
      return linear(P[name + '.2.weight'], P[name + '.2.bias'], hidden, 1, width)[0];
    };

    /**
     * The network's score of every legal move (expected final points / 20). The dp head
     * (model.py _dp_scores): V_l(S) = theta_l + the sum of S's card prices, price_k = w x (the card's
     * price feature) + g(its output); a play scores p V_L(H minus m) + (1 - p) V_N(H minus m) with p its
     * chance of control, a pass V_N(H), a play that goes out the opponents' penalties / 20; dp+res
     * adds the mlp's score.
     */
    function scores(s) {
      const h = forwardTokens(s.tokens);
      const context = h[0];
      const t = s.tokens, T = t.kind.length;
      let price = null, total = 0, thetaL = 0, thetaN = 0, payoff = 0;
      if (head !== 'mlp') {
        price = new Float64Array(T);
        for (let i = 0; i < T; i++) {
          if (t.kind[i] !== HAND) continue;
          price[i] = P['price_w'][0] * t.x[i * nf + F.price] + linear(P['price_g.weight'], P['price_g.bias'], h[i], 1, width)[0];
          total += price[i];
        }
        [thetaL, thetaN] = linear(P['theta.weight'], P['theta.bias'], context, 2, width);
        for (let i = 0; i < T; i++) {
          if (t.kind[i] !== OPP) continue;
          const n = Math.round(t.x[i * nf + F.cards_left] * 13);
          payoff += n * (1 + (n >= 10 ? 1 : 0) + (n >= 13 ? 1 : 0));
        }
        payoff /= 20;
      }
      return s.aCombo.map((combo, i) => {
        const feat = new Float64Array(3 * width);
        feat.set(context, 0);
        const idx = s.aCards[i].filter(j => j >= 0);
        for (const j of idx) for (let d = 0; d < width; d++) feat[width + d] += h[j][d] / idx.length;
        const move = linear(P['a_x.weight'], P['a_x.bias'], s.aX, width, na, i * na);
        const e = P['a_combo.weight'];
        for (let d = 0; d < width; d++) move[d] += e[combo * width + d];
        feat.set(move, 2 * width);
        if (head === 'mlp') return mlp('score', feat);
        let q;
        if (combo === PASS) q = thetaN + total;
        else if (s.aX[i * na + FA.goes_out] > 0.5) q = payoff;
        else {
          let removed = 0;
          for (const j of idx) removed += price[j];
          const p = sigmoid(mlp('p_head', feat));
          q = total - removed + p * thetaL + (1 - p) * thetaN;
        }
        return head === 'dp+res' ? q + mlp('score', feat) : q;
      });
    }

    return { meta: W, encoder, priceModel, alp, scores, sample: encoder.sample };
  }

  // ---------------------------------------------------------------- the player

  /**
   * Plays the move the network scores highest (the first of equal scores, as numpy's argmax).
   * Should the encoding ever fail (say, an LP the solver cannot handle), it plays the heuristic's
   * move for that turn rather than stopping the game.
   */
  class ModelAgent {
    constructor(net) { this.net = net; this.name = 'transformer'; this.fallback = new AI.HeuristicAgent(); }

    scores(obs, legal) { return this.net.scores(this.net.sample(obs, legal)); }

    act(obs, legal) {
      if (legal.length === 1) return legal[0];
      let s;
      try {
        s = this.scores(obs, legal);
      } catch (err) {
        if (typeof console !== 'undefined') console.error('model.js: playing the heuristic move instead:', err);
        return this.fallback.act(obs, legal);
      }
      let best = 0;
      for (let i = 1; i < s.length; i++) if (s[i] > s[best]) best = i;
      return legal[best];
    }
  }

  return { load, makeEncoder, ModelAgent, armOptions, erf };
});
