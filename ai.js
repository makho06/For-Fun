/*
 * Computer players for Big 2.
 *
 * Agent interface (also the hook for reinforcement-learning agents later):
 *   agent.act(observation, legalActions) -> one element of legalActions
 * `observation` comes from Big2Engine.observe(state, seat) and only contains what that
 * seat can see. `legalActions` comes from Big2Engine.legalActions(state).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./engine.js'));
  else { root.Big2AI = factory(root.Big2Engine); (root.Big2Factories = root.Big2Factories || {}).ai = factory; }
})(typeof self !== 'undefined' ? self : this, function (E) {
  'use strict';

  // ---------------------------------------------------------------- hand evaluation

  // Rough strength of a play within its type: 0 = weakest, 1 = strongest.
  const FIVE_BANDS = {
    straight: [0.10, 0.40], flush: [0.40, 0.60], fullhouse: [0.60, 0.85],
    fourofakind: [0.85, 0.95], straightflush: [0.95, 1.00],
  };

  function percentile(play) {
    switch (play.type) {
      case 'single': return play.cards[0] / 51;
      case 'pair': return play.cards[1] / 51;
      case 'triple': return E.rankOf(play.cards[0]) / 12;
      default: {
        const [lo, hi] = FIVE_BANDS[play.kind];
        const grouped = play.kind === 'fullhouse' || play.kind === 'fourofakind';
        const top = E.rankOf(grouped ? play.cards[2] : play.cards[4]);
        return lo + (hi - lo) * top / 12;
      }
    }
  }

  // Each component of a hand costs about one turn to get rid of; weak singles and pairs
  // cost extra because they rarely win a trick and can only be shed on the right lead.
  const WEAKNESS = { single: 0.9, pair: 0.7, triple: 0.4, five: 0.35 };
  function componentCost(play) { return 1 + WEAKNESS[play.type] * (1 - percentile(play)); }

  /**
   * Finds the cheapest way to split (a subset of) a hand into plays.
   * Subsets are bitmasks over the hand's cards (at most 13 bits).
   */
  function makePartitioner(hand) {
    const cards = E.sortCards(hand);
    const index = new Map(cards.map((c, i) => [c, i]));
    const fullMask = (1 << cards.length) - 1;
    const maskOf = cs => cs.reduce((m, c) => m | (1 << index.get(c)), 0);
    const fives = E.allFives(cards).map(play => ({ play, mask: maskOf(play.cards), cost: componentCost(play) }));
    const memo = new Map();

    // No five-card hands: group what is left by rank (four of a rank = two pairs).
    function simple(mask) {
      const rest = cards.filter((c, i) => mask & (1 << i));
      const comps = [];
      let cost = 0;
      for (let a = 0; a < rest.length;) {
        let b = a;
        while (b < rest.length && E.rankOf(rest[b]) === E.rankOf(rest[a])) b++;
        const group = rest.slice(a, b);
        const parts = group.length === 4 ? [group.slice(0, 2), group.slice(2)] : [group];
        for (const part of parts) {
          const play = E.classify(part);
          comps.push(play);
          cost += componentCost(play);
        }
        a = b;
      }
      return { cost, comps };
    }

    function best(mask) {
      if (memo.has(mask)) return memo.get(mask);
      let result = simple(mask);
      for (const f of fives) {
        if ((f.mask & mask) !== f.mask) continue;
        const sub = best(mask & ~f.mask);
        const cost = sub.cost + f.cost;
        if (cost < result.cost - 1e-9) result = { cost, comps: [f.play].concat(sub.comps) };
      }
      memo.set(mask, result);
      return result;
    }

    return { cards, fullMask, maskOf, best };
  }

  function unseenCards(obs) {
    const known = new Set(obs.hand.concat(obs.played));
    const out = [];
    for (let c = 0; c < 52; c++) if (!known.has(c)) out.push(c);
    return out;
  }

  /** Can no unseen card combination beat this play? (Five-card hands are assumed beatable.) */
  function isBoss(play, unseen, maxOppCards) {
    if (play.size > maxOppCards) return true;
    if (play.type === 'single') return unseen.every(c => c < play.cards[0]);
    if (play.type === 'pair' || play.type === 'triple') {
      const byRank = Array.from({ length: 13 }, () => []);
      for (const c of unseen) byRank[E.rankOf(c)].push(c);
      const r = E.rankOf(play.cards[0]);
      for (let x = r; x < 13; x++) {
        const g = byRank[x];
        if (g.length < play.size) continue;
        if (x > r) return false;
        // Same rank: only a pair can be higher, through a higher top suit.
        if (play.type === 'pair' && g[g.length - 1] > play.cards[1]) return false;
      }
      return true;
    }
    return false;
  }

  // Penalty for spending a top card (a 2, an Ace, a big five) while opponents still hold many cards.
  function holdBack(p, minOpp, cardsLeft) {
    if (p < 0.8) return 0;
    const early = Math.max(0, Math.min(1, (minOpp - 3) / 7));
    const mine = cardsLeft <= 5 ? 0.3 : 1;
    return 2.0 * early * mine * (p - 0.8) / 0.2;
  }

  // How reluctant to pass when following: much more so when an opponent is nearly out.
  function passBias(minOpp) {
    if (minOpp <= 1) return 3;
    if (minOpp <= 2) return 1.5;
    if (minOpp <= 4) return 0.6;
    return 0.15;
  }

  // ---------------------------------------------------------------- agents

  /**
   * Rule-of-thumb player. It splits its hand into the cheapest set of plays, leads its
   * weakest combinations first, avoids breaking up pairs and five-card hands, holds its
   * 2s back early on, and blocks players who are down to their last card.
   */
  class HeuristicAgent {
    constructor(opts) {
      this.name = (opts && opts.name) || 'heuristic';
    }

    act(obs, legal) {
      const plays = legal.filter(a => a.type === 'play');
      const pass = legal.find(a => a.type === 'pass') || null;
      if (plays.length === 0) return pass;
      if (plays.length === 1 && !pass) return plays[0];

      const hand = obs.hand;
      const leading = !obs.currentPlay;

      // Going out ends the round: always do it.
      const out = plays.find(a => a.cards.length === hand.length);
      if (out) return out;

      const n = obs.numPlayers;
      const oppCounts = [];
      for (let k = 1; k < n; k++) oppCounts.push(obs.handCounts[(obs.seat + k) % n]);
      const minOpp = Math.min(...oppCounts);
      const maxOpp = Math.max(...oppCounts);
      // (When the next player is on one card, the engine already limits singles to the highest
      // card and forbids passing on a beatable single, so that case needs no special handling.)

      const unseen = unseenCards(obs);
      const part = makePartitioner(hand);
      const baseCost = part.best(part.fullMask).cost;
      const highestCard = hand[hand.length - 1];
      const holdsTwoOfSpades = hand.includes(E.TWO_OF_SPADES);

      let best = null;
      let bestScore = Infinity;
      for (const a of plays) {
        const play = a.play || E.classify(a.cards);
        const rest = part.best(part.fullMask & ~part.maskOf(play.cards));
        const p = percentile(play);
        const left = hand.length - play.size;

        let score = rest.cost + 0.05 * p;                    // prefer the cheapest card that does the job
        score -= (leading ? 0.2 : 0.05) * (play.size - 1);   // shedding many cards at once is good

        // You can never go out on a lone 2♠, so don't keep it as your only card.
        if (left === 1 && holdsTwoOfSpades && !play.cards.includes(E.TWO_OF_SPADES)) score += 5;

        // Winning line: this play keeps the lead and at most one weak combination remains.
        if (isBoss(play, unseen, maxOpp)) {
          const weak = rest.comps.filter(c => !isBoss(c, unseen, maxOpp)).length;
          if (weak <= 1) score -= 3;
        }

        if (leading) {
          // Don't give a player on one card an easy single to go out on.
          if (play.type === 'single' && minOpp === 1 && play.cards[0] !== highestCard) score += 3;
          if (play.type === 'pair' && minOpp === 2) score += 1 - p;
        } else {
          score += holdBack(p, minOpp, left);
        }

        if (score < bestScore) { bestScore = score; best = a; }
      }

      if (!leading && pass && baseCost + passBias(minOpp) < bestScore) return pass;
      return best;
    }
  }

  /** Picks a uniformly random legal action. A baseline for testing and for RL. */
  class RandomAgent {
    constructor(opts) {
      this.name = 'random';
      this.rng = (opts && opts.rng) || Math.random;
    }

    act(obs, legal) {
      return legal[Math.floor(this.rng() * legal.length)];
    }
  }

  return { HeuristicAgent, RandomAgent, makePartitioner, percentile, componentCost, isBoss, unseenCards };
});
