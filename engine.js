/*
 * Big 2 rules engine. No DOM: it loads in the browser as the global `Big2Engine`
 * and in Node with require('./engine.js'), so the same rules can drive the UI,
 * headless simulations and, later, reinforcement-learning training.
 *
 * Cards are integers 0..51, id = rank * 4 + suit
 *   rank 0..12 = 3 4 5 6 7 8 9 10 J Q K A 2
 *   suit 0..3  = ♦ ♣ ♥ ♠ (low to high)
 * so a bigger id is always a stronger single card: 0 = 3♦, 51 = 2♠.
 *
 * House rules (Hong Kong style):
 *  - Plays: a single, a pair, a triple, or a 5-card hand. 5-card hands rank
 *    straight < flush < full house < four of a kind (+ any card) < straight flush.
 *  - Straights: 3-4-5-6-7 up to 10-J-Q-K-A, plus A-2-3-4-5. No other straight may
 *    contain a 2 (no J-Q-K-A-2, Q-K-A-2-3, K-A-2-3-4 or 2-3-4-5-6).
 *  - Straights, flushes and straight flushes compare by their highest rank, then the
 *    next highest, and so on, so A-2-3-4-5 (topped by the 2) is the highest straight.
 *    Suit only breaks a tie when every rank matches: the suit of the highest card decides.
 *  - A full house compares by its triple, four of a kind by its four. Singles and pairs
 *    compare by rank, then by the highest suit.
 *  - Redeal: if any hand has no J, Q or K, or any hand has all four 2s, the deal is thrown
 *    in and the cards are dealt again (newRound's opts.redeal; on in the app, off in
 *    simulations and parity checks).
 *  - Whoever holds the 3♦ leads, and the first play must include it.
 *  - Play goes round in a fixed order. Passing only skips that turn: you may play again
 *    when your turn comes back. When everyone else passes in a row, the last player to
 *    play leads anything.
 *  - If the next player has one card left, any single you play must be your highest card,
 *    and when a single is on the table you can't pass if that card beats it. Pairs,
 *    triples and 5-card hands are not affected.
 *  - You can't go out by playing the 2♠ on its own as your last card. A leader left
 *    holding only the 2♠ passes the lead to the next player.
 *  - Scoring: each loser pays 1 point per card left, doubled with 10-12 cards and
 *    tripled with 13. The winner collects the total, so scores sum to zero.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else { root.Big2Engine = factory(); (root.Big2Factories = root.Big2Factories || {}).engine = factory; }   // think.js rebuilds it in a worker
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const NUM_PLAYERS = 4;
  const HAND_SIZE = 13;
  const RANKS = ['3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2'];
  const RANK_PLURALS = ['3s', '4s', '5s', '6s', '7s', '8s', '9s', '10s', 'Jacks', 'Queens', 'Kings', 'Aces', '2s'];
  const SUITS = ['♦', '♣', '♥', '♠'];
  const SUIT_LETTERS = 'dchs';
  const THREE_OF_DIAMONDS = 0;
  const TWO_OF_SPADES = 51;
  const FIVE_KINDS = ['straight', 'flush', 'fullhouse', 'fourofakind', 'straightflush'];
  const PASS = Object.freeze({ type: 'pass' });

  // ---------------------------------------------------------------- cards

  function rankOf(c) { return c >> 2; }
  function suitOf(c) { return c & 3; }
  function cardId(rank, suit) { return rank * 4 + suit; }
  function cardLabel(c) { return RANKS[rankOf(c)] + SUITS[suitOf(c)]; }
  function sortCards(cards) { return cards.slice().sort((a, b) => a - b); }

  /** Parse "10s", "Td", "A♠", "3d" ... into a card id (handy for tests and debugging). */
  function parseCard(text) {
    const t = String(text).trim();
    const suitChar = t.slice(-1);
    let suit = SUITS.indexOf(suitChar);
    if (suit < 0) suit = SUIT_LETTERS.indexOf(suitChar.toLowerCase());
    let rankText = t.slice(0, -1).toUpperCase();
    if (rankText === 'T') rankText = '10';
    const rank = RANKS.indexOf(rankText);
    if (suit < 0 || rank < 0) throw new Error('Bad card: ' + text);
    return cardId(rank, suit);
  }

  function parseCards(text) {
    return text.trim().split(/[\s,]+/).filter(Boolean).map(parseCard);
  }

  // ---------------------------------------------------------------- hands

  /**
   * A play is { type, kind, cards, size, strength }.
   *   type: 'single' | 'pair' | 'triple' | 'five'
   *   kind: same as type, or for five-card hands one of FIVE_KINDS
   *   strength: a number; within the same type, a bigger strength beats a smaller one.
   */
  function makePlay(type, kind, cards, strength) {
    return { type, kind, cards, size: cards.length, strength };
  }

  // r: five distinct ranks in ascending order.
  function isStraight(r) {
    if (r[4] === 12) return r[0] === 0 && r[1] === 1 && r[2] === 2 && r[3] === 11; // only A-2-3-4-5 may hold a 2
    return r[4] - r[0] === 4;
  }

  // cs: five distinct card ids in ascending order.
  function classifyFive(cs) {
    const r = cs.map(rankOf);
    const counts = new Map();
    for (const x of r) counts.set(x, (counts.get(x) || 0) + 1);
    const groups = Array.from(counts, ([rank, n]) => ({ rank, n }))
      .sort((a, b) => b.n - a.n || b.rank - a.rank);
    const s0 = suitOf(cs[0]);
    const flush = cs.every(c => suitOf(c) === s0);
    const straight = groups.length === 5 && isStraight(r);

    let kind;
    if (straight && flush) kind = 'straightflush';
    else if (groups[0].n === 4) kind = 'fourofakind';
    else if (groups[0].n === 3 && groups[1].n === 2) kind = 'fullhouse';
    else if (flush) kind = 'flush';
    else if (straight) kind = 'straight';
    else return null;

    // Strength = category, then five rank digits (base 13), then a tie-breaking suit.
    let key, tieSuit;
    if (kind === 'fourofakind' || kind === 'fullhouse') {
      key = [groups[0].rank, groups[1].rank, 0, 0, 0];
      tieSuit = 0;
    } else {
      key = r.slice().reverse();  // highest rank first: A-2-3-4-5 reads 2, A, 5, 4, 3
      tieSuit = suitOf(cs[4]);    // suit of the highest card, used only when all ranks match
    }
    let strength = FIVE_KINDS.indexOf(kind) + 1;
    for (const k of key) strength = strength * 13 + k;
    strength = strength * 4 + tieSuit;
    return makePlay('five', kind, cs, strength);
  }

  /** Classify a set of cards as a play, or return null if it is not a valid hand. */
  function classify(cards) {
    if (!Array.isArray(cards)) return null;
    const cs = sortCards(cards);
    for (let i = 0; i < cs.length; i++) {
      if (!Number.isInteger(cs[i]) || cs[i] < 0 || cs[i] > 51) return null;
      if (i > 0 && cs[i] === cs[i - 1]) return null;
    }
    switch (cs.length) {
      case 1: return makePlay('single', 'single', cs, cs[0]);
      case 2: return rankOf(cs[0]) === rankOf(cs[1]) ? makePlay('pair', 'pair', cs, cs[1]) : null;
      case 3: return rankOf(cs[0]) === rankOf(cs[2]) ? makePlay('triple', 'triple', cs, rankOf(cs[0])) : null;
      case 5: return classifyFive(cs);
      default: return null;
    }
  }

  /** Does `play` beat `target`? Only plays of the same type and size can beat each other. */
  function beats(play, target) {
    return play.type === target.type && play.size === target.size && play.strength > target.strength;
  }

  function straightLabel(cards) {
    const r = cards.map(rankOf).sort((a, b) => a - b);
    const order = r[4] === 12 ? [11, 12, 0, 1, 2] : r;
    return order.map(x => RANKS[x]).join('-');
  }

  /** Human-readable name of a play, e.g. "Pair of 9s" or "Straight A-2-3-4-5". */
  function describePlay(play) {
    const cs = play.cards;
    const top = cs[cs.length - 1];
    switch (play.kind) {
      case 'single': return cardLabel(cs[0]);
      case 'pair': return 'Pair of ' + RANK_PLURALS[rankOf(top)];
      case 'triple': return 'Three ' + RANK_PLURALS[rankOf(top)];
      case 'straight': return 'Straight ' + straightLabel(cs);
      case 'flush': return 'Flush ' + SUITS[suitOf(top)] + ', ' + RANKS[rankOf(top)] + '-high';
      case 'straightflush': return 'Straight flush ' + SUITS[suitOf(top)] + ' ' + straightLabel(cs);
      case 'fullhouse':
      case 'fourofakind': {
        const big = rankOf(cs[2]); // the middle card always belongs to the triple / four
        if (play.kind === 'fourofakind') return 'Four ' + RANK_PLURALS[big];
        const small = rankOf(rankOf(cs[0]) === big ? cs[4] : cs[0]);
        return 'Full house, ' + RANK_PLURALS[big] + ' over ' + RANK_PLURALS[small];
      }
    }
    return '?';
  }

  /** Call fn(combo) for every k-card combination of arr (combos keep arr's order). */
  function forEachCombo(arr, k, fn) {
    const n = arr.length;
    if (k < 1 || k > n) return;
    const idx = [];
    for (let i = 0; i < k; i++) idx.push(i);
    for (;;) {
      fn(idx.map(i => arr[i]));
      let i = k - 1;
      while (i >= 0 && idx[i] === n - k + i) i--;
      if (i < 0) return;
      idx[i]++;
      for (let j = i + 1; j < k; j++) idx[j] = idx[j - 1] + 1;
    }
  }

  /** Every valid five-card hand that can be made from `hand`. */
  function allFives(hand) {
    const out = [];
    forEachCombo(sortCards(hand), 5, combo => {
      const p = classifyFive(combo);
      if (p) out.push(p);
    });
    return out;
  }

  /** Every valid play (singles, pairs, triples, five-card hands) that can be made from `hand`. */
  function allPlays(hand) {
    const cs = sortCards(hand);
    const plays = cs.map(c => makePlay('single', 'single', [c], c));
    for (let a = 0; a < cs.length;) {
      let b = a;
      while (b < cs.length && rankOf(cs[b]) === rankOf(cs[a])) b++;
      const group = cs.slice(a, b);
      forEachCombo(group, 2, p => plays.push(classify(p)));
      forEachCombo(group, 3, t => plays.push(classify(t)));
      a = b;
    }
    return plays.concat(allFives(cs));
  }

  // ---------------------------------------------------------------- dealing

  /** Small seeded PRNG (mulberry32) so deals are reproducible. */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randomSeed() { return Math.floor(Math.random() * 4294967296) >>> 0; }

  function shuffleDeal(rng) {
    const deck = [];
    for (let i = 0; i < 52; i++) deck.push(i);
    for (let i = deck.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = deck[i]; deck[i] = deck[j]; deck[j] = t;
    }
    const hands = [];
    for (let p = 0; p < NUM_PLAYERS; p++) hands.push(sortCards(deck.slice(p * HAND_SIZE, (p + 1) * HAND_SIZE)));
    return hands;
  }

  /** One shuffle from the seed (no redeal rule; the Python engine deals the same way). */
  function deal(seed) { return shuffleDeal(mulberry32(seed)); }

  const JACK = 8, KING = 10, TWO = 12;   // ranks
  /** Seats whose hand has no J, Q or K (under the redeal rule such a deal is thrown in). */
  function seatsWithoutCourt(hands) {
    const seats = [];
    hands.forEach((h, s) => { if (!h.some(c => rankOf(c) >= JACK && rankOf(c) <= KING)) seats.push(s); });
    return seats;
  }

  /** Seats dealt all four 2s (under the redeal rule such a deal is thrown in too). */
  function seatsWithAllTwos(hands) {
    const seats = [];
    hands.forEach((h, s) => { if (h.filter(c => rankOf(c) === TWO).length === 4) seats.push(s); });
    return seats;
  }

  /** Why the redeal rule throws a deal in: { noCourt: seats, allTwos: seats }, or null if it stands. */
  function redealReason(hands) {
    const noCourt = seatsWithoutCourt(hands), allTwos = seatsWithAllTwos(hands);
    return noCourt.length || allTwos.length ? { noCourt, allTwos } : null;
  }

  /**
   * Deal from the seed; with the redeal rule, keep shuffling with the same generator until
   * every hand holds a J, Q or K and no hand holds all four 2s. The first shuffle is
   * deal(seed), so most seeds give the same deal either way. Returns { hands, redeals }, with
   * redeals the reason (redealReason) for each thrown-in deal.
   */
  function dealWithRule(seed, redeal) {
    const rng = mulberry32(seed);
    let hands = shuffleDeal(rng);
    const redeals = [];
    for (let why = redealReason(hands); redeal && why; why = redealReason(hands)) {
      redeals.push(why);
      hands = shuffleDeal(rng);
    }
    return { hands, redeals };
  }

  // ---------------------------------------------------------------- game state

  /**
   * Start a round.
   *   opts.seed  – deal seed (random if omitted)
   *   opts.hands – a fixed deal (array of card arrays) instead of shuffling, e.g. for tests
   *   opts.redeal – apply the redeal rule (a hand with no J, Q or K, or with all four 2s:
   *                 deal again); the app sets it, simulations and the Python parity
   *                 checks leave it off
   */
  function newRound(opts) {
    opts = opts || {};
    const seed = opts.seed !== undefined && opts.seed !== null ? opts.seed >>> 0 : randomSeed();
    const dealt = opts.hands ? { hands: opts.hands.map(sortCards), redeals: [] } : dealWithRule(seed, !!opts.redeal);
    const hands = dealt.hands;
    let first = hands.findIndex(h => h.includes(THREE_OF_DIAMONDS));
    const mustInclude3D = first >= 0;
    if (first < 0) first = 0;
    return {
      numPlayers: hands.length,
      seed: opts.hands ? null : seed,
      redeals: dealt.redeals,   // why each thrown-in deal was thrown in (redeal rule; redealReason)
      hands,
      turn: first,
      currentPlay: null,   // the play to beat; null means the player to move leads freely
      lastPlayer: -1,      // seat that made currentPlay
      passesInRow: 0,      // passes since currentPlay was made
      mustInclude3D,       // true until the opening play, which must contain the 3♦
      played: [],          // every card played this round, in order
      history: [],         // public record: { seat, type: 'play' | 'pass', cards?, kind?, trick }
      trick: 0,
      done: false,
      winner: -1,
      scores: null,        // per-seat points for the round once it is over
    };
  }

  function goesOutOnTwoOfSpades(play, hand) {
    return play.size === 1 && play.cards[0] === TWO_OF_SPADES && hand.length === 1;
  }

  /** Is the player after the one to move down to their last card? */
  function nextHasOneCard(state) {
    return state.hands[(state.turn + 1) % state.numPlayers].length === 1;
  }

  function highestCard(hand) { return Math.max(...hand); }

  /** Legal plays (not including pass) for the player whose turn it is. */
  function legalPlays(state) {
    if (state.done) return [];
    const hand = state.hands[state.turn];
    let plays = allPlays(hand);
    if (state.mustInclude3D) plays = plays.filter(p => p.cards.includes(THREE_OF_DIAMONDS));
    if (state.currentPlay) plays = plays.filter(p => beats(p, state.currentPlay));
    if (nextHasOneCard(state)) {
      const top = highestCard(hand);
      plays = plays.filter(p => p.type !== 'single' || p.cards[0] === top);
    }
    return plays.filter(p => !goesOutOnTwoOfSpades(p, hand));
  }

  function passAllowed(state, plays) {
    if (plays.length === 0) return true;  // nothing playable (as leader: only the 2♠ left)
    if (!state.currentPlay) return false; // a leader must lead
    // The next player is on one card and a single is on the table: you must block if you can.
    if (state.currentPlay.type === 'single' && nextHasOneCard(state)) return false;
    return true;
  }

  /** May the player to move pass? */
  function canPass(state) {
    return !state.done && passAllowed(state, legalPlays(state));
  }

  /**
   * Legal actions for the player to move: { type: 'play', cards, play } objects, plus PASS
   * when passing is allowed.
   */
  function legalActions(state) {
    if (state.done) return [];
    const plays = legalPlays(state);
    const actions = plays.map(play => ({ type: 'play', cards: play.cards, play }));
    if (passAllowed(state, plays)) actions.push(PASS);
    return actions;
  }

  /** Check whether the player to move may play `cards`. Returns { ok, play, reason }. */
  function checkPlay(state, cards) {
    if (state.done) return { ok: false, reason: 'The round is over.' };
    const hand = state.hands[state.turn];
    if (!cards || cards.length === 0) return { ok: false, reason: 'Select some cards.' };
    if (!cards.every(c => hand.includes(c))) return { ok: false, reason: 'Those cards are not in the hand.' };
    const play = classify(cards);
    if (!play) {
      const reason = cards.length === 4
        ? 'Four cards is not a hand. Four of a kind needs a fifth card.'
        : 'Not a valid hand.';
      return { ok: false, reason };
    }
    if (state.mustInclude3D && !play.cards.includes(THREE_OF_DIAMONDS)) {
      return { ok: false, play, reason: 'The first play must include the 3♦.' };
    }
    if (goesOutOnTwoOfSpades(play, hand)) {
      return { ok: false, play, reason: "You can't go out on the 2♠." };
    }
    const cur = state.currentPlay;
    if (cur && play.size !== cur.size) {
      return { ok: false, play, reason: `You must play ${cur.size} card${cur.size > 1 ? 's' : ''}.` };
    }
    if (play.type === 'single' && nextHasOneCard(state)) {
      const top = highestCard(hand);
      if (play.cards[0] !== top) {
        return { ok: false, play, reason: `The next player has one card left, so a single must be your highest card, the ${cardLabel(top)}.` };
      }
    }
    if (cur && !beats(play, cur)) {
      return { ok: false, play, reason: `${describePlay(play)} doesn't beat ${describePlay(cur)}.` };
    }
    return { ok: true, play };
  }

  /**
   * Apply an action for the player to move. Mutates `state` and returns an event:
   *   { type: 'play', seat, play }
   *   { type: 'pass', seat }
   *   { type: 'trickEnd', seat, leader }   – everyone else passed; `leader` leads next
   *   { type: 'passLead', seat, next }     – a leader holding only the 2♠ hands on the lead
   *   { type: 'roundEnd', seat, play, winner, scores }
   */
  function step(state, action) {
    if (state.done) throw new Error('The round is over');
    const seat = state.turn;
    const n = state.numPlayers;

    if (action.type === 'pass') {
      if (!canPass(state)) {
        throw new Error(state.currentPlay
          ? 'Cannot pass: the next player has one card left, so the highest single must be played'
          : 'The leader cannot pass');
      }
      if (!state.currentPlay) {
        state.history.push({ seat, type: 'pass', trick: state.trick });
        state.turn = (seat + 1) % n;
        return { type: 'passLead', seat, next: state.turn };
      }
      state.history.push({ seat, type: 'pass', trick: state.trick });
      state.passesInRow++;
      if (state.passesInRow >= n - 1) {
        const leader = state.lastPlayer;
        state.currentPlay = null;
        state.lastPlayer = -1;
        state.passesInRow = 0;
        state.trick++;
        state.turn = leader;
        return { type: 'trickEnd', seat, leader };
      }
      state.turn = (seat + 1) % n;
      return { type: 'pass', seat };
    }

    const check = checkPlay(state, action.cards);
    if (!check.ok) throw new Error('Illegal play: ' + check.reason);
    const play = check.play;
    state.hands[seat] = state.hands[seat].filter(c => !play.cards.includes(c));
    state.currentPlay = play;
    state.lastPlayer = seat;
    state.passesInRow = 0;
    state.mustInclude3D = false;
    for (const c of play.cards) state.played.push(c);
    state.history.push({ seat, type: 'play', cards: play.cards, kind: play.kind, trick: state.trick });

    if (state.hands[seat].length === 0) {
      state.done = true;
      state.winner = seat;
      state.scores = scoreRound(state.hands, seat);
      return { type: 'roundEnd', seat, play, winner: seat, scores: state.scores };
    }
    state.turn = (seat + 1) % n;
    return { type: 'play', seat, play };
  }

  /** What `seat` can see: its own hand plus public information. This is what agents get. */
  function observe(state, seat) {
    return {
      seat,
      numPlayers: state.numPlayers,
      hand: state.hands[seat].slice(),
      handCounts: state.hands.map(h => h.length),
      turn: state.turn,
      currentPlay: state.currentPlay,
      lastPlayer: state.lastPlayer,
      passesInRow: state.passesInRow,
      mustInclude3D: state.mustInclude3D,
      played: state.played.slice(),
      history: state.history.slice(),
      trick: state.trick,
    };
  }

  function cloneState(state) {
    return Object.assign({}, state, {
      hands: state.hands.map(h => h.slice()),
      played: state.played.slice(),
      history: state.history.slice(),
      scores: state.scores ? state.scores.slice() : null,
    });
  }

  // ---------------------------------------------------------------- scoring

  function cardPenalty(n) { return n >= 13 ? 3 * n : n >= 10 ? 2 * n : n; }

  /** Zero-sum round scores: losers pay their penalty, the winner collects the total. */
  function scoreRound(hands, winner) {
    const scores = hands.map(h => -cardPenalty(h.length));
    scores[winner] = 0;
    scores[winner] = -scores.reduce((a, b) => a + b, 0);
    return scores;
  }

  // ---------------------------------------------------------------- headless play

  function actionKey(action) {
    return action.type === 'pass' ? 'pass' : sortCards(action.cards).join(',');
  }

  /**
   * Play a whole round with agents (each has act(observation, legalActions) -> action).
   * Returns the final state; state.scores holds the result. opts are passed to newRound.
   */
  function playRound(agents, opts) {
    const state = newRound(opts);
    let steps = 0;
    while (!state.done) {
      if (++steps > 5000) throw new Error('Round did not finish');
      const seat = state.turn;
      const legal = legalActions(state);
      const action = agents[seat].act(observe(state, seat), legal);
      const key = action && actionKey(action);
      if (!legal.some(a => actionKey(a) === key)) throw new Error(`Seat ${seat} chose an illegal action: ${key}`);
      step(state, action);
    }
    return state;
  }

  return {
    NUM_PLAYERS, HAND_SIZE, RANKS, RANK_PLURALS, SUITS, THREE_OF_DIAMONDS, TWO_OF_SPADES, FIVE_KINDS, PASS,
    rankOf, suitOf, cardId, cardLabel, sortCards, parseCard, parseCards,
    classify, beats, describePlay, forEachCombo, allFives, allPlays,
    mulberry32, randomSeed, deal, seatsWithoutCourt, seatsWithAllTwos, redealReason, newRound, nextHasOneCard, legalPlays, legalActions, canPass, checkPlay, step,
    observe, cloneState,
    cardPenalty, scoreRound, actionKey, playRound,
  };
});
