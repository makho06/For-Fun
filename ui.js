/*
 * Big 2 browser UI: you (bottom seat) against three computer players.
 * The rules live in engine.js and the computer players in ai.js; this file draws
 * the table and runs the turn loop.
 *
 * URL options:  ?watch     the computer plays all four seats (South with the hint player)
 *               ?seed=N    deal the first round from seed N
 *               ?ai=ID     the opponents: a model id (models/<id>.js), heuristic or random
 *               ?hint=ID   the hint player: a model id or heuristic
 *               ?timeout=MS  the models' time limit per move (default 2000 ms)
 */
(function () {
  'use strict';

  const E = window.Big2Engine;
  const AI = window.Big2AI;

  const HUMAN = 0;
  const params = new URLSearchParams(location.search);
  const WATCH = params.has('watch');
  const FIRST_SEED = params.has('seed') ? Number(params.get('seed')) : null;
  const NAMES = [WATCH ? 'South' : 'You', 'East', 'North', 'West'];

  // Players: the trained transformers (model.js; each models/<id>.js registers its weights in
  // Big2Models, in menu order; the v2 models need alp.js and the v1 model lp.js for the card prices),
  // the hand-written heuristic and a random player (ai.js). The opponents' choice plays seats 1-3;
  // the hint player answers the Hint button (and plays South in watch mode). A network is built the
  // first time it is chosen (on the page, to check it loads; one that fails is disabled in the menus).
  // The models think in a worker (think.js) with a time limit per move: past it, or on an error, the
  // heuristic's move is played instead.
  const MODELS = window.Big2Models || {};
  const PLAYERS = [
    ...Object.entries(MODELS).map(([id, W]) => ({ id, label: W.label || id, note: W.note || W.model, model: true })),
    { id: 'heuristic', label: 'Heuristic', note: 'Hand-written rules (ai.js): plays from its cheapest split of the hand. Tournament rating 0.' },
    { id: 'random', label: 'Random', note: 'A random legal move: a baseline.', noHint: true },
  ];
  const nets = {};
  function netFor(id) {
    if (!(id in nets)) {
      try { nets[id] = window.Big2Model.load(MODELS[id]); } catch (err) { console.error(err); nets[id] = null; }
    }
    return nets[id];
  }
  const usable = id => PLAYERS.some(p => p.id === id) && (!(id in MODELS) || (window.Big2Model && netFor(id) !== null));
  function makeAgent(id) {
    if (id === 'random') return new AI.RandomAgent();
    if (id in MODELS && usable(id)) return new window.Big2Model.ModelAgent(netFor(id));
    return new AI.HeuristicAgent();
  }
  const firstModel = PLAYERS.find(p => p.model && usable(p.id));
  const BEST = firstModel ? firstModel.id : 'heuristic';           // the default: the first model that loads
  const fromParam = (value, allowRandom) => {
    if (value === 'transformer') return BEST;                      // the old option's name
    return value && usable(value) && (allowRandom || value !== 'random') ? value : null;
  };
  let opponents = fromParam(params.get('ai'), true) || BEST;
  let hintPlayer = fromParam(params.get('hint'), false) || BEST;
  const playerOf = seat => (seat === HUMAN ? hintPlayer : opponents);

  const TIMEOUT_MS = params.has('timeout') ? Math.max(1, Number(params.get('timeout')) || 2000) : 2000;
  const thinker = window.Big2Think ? window.Big2Think.create(MODELS, { timeoutMs: TIMEOUT_MS }) : null;
  const inPage = {};                       // model agents on the page, used only if no worker can run
  /**
   * A player's move, as a promise. Models think in the worker; past the time limit, or if the model
   * fails, the heuristic's move is played (and a time-out is noted in the log). who: for that note.
   */
  function decide(id, obs, legal, who) {
    if (legal.length === 1) return Promise.resolve(legal[0]);
    if (id === 'random') return Promise.resolve(new AI.RandomAgent().act(obs, legal));
    if (!(id in MODELS) || !usable(id)) return Promise.resolve(new AI.HeuristicAgent().act(obs, legal));
    if (!thinker) {
      inPage[id] = inPage[id] || makeAgent(id);
      return Promise.resolve(inPage[id].act(obs, legal));
    }
    return thinker.act(id, obs, legal).then(r => {
      if (r.index >= 0 && r.index < legal.length) return legal[r.index];
      if (r.timedOut) log(`${who} took over ${TIMEOUT_MS / 1000} s to think, so the heuristic's move was played.`, 'round');
      else console.warn('ui.js: the model failed; playing the heuristic move:', r.error);
      return new AI.HeuristicAgent().act(obs, legal);
    });
  }

  function fillMenu(select, value, allowRandom) {
    select.replaceChildren(...PLAYERS.filter(p => allowRandom || !p.noHint).map(p => {
      const o = document.createElement('option');
      o.value = p.id;
      o.textContent = p.label;
      o.title = p.note;
      return o;
    }));
    select.value = value;
    select.title = PLAYERS.find(p => p.id === value).note;
  }
  // A model that fails to build stays in the menu, disabled, and the choice falls back to the heuristic.
  function choose(select, id) {
    if (!usable(id)) {
      const o = select.querySelector(`option[value="${id}"]`);
      if (o) o.disabled = true;
      id = 'heuristic';
    }
    select.value = id;
    select.title = PLAYERS.find(p => p.id === id).note;
    return id;
  }
  function setOpponents(id) { opponents = choose($('opponents'), id); }
  function setHintPlayer(id) { hintPlayer = choose($('hint-player'), id); }

  const app = {
    state: null,
    roundNo: 0,
    totals: [0, 0, 0, 0],
    rounds: [],                            // { n, winner, scores }
    scored: false,
    selected: new Set(),
    sortBy: 'rank',
    delay: 700,
    reveal: false,
    seatAction: [null, null, null, null],  // what each seat did last in this trick
    pile: null,                            // { play, seat, won }: the cards in the middle
    timer: null,
    modalPrimary: null,
    modalEscape: null,
  };

  // ------------------------------------------------------------ helpers

  const $ = id => document.getElementById(id);

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }

  const isYou = seat => seat === HUMAN && !WATCH;
  const verb = (seat, youForm, otherForm) => (isYou(seat) ? youForm : otherForm);
  const isRed = c => E.suitOf(c) === 0 || E.suitOf(c) === 2;
  const signed = n => (n > 0 ? '+' + n : n < 0 ? '−' + Math.abs(n) : '0');
  const humanTurn = () => !WATCH && app.state && !app.state.done && app.state.turn === HUMAN;

  function cardEl(id, small) {
    const rank = E.RANKS[E.rankOf(id)];
    const suit = E.SUITS[E.suitOf(id)];
    const card = el('div', 'card' + (isRed(id) ? ' red' : '') + (small ? ' small' : ''));
    card.dataset.id = id;
    card.title = E.cardLabel(id);
    const corner = cls => {
      const c = el('div', 'corner ' + cls);
      c.append(el('span', 'r', rank), el('span', 's', suit));
      return c;
    };
    card.append(corner('tl'), el('div', 'pip', suit), corner('br'));
    return card;
  }

  function cardsText(cards) {
    const span = el('span', 'cards');
    for (const c of cards) span.append(el('span', isRed(c) ? 'red' : '', E.cardLabel(c)));
    return span;
  }

  // ------------------------------------------------------------ rendering

  function render() {
    renderSeats();
    renderHand();
    renderPile();
    renderStatus();
    renderScores();
    renderTracker();
  }

  // Cards-played grid: suits as rows (♠ at the top), ranks 3 → 2 as columns.
  function buildTracker() {
    const grid = $('tracker');
    grid.append(el('div', 'hdr'));
    for (const r of E.RANKS) grid.append(el('div', 'hdr', r));
    for (const s of [3, 2, 1, 0]) {
      grid.append(el('div', 'suit' + (s === 0 || s === 2 ? ' red' : ''), E.SUITS[s]));
      for (let r = 0; r < 13; r++) {
        const id = E.cardId(r, s);
        const cell = el('div', 'cell' + (isRed(id) ? ' red' : ''), E.RANKS[r]);
        cell.dataset.id = id;
        grid.append(cell);
      }
    }
    const legend = $('tracker-legend');
    for (const [cls, text] of [['played', 'Played'], ['mine', WATCH ? "South's hand" : 'Your hand'], ['unseen', 'Not played yet']]) {
      const item = el('span');
      item.append(el('i', cls), document.createTextNode(text));
      legend.append(item);
    }
  }

  function renderTracker() {
    const st = app.state;
    const playedBy = new Map();
    for (const h of st.history) if (h.type === 'play') for (const c of h.cards) playedBy.set(c, h.seat);
    const mine = new Set(st.hands[HUMAN]);
    for (const cell of $('tracker').querySelectorAll('.cell')) {
      const id = Number(cell.dataset.id);
      const by = playedBy.get(id);
      const played = by !== undefined;
      cell.classList.toggle('played', played);
      cell.classList.toggle('mine', !played && mine.has(id));
      cell.title = E.cardLabel(id) + (played ? ': played by ' + NAMES[by]
        : mine.has(id) ? (WATCH ? ": in South's hand" : ': in your hand') : ': not played yet');
    }
    $('played-count').textContent = `${st.played.length} / 52`;
  }

  function renderSeats() {
    const st = app.state;
    document.querySelectorAll('.seat').forEach(root => {
      const seat = Number(root.dataset.seat);
      const left = st.hands[seat].length;
      root.classList.toggle('active', !st.done && st.turn === seat);
      // Whose play is on the table: they win the trick if everyone else passes.
      const leading = !st.done && !!st.currentPlay && st.lastPlayer === seat;
      root.classList.toggle('leading', leading);
      let tag = root.querySelector('.lead-tag');
      if (!tag) {
        tag = el('span', 'lead-tag', 'Winning');
        tag.title = 'Their play is on the table: if everyone else passes, they win the trick';
        root.querySelector('.nameplate').append(tag);
      }
      tag.hidden = !leading;
      root.querySelector('.name').textContent = NAMES[seat];
      const count = root.querySelector('.count');
      count.textContent = left === 1 ? '1 card' : left + ' cards';
      count.classList.toggle('warn', left === 1);

      const action = root.querySelector('.action');
      action.replaceChildren();
      const a = app.seatAction[seat];
      if (a) action.append(el('span', a.kind === 'pass' ? 'bubble pass' : 'bubble', a.kind === 'pass' ? 'Pass' : a.text));

      const box = root.querySelector('.bot-hand');
      if (box) {
        const faceUp = app.reveal || st.done;
        box.classList.toggle('faceup', faceUp);
        box.replaceChildren(...st.hands[seat].map(c => (faceUp ? cardEl(c, true) : el('div', 'card small back'))));
      }
    });
  }

  function handOrder(cards) {
    const bySuit = (a, b) => E.suitOf(a) - E.suitOf(b) || a - b;
    return cards.slice().sort(app.sortBy === 'suit' ? bySuit : (a, b) => a - b);
  }

  function renderHand() {
    const box = $('hand');
    const cards = handOrder(app.state.hands[HUMAN]);
    box.classList.toggle('watch', WATCH);
    box.replaceChildren();
    cards.forEach((id, i) => {
      const c = cardEl(id, false);
      if (app.selected.has(id)) c.classList.add('selected');
      if (app.sortBy === 'suit' && i > 0 && E.suitOf(id) !== E.suitOf(cards[i - 1])) c.classList.add('group-start');
      if (!WATCH) c.addEventListener('click', () => toggleCard(id));
      box.append(c);
    });
  }

  function renderPile() {
    const pile = $('pile');
    const p = app.pile;
    const key = p ? p.seat + ':' + p.play.cards.join(',') : '';
    if (pile.dataset.key !== key) {        // rebuild only when the play changes, so the drop animation runs once
      pile.dataset.key = key;
      pile.replaceChildren(...(p ? p.play.cards.map(c => cardEl(c, false)) : []));
    }
    pile.classList.toggle('won', !!(p && p.won));
    $('pile-label').textContent = pileLabel();
  }

  function leadText(seat) {
    return isYou(seat) ? 'Your lead' : NAMES[seat] + ' to lead';
  }

  function pileLabel() {
    const st = app.state;
    const p = app.pile;
    if (!p) {
      return st.mustInclude3D
        ? `${NAMES[st.turn]} ${verb(st.turn, 'have', 'has')} the 3♦ and ${verb(st.turn, 'lead', 'leads')}`
        : leadText(st.turn);
    }
    if (st.done) return `${NAMES[p.seat]} ${verb(p.seat, 'go', 'goes')} out with ${E.describePlay(p.play)}!`;
    if (p.won) {
      const won = `${NAMES[p.seat]} ${verb(p.seat, 'win', 'wins')} the trick`;
      return st.turn === p.seat ? won : `${won}. ${leadText(st.turn)}`;
    }
    if (st.passesInRow > 0) {
      const passes = st.passesInRow === 1 ? '1 pass' : st.passesInRow + ' passes';
      return `${NAMES[p.seat]} ${verb(p.seat, 'are', 'is')} winning the trick: ${E.describePlay(p.play)} (${passes})`;
    }
    return `${NAMES[p.seat]}: ${E.describePlay(p.play)}`;
  }

  function renderStatus() {
    const st = app.state;
    const myTurn = humanTurn();
    let main;
    if (st.done) main = 'Round over.';
    else if (WATCH) main = `Watching the computer play all four seats. ${NAMES[st.turn]} to play.`;
    else if (!myTurn) main = `${NAMES[st.turn]} is thinking…`;
    else {
      const legal = E.legalActions(st);
      const canPlay = legal.some(a => a.type === 'play');
      const cur = st.currentPlay;
      const hand = st.hands[HUMAN];
      const onlyTwoOfSpades = hand.length === 1 && hand[0] === E.TWO_OF_SPADES;
      const top = E.cardLabel(Math.max(...hand));
      const nextOnOne = E.nextHasOneCard(st) ? `${NAMES[(st.turn + 1) % 4]} has 1 card left` : '';
      if (!cur && !canPlay) main = "You only hold the 2♠, and you can't go out on it, so the lead passes on.";
      else if (!cur && st.mustInclude3D) main = 'Your lead. Your first play must include the 3♦.';
      else if (!cur && nextOnOne) main = `Your lead. ${nextOnOne}, so a single must be your highest card, the ${top}. Pairs and bigger are fine.`;
      else if (!cur) main = 'Your lead. Play any single, pair, triple or 5-card hand.';
      else if (onlyTwoOfSpades) main = "You only hold the 2♠, and you can't go out on it. Pass.";
      else if (!canPlay) main = `Nothing in your hand beats ${NAMES[st.lastPlayer]}'s ${E.describePlay(cur)}. Pass.`;
      else if (nextOnOne && cur.type === 'single') main = `${nextOnOne}: you must play your highest card, the ${top}. You can't pass.`;
      else main = `Beat ${NAMES[st.lastPlayer]}'s ${E.describePlay(cur)} with ${cur.size} card${cur.size > 1 ? 's' : ''}, or pass.`;
    }

    let sub = '';
    let subClass = '';
    let canPlaySelection = false;
    if (app.selected.size && !WATCH && !st.done) {
      const cards = [...app.selected];
      if (myTurn) {
        const check = E.checkPlay(st, cards);
        if (check.ok) {
          canPlaySelection = true;
          sub = '✓ ' + E.describePlay(check.play);
          subClass = 'ok';
          const after = st.hands[HUMAN].filter(c => !app.selected.has(c));
          if (after.length === 1 && after[0] === E.TWO_OF_SPADES) {
            sub += ". Careful: that leaves only the 2♠, and you can't go out on it.";
            subClass = 'warn';
          }
        } else {
          sub = '✗ ' + check.reason;
          subClass = 'bad';
        }
      } else {
        const play = E.classify(cards);
        sub = play ? 'Selected: ' + E.describePlay(play) : 'Selected cards are not a valid hand.';
      }
    }

    $('status-main').textContent = main;
    const subEl = $('status-sub');
    subEl.textContent = sub;
    subEl.className = 'status-sub ' + subClass;
    $('btn-play').disabled = !canPlaySelection;
    $('btn-pass').disabled = !(myTurn && st.currentPlay && E.canPass(st));
    $('btn-hint').disabled = !myTurn;
    $('btn-redeal').disabled = st.done;
    $('btn-sort').textContent = app.sortBy === 'rank' ? 'Sort by suit' : 'Sort by rank';
  }

  function renderScores() {
    const body = $('score-body');
    body.replaceChildren();
    const top = Math.max(...app.totals);
    app.totals.forEach((total, seat) => {
      const tr = el('tr', app.rounds.length && total === top ? 'leader' : '');
      tr.append(el('td', '', NAMES[seat]), el('td', 'num', signed(total)));
      body.append(tr);
    });
    $('round-history').replaceChildren(...app.rounds.slice().reverse().map(r =>
      el('li', '', `Round ${r.n}: ${NAMES[r.winner]} won ${signed(r.scores[r.winner])}`)));
  }

  function log(parts, cls) {
    const li = el('li', cls || '');
    for (const part of [].concat(parts)) li.append(typeof part === 'string' ? document.createTextNode(part) : part);
    $('log').append(li);
    const box = $('log-scroll');
    box.scrollTop = box.scrollHeight;
  }

  function logPlay(seat, play) {
    const name = el('b', '', NAMES[seat] + ': ');
    if (play.type === 'single') log([name, cardsText(play.cards)]);
    else log([name, E.describePlay(play) + '  ', cardsText(play.cards)]);
  }

  // ------------------------------------------------------------ game flow

  function newGame() {
    app.totals = [0, 0, 0, 0];
    app.rounds = [];
    app.roundNo = 0;
    startRound();
  }

  // again: the Redeal button threw in the last deal, so the same round starts over with a new deal.
  function startRound(again = false) {
    clearTimeout(app.timer);
    closeModal();
    const thrownIn = again ? app.state.seed : null;
    if (!again) app.roundNo++;
    const seed = app.roundNo === 1 && FIRST_SEED !== null && !again ? FIRST_SEED : E.randomSeed();
    app.state = E.newRound({ seed, redeal: true });
    app.scored = false;
    app.selected.clear();
    app.seatAction = [null, null, null, null];
    app.pile = null;
    $('log').replaceChildren();
    $('round-info').textContent = `Round ${app.roundNo} · deal #${app.state.seed}`;
    if (again) log(`Redeal: deal #${thrownIn} was thrown in.`, 'round');
    for (const why of app.state.redeals) {
      const who = seats => seats.map(s => NAMES[s]).join(' and ');
      const reasons = [];
      if (why.noCourt.length) reasons.push(`${who(why.noCourt)} had no J, Q or K`);
      if (why.allTwos.length) reasons.push(`${who(why.allTwos)} had all four 2s`);
      log(`Redeal: ${reasons.join('; ')}.`, 'round');
    }
    const first = app.state.turn;
    log(`${NAMES[first]} ${verb(first, 'have', 'has')} the 3♦ and ${verb(first, 'lead', 'leads')}.`, 'round');
    next(app.delay);
  }

  // Draw the table, then wait for you or schedule the next computer move.
  function next(delay) {
    const st = app.state;
    render();
    if (st.done) {
      app.timer = setTimeout(showRoundEnd, Math.max(900, delay));
      return;
    }
    if (st.turn === HUMAN && !WATCH) {
      // Holding only the 2♠ as leader: the only move is to hand on the lead.
      if (!st.currentPlay && E.legalActions(st).every(a => a.type === 'pass')) {
        app.timer = setTimeout(() => apply(E.PASS), Math.max(1500, delay));
      }
      return;
    }
    app.timer = setTimeout(computerTurn, delay);
  }

  // The move arrives later (the model thinks in a worker); it is dropped if the deal has changed meanwhile.
  function computerTurn() {
    const st = app.state;
    const seat = st.turn, step = st.history.length;
    decide(playerOf(seat), E.observe(st, seat), E.legalActions(st), NAMES[seat]).then(action => {
      if (app.state === st && st.history.length === step && !st.done) apply(action);
    });
  }

  function apply(action) {
    const st = app.state;
    const seat = st.turn;
    const ev = E.step(st, action);
    let pause = app.delay;
    switch (ev.type) {
      case 'play':
      case 'roundEnd':
        if (!app.pile || app.pile.won) app.seatAction = [null, null, null, null]; // a new trick starts
        app.seatAction[seat] = { kind: 'play', text: E.describePlay(ev.play) };
        app.pile = { play: ev.play, seat, won: false };
        logPlay(seat, ev.play);
        if (ev.type === 'roundEnd') log(`${NAMES[seat]} ${verb(seat, 'are', 'is')} out!`, 'out');
        break;
      case 'pass':
        app.seatAction[seat] = { kind: 'pass' };
        log(`${NAMES[seat]} ${verb(seat, 'pass', 'passes')}`, 'pass');
        break;
      case 'trickEnd':
        app.seatAction[seat] = { kind: 'pass' };
        app.pile.won = true;
        log(`${NAMES[seat]} ${verb(seat, 'pass', 'passes')}`, 'pass');
        log(`${NAMES[ev.leader]} ${verb(ev.leader, 'win', 'wins')} the trick`, 'pass');
        pause = Math.round(app.delay * 1.5);
        break;
      case 'passLead':
        app.seatAction[seat] = { kind: 'pass' };
        log(`${NAMES[seat]} only ${verb(seat, 'hold', 'holds')} the 2♠, so the lead passes to ${NAMES[ev.next]}`, 'pass');
        break;
    }
    if (seat === HUMAN) app.selected.clear();
    next(pause);
  }

  function showRoundEnd() {
    const st = app.state;
    if (app.scored) return;
    app.scored = true;
    app.totals = app.totals.map((t, i) => t + st.scores[i]);
    app.rounds.push({ n: app.roundNo, winner: st.winner, scores: st.scores.slice() });
    renderScores();

    const table = el('table', 'result');
    const head = el('tr');
    head.append(el('th', '', 'Player'), el('th', '', 'Cards left'), el('th', 'num', 'Round'), el('th', 'num', 'Total'));
    table.append(head);
    for (let seat = 0; seat < 4; seat++) {
      const left = st.hands[seat];
      const tr = el('tr', seat === st.winner ? 'winner' : '');
      const cardsTd = el('td');
      if (left.length) {
        const mini = el('div', 'mini');
        left.forEach(c => mini.append(cardEl(c, true)));
        cardsTd.append(mini);
      } else {
        cardsTd.textContent = 'Out!';
      }
      const pts = st.scores[seat];
      tr.append(
        el('td', '', NAMES[seat] + (left.length ? ` (${left.length})` : '')),
        cardsTd,
        el('td', 'num ' + (pts > 0 ? 'pos' : pts < 0 ? 'neg' : ''), signed(pts)),
        el('td', 'num', signed(app.totals[seat])));
      table.append(tr);
    }
    const note = el('p', 'note',
      'Each loser pays 1 point per card left, doubled with 10–12 cards and tripled with 13. The winner collects the total.');
    const title = isYou(st.winner) ? 'You win the round!' : `${NAMES[st.winner]} wins the round`;
    openModal(title, [table, note], [{ label: 'Next round', primary: true, onClick: startRound }], null);
  }

  // ------------------------------------------------------------ your actions

  function toggleCard(id) {
    if (app.state.done) return;
    if (app.selected.has(id)) app.selected.delete(id);
    else app.selected.add(id);
    renderHand();
    renderStatus();
  }

  function shakeStatus() {
    const s = $('status-sub');
    s.classList.remove('shake');
    void s.offsetWidth; // restart the animation
    s.classList.add('shake');
  }

  function playSelected() {
    if (!humanTurn()) return;
    const check = E.checkPlay(app.state, [...app.selected]);
    if (!check.ok) {
      renderStatus();
      if (!app.selected.size) $('status-sub').textContent = 'Select the cards you want to play.';
      shakeStatus();
      return;
    }
    apply({ type: 'play', cards: check.play.cards });
  }

  function passTurn() {
    if (!humanTurn() || !app.state.currentPlay) return;
    if (!E.canPass(app.state)) {
      const sub = $('status-sub');
      sub.textContent = "You can't pass here.";
      sub.className = 'status-sub bad';
      shakeStatus();
      return;
    }
    apply(E.PASS);
  }

  function hint() {
    if (!humanTurn()) return;
    const st = app.state, step = st.history.length;
    const sub = $('status-sub');
    sub.textContent = 'Hint: thinking…';
    decide(hintPlayer, E.observe(st, HUMAN), E.legalActions(st), 'The hint').then(action => {
      if (app.state !== st || st.history.length !== step || !humanTurn()) return;
      app.selected = new Set(action.type === 'play' ? action.cards : []);
      renderHand();
      renderStatus();
      sub.textContent = action.type === 'play' ? 'Hint: ' + E.describePlay(action.play) : 'Hint: pass.';
      sub.className = 'status-sub warn';
    });
  }

  /** The Redeal button: throw in this deal (unscored) and deal again; asks first once cards are played. */
  function redeal() {
    const st = app.state;
    if (st.done) return;
    if (st.history.some(h => h.type === 'play') &&
        !confirm('Throw in this deal and deal again? This round will not be scored.')) return;
    startRound(true);
  }

  function toggleSort() {
    app.sortBy = app.sortBy === 'rank' ? 'suit' : 'rank';
    renderHand();
    renderStatus();
  }

  // ------------------------------------------------------------ modal

  function openModal(title, nodes, buttons, onEscape) {
    $('modal-title').textContent = title;
    $('modal-body').replaceChildren(...nodes);
    const actions = $('modal-actions');
    actions.replaceChildren();
    app.modalPrimary = null;
    app.modalEscape = onEscape;
    for (const b of buttons) {
      const btn = el('button', 'btn' + (b.primary ? ' primary' : ''), b.label);
      btn.addEventListener('click', b.onClick);
      actions.append(btn);
      if (b.primary) app.modalPrimary = b.onClick;
    }
    $('modal').hidden = false;
    const primary = actions.querySelector('.primary');
    if (primary) primary.focus();
  }

  function closeModal() {
    $('modal').hidden = true;
    app.modalPrimary = null;
    app.modalEscape = null;
  }

  const RULES = [
    ['Goal', 'be the first to play all 13 of your cards.'],
    ['Card order', '3 4 5 6 7 8 9 10 J Q K A 2, and suits ♦ < ♣ < ♥ < ♠. The 2♠ is the highest card.'],
    ['Redeal', 'if anyone is dealt no J, Q or K, or all four 2s, all the cards are shuffled and dealt again.'],
    ['Start', 'whoever holds the 3♦ leads, and the first play must include it.'],
    ['Plays', 'a single, a pair, three of a kind, or a 5-card hand. Each play must have the same number of cards as the one before and beat it.'],
    ['5-card hands', 'from low to high: straight, flush, full house, four of a kind (plus any card), straight flush.'],
    ['Straights', '3-4-5-6-7 up to 10-J-Q-K-A, plus A-2-3-4-5. No other straight may contain a 2, so no J-Q-K-A-2 or 2-3-4-5-6.'],
    ['Comparing straights and flushes', 'highest rank first, then the next highest, and so on, so A-2-3-4-5 (topped by the 2) is the highest straight. Suit only counts when every rank matches; then the suit of the highest card decides.'],
    ['Full house and four of a kind', 'a full house compares by its three of a kind, four of a kind by its four. Pairs compare by rank, then by the higher suit.'],
    ['Passing', 'play goes round in order: You → East → North → West. Passing only skips that turn; you can play again when it comes back. When the other three pass in a row, the last player to play leads anything.'],
    ['Next player on one card', "if the player after you has one card left, any single you play must be your highest card, and you can't pass on a single that card beats. Pairs, triples and 5-card hands are not affected."],
    ['The 2♠', "you can't go out by playing the 2♠ on its own as your last card."],
    ['Scoring', 'each loser pays 1 point per card left, doubled with 10–12 cards and tripled with 13. The winner collects the total.'],
  ];

  function showRules() {
    const list = el('ul', 'rules');
    for (const [head, text] of RULES) {
      const li = el('li');
      li.append(el('b', '', head + ': '), document.createTextNode(text));
      list.append(li);
    }
    const keys = el('p', 'keys', 'Keys: Enter = play · P = pass · H = hint · S = sort · R = redeal · Esc = clear selection');
    openModal('Big 2 house rules', [list, keys], [{ label: 'Close', primary: true, onClick: closeModal }], closeModal);
  }

  // ------------------------------------------------------------ wiring

  $('btn-play').addEventListener('click', playSelected);
  $('btn-pass').addEventListener('click', passTurn);
  $('btn-hint').addEventListener('click', hint);
  $('btn-redeal').addEventListener('click', redeal);
  $('btn-sort').addEventListener('click', toggleSort);
  // Phone layout: the options sit behind the Menu button (style.css shows them in the top bar elsewhere).
  const closeMenu = () => { $('menu').classList.remove('open'); $('btn-menu').setAttribute('aria-expanded', 'false'); };
  $('btn-menu').addEventListener('click', () => {
    $('btn-menu').setAttribute('aria-expanded', String($('menu').classList.toggle('open')));
  });
  $('btn-rules').addEventListener('click', () => { closeMenu(); showRules(); });
  $('btn-new').addEventListener('click', () => {
    closeMenu();
    if (app.roundNo > 0 && !confirm('Start a new game? Scores go back to zero.')) return;
    newGame();
  });
  $('speed').addEventListener('change', e => { app.delay = Number(e.target.value); });
  fillMenu($('opponents'), opponents, true);
  fillMenu($('hint-player'), hintPlayer, false);
  $('opponents').addEventListener('change', e => setOpponents(e.target.value));
  $('hint-player').addEventListener('change', e => setHintPlayer(e.target.value));
  $('reveal').addEventListener('change', e => { app.reveal = e.target.checked; renderSeats(); });

  document.addEventListener('keydown', e => {
    const tag = e.target.tagName;
    if (tag === 'BUTTON' || tag === 'SELECT' || tag === 'INPUT') return; // let focused controls handle keys
    if (!$('modal').hidden) {
      if (e.key === 'Enter' && app.modalPrimary) { e.preventDefault(); app.modalPrimary(); }
      else if (e.key === 'Escape' && app.modalEscape) app.modalEscape();
      return;
    }
    if (e.key === 'Enter') { e.preventDefault(); playSelected(); }
    else if (e.key === 'p' || e.key === 'P') passTurn();
    else if (e.key === 'h' || e.key === 'H') hint();
    else if (e.key === 's' || e.key === 'S') toggleSort();
    else if (e.key === 'r' || e.key === 'R') redeal();
    else if (e.key === 'Escape') { app.selected.clear(); renderHand(); renderStatus(); }
  });

  window.addEventListener('error', e => {
    document.body.dataset.error = e.message;
    $('status-main').textContent = 'Error: ' + e.message;
  });
  window.addEventListener('unhandledrejection', e => {          // errors after a computer move arrives
    const message = e.reason && e.reason.message ? e.reason.message : String(e.reason);
    document.body.dataset.error = message;
    $('status-main').textContent = 'Error: ' + message;
  });

  buildTracker();
  newGame();
})();
