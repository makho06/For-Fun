/*
 * The trained models' thinking, off the page's thread and with a time limit.
 *
 * A Web Worker runs the models (model.js with its ALP or LP), so the page stays responsive while a
 * computer player thinks. If a move is not back within the time limit (2 s by default), the worker
 * is stopped (a fresh one starts on the next request) and the caller plays the heuristic's move.
 *
 * The page is opened from disk (file://), where browsers refuse to load script files into a worker.
 * So the worker is built from a Blob: the five modules register their factory functions in
 * Big2Factories as they load, and their source text (Function.prototype.toString) is put together
 * again in the worker. Each model's weights (Big2Models[id]) are posted to the worker the first
 * time the model is asked for a move.
 *
 *   const thinker = Big2Think.create(Big2Models, { timeoutMs: 2000 });   // null if no worker can run
 *   thinker.act(id, observation, legalActions)   // -> Promise of { index } (into legalActions), or
 *                                                //    { index: -1, timedOut: true } or { index: -1, error }
 */
(function (root) {
  'use strict';

  /** The worker's message loop (its source text is copied into the worker). */
  function workerMain() {
    const agents = {};
    self.onmessage = e => {
      const m = e.data;
      if (m.type === 'load') {
        try {
          agents[m.id] = new self.Big2Model.ModelAgent(self.Big2Model.load(m.W));
        } catch (err) {
          agents[m.id] = null;
          console.error('think.js: could not load', m.id, err);
        }
      } else if (m.type === 'act') {
        const agent = agents[m.id];
        if (!agent) { self.postMessage({ reqId: m.reqId, index: -1, error: 'model ' + m.id + ' not loaded' }); return; }
        try {
          const action = agent.act(m.obs, m.legal);
          self.postMessage({ reqId: m.reqId, index: m.legal.indexOf(action) });
        } catch (err) {
          self.postMessage({ reqId: m.reqId, index: -1, error: String(err) });
        }
      }
    };
  }

  function workerSource() {
    const F = root.Big2Factories || {};
    for (const name of ['engine', 'ai', 'lp', 'alp', 'model']) if (typeof F[name] !== 'function') throw new Error('think.js: ' + name + ' not loaded');
    return [
      'self.Big2Engine = (' + F.engine + ')();',
      'self.Big2AI = (' + F.ai + ')(self.Big2Engine);',
      'self.Big2LP = (' + F.lp + ')(self.Big2Engine);',
      'self.Big2ALP = (' + F.alp + ')(self.Big2Engine, self.Big2LP);',
      'self.Big2Model = (' + F.model + ')(self.Big2Engine, self.Big2AI, self.Big2LP, self.Big2ALP);',
      '(' + workerMain + ')();',
    ].join('\n');
  }

  function create(models, opts) {
    const timeoutMs = (opts && opts.timeoutMs) || 2000;
    let url;
    try {
      if (typeof Worker === 'undefined' || typeof Blob === 'undefined') return null;
      url = URL.createObjectURL(new Blob([workerSource()], { type: 'text/javascript' }));
      new Worker(url).terminate();                     // can a worker run here at all?
    } catch (err) {
      console.warn('think.js: no worker, the models will think on the page (no time limit):', err);
      return null;
    }
    let worker = null, nextId = 0;
    const loaded = new Set(), pending = new Map();
    const stats = { moves: 0, timeouts: 0, errors: 0 };

    function stop(reason) {
      if (worker) worker.terminate();
      worker = null;
      loaded.clear();
      for (const [reqId, p] of pending) { clearTimeout(p.timer); p.resolve({ index: -1, error: reason }); pending.delete(reqId); }
    }
    function start() {
      worker = new Worker(url);
      worker.onmessage = e => {
        const p = pending.get(e.data.reqId);
        if (!p) return;                                // answered after its time limit
        pending.delete(e.data.reqId);
        clearTimeout(p.timer);
        if (e.data.index < 0) stats.errors++;
        p.resolve(e.data);
      };
      worker.onerror = e => { stats.errors++; console.error('think.js: worker error', e.message); stop('worker error'); };
    }

    function act(id, obs, legal) {
      return new Promise(resolve => {
        if (!worker) start();
        if (!loaded.has(id)) { worker.postMessage({ type: 'load', id, W: models[id] }); loaded.add(id); }
        const reqId = ++nextId;
        stats.moves++;
        const timer = setTimeout(() => {
          pending.delete(reqId);
          stats.timeouts++;
          stop('restarted after a time-out');          // a stuck worker cannot be interrupted, only stopped
          resolve({ index: -1, timedOut: true });
        }, timeoutMs);
        pending.set(reqId, { resolve, timer });
        worker.postMessage({ type: 'act', reqId, id, obs, legal });
      });
    }

    return { act, stats, timeoutMs };
  }

  root.Big2Think = { create };
})(typeof self !== 'undefined' ? self : this);
