/* Direct integration tests of the game's event handlers with a tiny DOM adapter.
   These exercise the product scripts with real mission data, not CSS or WebKit. */
const fs = require('node:fs'),
  vm = require('node:vm'),
  path = require('node:path');
const assert = require('node:assert/strict'),
  test = require('node:test');
const F = require('../web/core'),
  Mesh = require('../web/mesh');
const app = path.resolve(__dirname, '../web');
function ui() {
  const nodes = {},
    events = {},
    timers = new Map(),
    mem = new Map();
  let serial = 0;
  class Element {
    constructor(key) {
      this.key = key;
      this.dataset = {};
      this.style = { setProperty() {} };
      this.hidden = false;
      this.children = [];
    }
    set innerHTML(s) {
      this.html = s;
      for (const m of s.matchAll(/id="([\w-]+)"/g)) nodes[m[1]] = new Element(m[1]);
    }
    get innerHTML() {
      return this.html;
    }
    setAttribute(k, x) {
      this[k] = x;
    }
    removeAttribute(k) {
      delete this[k];
    }
    addEventListener(k, f) {
      this['on' + k] = f;
    }
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 1280, height: 500, right: 1280, bottom: 500 };
    }
    setPointerCapture() {}
    focus() {}
    close() {
      this.open = false;
    }
    showModal() {
      this.open = true;
    }
    querySelectorAll() {
      return [];
    }
    append() {}
    remove() {}
    click() {}
  }
  const byId = (k) => nodes[k] ?? (nodes[k] = new Element(k));
  const time = (fn) => {
    const i = ++serial;
    timers.set(i, fn);
    return i;
  };
  const context = {
    console,
    TextEncoder,
    Math,
    Blob,
    URL,
    performance,
    requestAnimationFrame: time,
    cancelAnimationFrame: (k) => timers.delete(k),
    setTimeout: time,
    clearTimeout: (k) => timers.delete(k),
    scrollTo() {},
    matchMedia: () => ({ matches: false }),
    localStorage: { getItem: (k) => mem.get(k) ?? null, setItem: (k, v) => mem.set(k, v) },
    Stage: { size() {}, reset() {}, state: {}, fly() {}, progress: (x) => x / 100 },
    document: {
      getElementById: byId,
      querySelector: byId,
      querySelectorAll: () => [],
      body: byId('body'),
      createElement: (k) => new Element(k),
      addEventListener: (k, f) => (events[k] = f),
    },
  };
  context.window = context;
  vm.createContext(context);
  for (const file of ['records', 'core', 'mesh', 'memory', 'app', 'research']) {
    vm.runInContext(fs.readFileSync(path.join(app, file + '.js'), 'utf8'), context, { filename: file });
  }
  return {
    node: byId,
    click: (act, data = {}) =>
      events.click({ target: { closest: () => ({ dataset: { act, ...data } }) } }),
    drain: () => {
      for (let i = 0; timers.size && i < 120; i++) {
        let [id, fn] = timers.entries().next().value;
        timers.delete(id);
        fn(i * 50);
      }
    },
    read: (key) => vm.runInContext(key, context),
  };
}
test('drag, plan, all four flights, proof, pair sample, next', () => {
  const app = ui();
  assert.match(app.node('deck').html, /Bridge the gap/);
  const grip = app.node('grip');
  grip.onpointerdown({ clientX: 0, pointerId: 1 });
  grip.onpointermove({ clientX: 95 });
  grip.onpointerup({ clientX: 95 });
  assert.match(app.node('deck').html, /Fly plan/);
  app.click('burn', { s: 0, i: 0 });
  app.click('fly');
  app.drain();
  assert.match(app.node('deck').html, /stronger plan/);
  app.click('plan');
  app.click('burn', { s: 0, i: 0 });
  app.click('fly');
  app.drain();
  assert.match(app.node('deck').html, /classical limit/);
  app.click('why');
  assert.match(app.node('dialog').html, /16 possible/);
  app.click('close');
  app.click('pair');
  app.drain();
  assert.match(app.node('deck').html, /85.36%/);
  assert.equal(app.read('samples.trials'), 4096);
  app.click('next');
  assert.equal(app.read('current'), 1);
});
test('each campaign sector can be completed by a classical expert and a simulated pair', () => {
  const a = ui();
  for (let i = 0; i < 5; i++) {
    a.click('select', { i });
    a.click('connect');
    const best = a.read('cert.c');
    [best.left, best.right].forEach((bits, s) =>
      bits.forEach((b, j) => {
        if (b !== a.read('plans')[s][j]) a.click('burn', { s, i: j });
      }),
    );
    a.click('fly');
    a.drain();
    assert.equal(a.read('phase'), 'review');
    a.click('pair');
    a.drain();
    assert.equal(a.read('phase'), 'quantum');
  }
  assert.equal(a.read('progressLog.length'), 5);
});
test('ward against bad missions and wrong classical or quantum baselines', () => {
  for (const bad of [[], [[]], [[1, 2], [2]], [[0]], [[null]], [['<svg>']], [[100]], [[1.1]]])
    assert.throws(() => F.validate(bad));
  const c = F.certify([
    [1, 1],
    [1, -1],
  ]);
  assert.equal(c.c.won, 3);
  assert.ok(c.lower > 0.85355 && c.upper < 0.85356);
  assert.equal(
    F.certify([
      [-4, 2, 7],
      [-2, 2, 0],
      [7, 0, 2],
    ]).advantage,
    false,
  );
  const s = F.evolve(907);
  assert.ok(s.hot.lower > s.cold.upper + 0.01);
  const trial = F.simulate(c.m, c.optim, 16000, 1, 802);
  assert.ok(Math.abs(trial.wins / trial.trials - c.lower) < 0.012);
  for (const [a, b, c, d] of Object.values(trial.bins))
    assert.ok(Math.abs((a + b - c - d) / (a + b + c + d)) < 0.06);
});
test('replay reconciles with offline analysis', () => {
  const t = require('../data/azure-windows.json'),
    s = require('../results/sensitivity.json');
  for (const k of ['default', 'fixed', 'zero', 'slow', 'ideal', 'priced', 'weak', 'fixed_ideal']) {
    const r = Mesh.replay(t, s[k].device, s[k].patch_allowed);
    assert.deepEqual(r.classical, s[k].classical);
    assert.equal(r.verdict, s[k].verdict);
    assert.ok(Math.abs(r.net - s[k].net) < 0.01);
  }
  assert.throws(() => Mesh.parseCSV('wrong,side,class\n0,A,2'));
  assert.throws(() => Mesh.parseCSV('time_ms,side,class\n-1,A,2'));
  const ex = Mesh.parseCSV(fs.readFileSync(path.join(app, '../data/example.csv'), 'utf8'));
  assert.equal(Mesh.replay(ex).classical.misses, 0);
});
test('one gesture changes the physical crossing and the answer', () => {
  const h = ui();
  h.click('connect');
  assert.equal(h.read('cert.c.won'), 3);
  h.click('twist');
  assert.equal(h.read('cert.c.won'), 4);
  assert.equal(h.read('cert.advantage'), false);
  h.click('twist');
  assert.equal(h.read('cert.advantage'), true);
});
test('all labs, timing challenge and delayed traffic are navigable', () => {
  const h = ui();
  h.click('forge');
  assert.match(h.node('pane').html, /World workshop/);
  h.click('cell', { i: 0, j: 0 });
  h.click('kind', { k: 1 });
  assert.match(h.node('pane').html, /Proven tie/);
  h.click('undo');
  assert.match(h.node('pane').html, /Quantum advantage/);
  h.click('hunt');
  assert.match(h.node('pane').html, /unique candidates/);
  h.click('switchLab');
  assert.match(h.node('study').html, /crossing/i);
  h.click('tryhot');
  h.click('launchworld');
  assert.equal(h.read('current'), -1);
  h.click('connect');
  h.click('fly');
  h.drain();
  h.click('pair');
  h.drain();
  h.click('inspect');
  h.click('sample');
  assert.match(h.node('roll').html, /wins/);
  for (const id of ['switch', 'hiddenGain', 'time', 'links', 'hardware', 'pair']) {
    h.click('study', { id });
    assert.ok(h.node('study').html.length > 350);
  }
  h.click('study', { id: 'hiddenGain' });
  h.click('drop', { s: 0, i: 1 });
  assert.match(h.node('study').html, /gap is gone/);
  h.click('restoreAll');
  assert.match(h.node('study').html, /whole network has an advantage/);
  h.click('study', { id: 'time' });
  h.click('playBonus');
  h.click('runTimes');
  assert.match(h.node('deck').html, /90.00%/);
  h.click('copyTimes');
  assert.match(h.node('deck').html, /You cracked it/);
  h.click('dispatch');
  assert.match(h.node('pane').html, /371,254/);
  h.click('useLLM');
  assert.match(h.node('pane').html, /4,311/);
});
test('clocks are nontrivial across all 64 schedule pairs', () => {
  const mission = require('../results/contrarian.json').ideal;
  const scores = [];
  for (let plan = 0; plan < 64; plan++) {
    const times = Array.from({ length: 6 }, (_, i) => (plan >> i) & 1);
    scores.push(F.timingScore(mission.matrix, times.slice(0, 3), times.slice(3)));
  }
  assert.ok(Math.max(...scores) > 0.9414);
  assert.equal(scores.filter((s) => s > 0.94).length, 1);
});
test('dispatch can wait for a current message and exports the executed rule', () => {
  const text = fs.readFileSync(path.join(app, '../data/example.csv'), 'utf8');
  const t = Mesh.parseCSV(text, 100, 1, 4);
  const r = Mesh.replay(t);
  assert.equal(r.classical.misses, 0);
  assert.equal(r.policies.protocol, 'current-message');
  assert.equal(r.available_fraction, 0);
});
test('night shift budgets, weather replay and no future deck exposure', () => {
  const h = ui();
  h.click('night');
  const play = () => {
    for (let i = 0; i < 7; i++) {
      h.click(i < 2 ? 'useCharge' : 'keepCharge');
      if (i === 2) h.click('useCharge');
    }
    assert.equal(h.read('shift.stock'), 0);
    assert.equal(h.read('shift.t'), 7);
    assert.match(h.node('deck').html, /Read flight log/);
    return h.read('JSON.stringify(shift.history)');
  };
  const one = play();
  h.click('shiftReplay');
  const two = play();
  assert.equal(one, two);
  h.click('ledger');
  assert.match(h.node('dialog').html, /forecast|always gives/);
});
test('capacity uses the original observation model', () => {
  for (const [name, expected] of [
    ['azure', 664.850225],
    ['llm', 19.95571],
  ]) {
    const t = require('../data/' + name + '-windows.json');
    const r =
      name === 'azure'
        ? require('../results/dispatch.json')
        : require('../results/inference.json').default;
    const cap = Mesh.capacity(t, r);
    assert.ok(Math.abs(cap.minimum - expected) < 0.01);
    assert.ok(cap.contexts.every((g) => g.proof));
  }
});

test('memory fit agrees across two implementations on probe counts', () => {
  const R = require('../web/memory');
  const d = require('../examples/memory/calibration.json');
  const ref = require('../examples/memory/plan.json');
  const rows = R.parse(d),
    best = R.optimize(rows);
  assert.deepEqual(best.slots, ref.slots);
  assert.ok(Math.abs(best.score - ref.model_score) < 1e-11);
  assert.ok(Math.abs(best.upper - ref.model_margin_upper) < 1e-11);
  assert.ok(Math.abs(R.cap(best.slots.length) - ref.null_per_trillion / 1e12) < 1e-12);
  assert.equal(R.cap(1), R.cap(8, 1));
  assert.throws(() => R.optimize(rows, [19]));
  assert.throws(() => R.parse({ ...d, slots: [d.slots[0], d.slots[0]] }));
  assert.throws(() => R.parse({ ...d, deadline_ns: 100 }));
  assert.throws(() => R.parse({ ...d, isolation_ns: 170 }));
  assert.throws(() => R.parse({ ...d, run: false }));
  const bad = structuredClone(d);
  bad.slots[0].probes[0][0] = 5000;
  assert.throws(() => R.parse(bad));
  for (let j = 1; j <= 17; j++) assert.ok(R.optimize(rows, [j]).score < 0.853554);
});
test('player can pick calls, fit a memory, remove its advantage, and try two moving clocks', () => {
  const h = ui();
  h.click('study', { id: 'links' });
  assert.match(h.node('scheduleRead').html, /1 deadline/);
  h.click('listenAt', { id: 5 });
  assert.match(h.node('scheduleRead').html, /2 deadlines/);
  h.click('fitClock');
  assert.match(h.node('scheduleRead').html, /8 deadlines/);
  assert.match(h.node('scheduleRead').html, /81.48%/);
  h.node('ahead').oninput({ target: { value: '100' } });
  assert.match(h.node('scheduleRead').html, /no predicted separation/);
  h.click('memoryProof');
  assert.match(h.node('dialog').html, /eight equal/);
  h.click('close');
  h.click('movingClock');
  assert.match(h.node('clockRead').html, /100 preassigned/);
  h.node('idealClock').checked = false;
  h.node('tau').value = '1';
  h.node('tau').oninput();
  assert.match(h.node('clockRead').html, /Ordinary instructions/);
  h.click('fixedClock');
  assert.match(h.node('scheduleRead').html, /8 deadlines/);
  h.click('resetClock');
  assert.match(h.node('scheduleRead').html, /1 deadline/);
});

test('one physical calibration frame is shared across every eligible slot', () => {
  const R = require('../web/memory');
  const data = structuredClone(require('../examples/memory/calibration.json'));
  const diag = [10, 10, 2, 10],
    off = [6, 10, 6, 10],
    full = [10, 10, 0, 10],
    half = [5, 10, 5, 10];
  data.slots = [
    { slot: 1, probes: [diag, off, off, diag] },
    { slot: 2, probes: [full, half, half, full] },
  ];
  const fit = R.parse(data);
  for (const r of fit) assert.ok(Math.abs(r.f[0] - 0.8) < 1e-10);
});

test('a four-swap victory and independent exact design are playable', () => {
  const h = ui();
  h.click('missions');
  h.click('dawnLab');
  assert.match(h.node('study').html, /clocks are locked/);
  for (let j = 0; j < 4; j++) {
    h.click('tether', { id: j });
    h.click('tether', { id: j + 4 });
    if (j < 3) assert.doesNotMatch(h.node('study').html, /separated the clocks/);
  }
  assert.match(h.node('study').html, /separated the clocks/);
  assert.match(h.node('study').html, /77.59%/);
  h.click('dawnOptimal');
  assert.match(h.node('dialog').html, /200 equally likely/);
  h.click('close');
  h.click('dawnUndo');
  assert.doesNotMatch(h.node('study').html, /separated the clocks/);
  h.click('dawnSolve');
  assert.match(h.node('study').html, /separated the clocks/);
  h.click('dawnReset');
  assert.match(h.node('study').html, /clocks are locked/);
});
test('every one of 1,680 distinguishable clock layouts has the right marginal and win condition', () => {
  const R = require('../web/memory');
  const used = new Set();
  let wins = 0;
  function visit(layout, left) {
    if (left.length) {
      const a = new Set();
      for (const j of left) {
        const label = Math.max(0, j - 3);
        if (!a.has(label))
          visit(
            layout.concat(j),
            left.filter((x) => x !== j),
          );
        a.add(label);
      }
      return;
    }
    const p = R.clockChallenge(layout);
    used.add(layout.join());
    assert.deepEqual(
      p.mass.map((row) => row.reduce((x, y) => x + y)),
      [4, 1, 1, 1, 1],
    );
    assert.equal(p.won, p.crossed);
    if (p.won) wins++;
  }
  visit([], [0, 1, 2, 3, 4, 5, 6, 7]);
  assert.equal(used.size, 1680);
  assert.equal(wins, 24);
});

test('Fez and Torino projected wirings agree with Python, including the local mixture', () => {
  const b = require('../results/instruments.json');
  for (const name of ['fez', 'torino']) {
    const trial = b.transfer[name],
      reference = trial.program;
    const candidate = F.wire(reference.matrix, reference.table);
    assert.deepEqual(candidate.controllers, reference.controllers);
    const q = F.playProgram(reference.matrix, trial.evaluation, candidate.controllers);
    const [x, y] = trial.fixed_plan_projection.split('/').map(Number);
    assert.equal(q, x / y);
  }
  const a = ui();
  a.click('study', { id: 'hardware' });
  assert.match(a.node('study').html, /95.44%/);
  a.click('deviceName', { device: 'torino' });
  a.click('showCal');
  assert.match(a.node('dialog').html, /Sample one/);
  a.click('close');
  a.click('myProbe');
  a.click('probeWorld');
  assert.match(a.node('pane').html, /Processor counts|Test processor counts/);
});
test('recover all four delayed benchmarks using chronological arrivals', () => {
  const expected = require('../results/online.json');
  for (const name of ['llm', 'azure']) {
    const trace = {
      ...require('../data/' + name + '-windows.json'),
      pairs: require('../data/' + name + '-pairs.json'),
    };
    for (const swap of [true, false]) {
      const r = Mesh.live(trace, swap);
      const ref = expected[name + '_' + (swap ? 'swapped' : 'fixed')];
      assert.equal(r.patch, ref.patch);
      assert.equal(r.frozen, ref.frozen);
      assert.ok(Math.abs(r.misses - ref.misses) < 1e-7);
      assert.ok(Math.abs(r.guarantee - ref.guarantee) < 1e-7);
      for (const [arm, details] of Object.entries(ref.arms)) {
        assert.ok(Math.abs(details.loss - r.arms[arm].loss) < 1e-7);
        assert.equal(details.best, r.arms[arm].best);
      }
    }
  }
  const text = fs.readFileSync(path.join(app, '../data/example.csv'), 'utf8');
  const t = Mesh.parseCSV(text);
  assert.ok(Math.abs(Mesh.live(t).misses - 2.079545790025997) < 1e-9);
  const uiApp = ui();
  uiApp.click('dispatch');
  uiApp.click('streamAction');
  uiApp.drain();
  assert.match(uiApp.node('liveOutput').html, /101.72/);
});

test('overlap on a single endpoint changes the physical timing comparison', () => {
  const R = require('../web/memory');
  const windows = [
    [-130, 0],
    [0, 1],
    [1, 2],
    [0, 0],
  ];
  const v = R.overlap(windows);
  assert.equal(v.count, 3);
  assert.equal(v.time, 0);
  assert.throws(() => R.overlap([[1, true]]));
  assert.throws(() => R.overlap([]));
  const h = ui();
  h.click('study', { id: 'links' });
  h.click('winAccess');
  assert.match(h.node('winRead').html, /1<small> of 8 calls/);
  const slider = h.node('winSpan');
  slider.value = '129';
  slider.oninput();
  assert.match(h.node('winRead').html, /2<small> of 8 calls/);
  h.click('winFind');
  assert.equal(h.node('winSpan').value, '130');
  assert.match(h.node('winRead').html, /3<small> of 8 calls/);
  h.click('winSpacing');
  assert.match(h.node('winRead').html, /12<small> of 12 calls/);
  h.click('winFind');
  assert.match(h.node('winRead').html, /386.38 m/);
  assert.match(h.node('winRead').html, /1<small> of 12 calls/);
  h.click('winReset');
  assert.match(h.node('winRead').html, /12<small> of 12 calls/);
  h.click('fixedClock');
  assert.match(h.node('scheduleRead').html, /1 deadline/);
});
