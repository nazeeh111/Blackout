'use strict';
const $ = (id) => document.getElementById(id);
const svg = (body, w = 20) =>
  '<svg width="' +
  w +
  '" height="' +
  w +
  '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">' +
  body +
  '</svg>';
const paths = {
  play: '<path d="M3 14L21 3l-7 18-3-7-8 0zM11 14L21 3"/>',
  forge: '<path d="M15 5l4 4M4 16L17 3q1-1 2 0l2 2q1 1 0 2L8 20l-5 1zM13 20h8"/>',
  lab: '<path d="M9 3h6M10 3v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8"/><circle cx="12" cy="17.5" r=".6"/>',
  dispatch:
    '<rect x="3" y="3" width="6" height="6" rx="1.3"/><rect x="15" y="15" width="6" height="6" rx="1.3"/><path d="M9 6h6q3 0 3 3v6M15 18H9q-3 0-3-3v-2"/>',
  help: '<circle cx="12" cy="12" r="9.3"/><path d="M9 9a3 3 0 1 1 4.4 2.7Q12 12.5 12 14m0 3h.01"/>',
  settings:
    '<path d="M4 8h5m4 0h7M4 16h10m4 0h2"/><circle cx="11" cy="8" r="2"/><circle cx="16" cy="16" r="2"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  down: '<path d="M6.5 9.5L12 15l5.5-5.5"/>',
  go: '<path d="M7 4l13 8-13 8z" fill="currentColor" stroke="none"/>',
  back: '<path d="M19 12H5m6-6-6 6 6 6"/>',
  close: '<path d="M6 6l12 12M6 18L18 6"/>',
  again: '<path d="M4 11A8 8 0 1 1 6 18M4 4v7h6"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  pair: '<ellipse cx="8" cy="12" rx="6.2" ry="6.2" stroke="#8fe7ff"/><ellipse cx="16" cy="12" rx="6.2" ry="6.2" stroke="#ff9966"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  moon: '<path d="M19.8 14A8 8 0 0 1 10 4.2 8.2 8.2 0 1 0 19.8 14Z"/>',
  star: '<path d="m12 2 3 7 7 1-5 5 1 7-6-4-6 4 1-7-5-5 7-1z"/>',
  up: '<path d="M12 20V4m-6 6 6-6 6 6"/>',
  low: '<path d="M12 4v16m-6-6 6 6 6-6"/>',
  check: '<path d="M4 12l5 5 11-11"/>',
  off: '<path d="M4 4l16 16M8 11a6 6 0 0 0-1.3 1.5M4 9a10 10 0 0 1 1.5-1.6M11 5a10 10 0 0 1 10 4M14.7 10a5 5 0 0 1 2.6 2.5M10 16a3 3 0 0 1 4 0"/><circle cx="12" cy="19" r=".65"/>',
  pointer: '<path d="m5 3 15 9-7 1-3 7z" fill="currentColor"/>',
  lock: '<path d="M7 10V7a5 5 0 0 1 10 0v3"/><rect x="4" y="10" width="16" height="11" rx="2"/>',
  route:
    '<circle cx="5" cy="6" r="2.5"/><circle cx="19" cy="18" r="2.5"/><path d="M8 6h7a3 3 0 1 1 0 6H9a3 3 0 1 0 0 6h7"/>',
};
const icon = (key, w) => svg(paths[key], w);
const pct = (v, k = 2) => (v * 100).toFixed(k) + '%';
const num = (v, k = 0) => v.toLocaleString('en-US', { maximumFractionDigits: k });
const signed = (v, k = 2) => (v > 0 ? '+' : '') + v.toFixed(k);
const esc = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch],
  );
const btn = (act, label, glyph, cls = 'secondary', extra = '') =>
  '<button class="' +
  cls +
  '" data-act="' +
  act +
  '" ' +
  extra +
  '>' +
  label +
  (glyph ? icon(glyph) : '') +
  '</button>';
const cues = ['sun', 'moon', 'star'],
  names = ['Nova', 'Sol'];
const cue = (i, width = 21) =>
  i < 3 ? icon(cues[i], width) : '<span class="digit">' + (i + 1) + '</span>';
const cname = (i) => cues[i] || 'signal ' + (i + 1);
const swatch = (i) => (i ? '#ff9c6d' : '#90e5ff');
const pad = (i) => String(i).padStart(2, '0');
function storeLocal(key, value) {
  try {
    const k = 'blackout.1.' + key,
      v = JSON.stringify(value);
    if (window.savedGame && window.webkit?.messageHandlers?.preference) {
      window.savedGame[k] = v;
      window.webkit.messageHandlers.preference.postMessage({ key: k, value: v });
    } else localStorage.setItem(k, v);
    return true;
  } catch {
    return false;
  }
}
function readLocal(key, backup) {
  try {
    const x = window.savedGame
      ? (window.savedGame['blackout.1.' + key] ?? null)
      : localStorage.getItem('blackout.1.' + key);
    return x === null ? backup : JSON.parse(x);
  } catch {
    return backup;
  }
}
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
let motion = readLocal('motion', !reducedMotion),
  palette = readLocal('palette', true);
let progressLog = readLocal('completed', []);
if (!Array.isArray(progressLog)) progressLog = [];
const nav = { play: 'Flight', forge: 'Workshop', lab: 'Lab', dispatch: 'Dispatch' };
$('nav').innerHTML = Object.entries(nav)
  .map(([k, v]) => '<button data-act="' + k + '">' + icon(k, 18) + '<span>' + v + '</span></button>')
  .join('');
for (const k of ['help', 'settings'])
  document.querySelector('[data-act="' + k + '"]').innerHTML = icon(k, 22);
let toastId;
function toast(msg) {
  clearTimeout(toastId);
  $('toast').textContent = msg;
  $('toast').hidden = false;
  toastId = setTimeout(() => ($('toast').hidden = true), 3400);
}
function modal(title, body, klass = '') {
  const d = $('dialog');
  d.className = klass;
  d.innerHTML =
    '<div class="dialogTop"><h2 id="dialogTitle">' +
    title +
    '</h2>' +
    btn('close', '', 'close', 'icononly', 'aria-label="Close"') +
    '</div>' +
    body;
  d.setAttribute('aria-labelledby', 'dialogTitle');
  if (!d.open) d.showModal();
  d.scrollTop = 0;
}
function download(name, obj) {
  const text = typeof obj === 'string' ? obj : Flight.serialize(obj) + '\n';
  if (window.webkit?.messageHandlers?.saveArtifact) {
    window.webkit.messageHandlers.saveArtifact.postMessage({ name, text });
    return;
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(
    new Blob([text], { type: name.endsWith('.csv') ? 'text/csv' : 'application/json' }),
  );
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1500);
}
const missions = [
  {
    name: 'First light',
    m: [
      [1, 1],
      [1, -1],
    ],
    note: 'Fire the same way, unless both pilots see a moon. Then fire in opposite directions.',
    tone: '',
  },
  {
    name: 'The long night',
    m: [
      [1, 1, 0],
      [0, 1, 1],
      [-1, 0, 1],
    ],
    note: 'Six crossings form a loop. Only star–sun needs opposite burns. Can you save five?',
    tone: 'cirrus',
  },
  {
    name: 'The quiet route',
    m: Records.cold.matrix,
    note: 'Bright routes carry more flights. Protect the heavy crossings. A pair may be worthless here.',
    tone: 'halo',
  },
  {
    name: 'Polarity',
    m: Records.hot.matrix,
    note: 'Only the sun–sun crossing is reversed. Can you keep 48 flights safe? Watch how the pair changes.',
    tone: 'halo',
  },
  {
    name: 'Fading signal',
    m: [
      [1, 1],
      [1, -1],
    ],
    note: 'The link has lost contrast. Find the noise level where it is better to leave the pair unused.',
    tone: 'cirrus',
    noise: true,
  },
];
let mission = missions[0],
  current = 0,
  mode = 'play',
  phase = 'link',
  plans,
  cert;
let drift = 1,
  live = null,
  samples = null,
  nextTimer,
  epoch = 0,
  activeEdge = null,
  run = readLocal('run', 1017);
if (!Number.isSafeInteger(run)) run = 1017;
function prepare(index, custom) {
  clearTimeout(nextTimer);
  epoch++;
  current = index;
  const source = custom || missions[index];
  mission = { ...source, m: source.m.map((row) => row.slice()) };
  Stage.state.twisted = mission.m[1]?.[1] < 0;
  Stage.state.bend = 0;
  cert = Flight.certify(mission.m);
  plans = [mission.m.map(() => 1), mission.m[0].map(() => 1)];
  if (current === 1) plans[0][1] = -1;
  if (current === 2 || current === 3) plans[1][2] = -1;
  drift = mission.noise ? 0.62 : 1;
  samples = null;
  live = null;
  phase = 'link';
  activeEdge = null;
}
function go(where) {
  if (!nav[where]) return;
  if (phase === 'flight' || phase === 'stream') {
    clearTimeout(nextTimer);
    epoch++;
    phase = phase === 'flight' ? 'plan' : 'quantum';
    live = null;
  }
  $('dialog').close();
  mode = where;
  $('game').hidden = where !== 'play';
  $('pane').hidden = where === 'play';
  document.body.dataset.mode = where;
  for (const b of $('nav').children) {
    if (b.dataset.act === where) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  }
  document.title = 'Blackout · ' + (where === 'play' ? mission.name : nav[where]);
  if (where === 'play') renderGame();
  else window.Research.view(where);
  window.scrollTo(0, 0);
}
function help() {
  modal(
    'Flight manual',
    '<div class="manual"><p>Nova and Sol need to cross the rift. They can plan together, but the eclipse cuts their radio before either sees a signal.</p>' +
      '<h3>01 &nbsp; Draw a bridge</h3><p>Drag the blue beacon to the orange one, or press Connect. In First light, arc upward for a straight crossing or pull level for a twist. The double-moon control changes it afterward. The line shows a crossing, never a message between pilots.</p>' +
      '<h3>02 &nbsp; Write two flight manuals</h3><p>Pick an up or down burn for each possible signal. A solid crossing needs matching burns. A twist needs opposite burns. Each pilot sees just their own signal. The numbers on routes are traffic weights.</p>' +
      '<h3>03 &nbsp; Fly every route</h3><p>Each route gets one demonstration. Your score weights it by traffic. Plans and shared random seeds are fixed before the signals arrive.</p>' +
      '<h3>04 &nbsp; Challenge the limit</h3><p>Try a fresh entangled pair per simulated attempt. The pilots still cannot talk. They each choose a local measurement, then use its random outcome to steer. Judge the expected score, not one lucky flight.</p>' +
      '<p class="muted">Tab and Enter operate controls. Arrow keys adjust sliders. Escape closes a panel. Settings can turn off motion. Data stays on this device.</p></div>' +
      btn('close', 'Got it', 'check', 'primary'),
  );
}
function settings() {
  modal(
    'Settings',
    '<div class="settings">' +
      '<label>Flight animation<input id="motion" type="checkbox" ' +
      (motion ? 'checked' : '') +
      '></label>' +
      '<label>Sector color shifts<input id="palette" type="checkbox" ' +
      (palette ? 'checked' : '') +
      '></label></div>' +
      '<p>Your cleared missions and workshop stay on this device when local storage is available.</p>' +
      '<p class="muted">BLACKOUT 1.0 · CPU simulation · Offline<br>Space Grotesk and IBM Plex Mono, SIL OFL.</p>' +
      '<div class="actions">' +
      btn('close', 'Done', 'check', 'primary') +
      btn('credits', 'Credits', null, 'secondary') +
      '</div>',
  );
  for (const k of ['motion', 'palette'])
    $(k).onchange = (e) => {
      if (k === 'motion') motion = e.target.checked;
      else palette = e.target.checked;
      storeLocal(k, e.target.checked);
      if (mode === 'play') {
        if (phase === 'night') night();
        else Stage.reset(phase, palette ? mission.tone : '', motion);
      }
    };
}
function twist() {
  if (current !== 0 || phase !== 'plan') return;
  mission.m[1][1] *= -1;
  Stage.state.twisted = mission.m[1][1] < 0;
  mission.note = Stage.state.twisted
    ? missions[0].note
    : 'No twist. All four crossings ask for matching burns. How much can one turn change?';
  cert = Flight.certify(mission.m);
  renderGame();
  $('twist').focus({ preventScroll: true });
}
function chooseMission() {
  modal(
    'Flight log',
    '<p>Fly any mission. A check marks a classical plan that reached the limit and completed its pair trial.</p><div class="missionList">' +
      missions
        .map(
          (m, i) =>
            '<button data-act="select" data-i="' +
            i +
            '"><span class="mono">' +
            pad(i + 1) +
            '</span><strong>' +
            m.name +
            '</strong><small>' +
            Flight.edges(m.m).length +
            ' routes</small>' +
            (progressLog.includes(i) ? icon('check') : icon('arrow')) +
            '</button>',
        )
        .join('') +
      '</div>' +
      '<div class="actions">' +
      btn('forecast', 'The last pair', 'pair', 'primary') +
      btn('dawnLab', 'False dawn', 'route') +
      btn('nightToday', 'Daily shift', 'star') +
      btn('forge', 'Build your own', 'forge') +
      '</div>',
  );
}
let selectors = Records.contrarian.ideal.frequency_times.map((r) => r.slice()),
  testedTimes = false;
function forecast(reset = false) {
  clearTimeout(nextTimer);
  epoch++;
  if (reset) {
    selectors = Records.contrarian.ideal.frequency_times.map((r) => r.slice());
    testedTimes = false;
  }
  $('dialog').close();
  mode = 'play';
  phase = 'forecast';
  $('game').dataset.phase = 'forecast';
  $('actors').innerHTML = [0, 1]
    .map((i) => '<div class="label ' + (i ? 'sol' : 'nova') + '"><span></span>' + names[i] + '</div>')
    .join('');
  $('hud').innerHTML =
    btn('missions', 'The last pair', 'down', 'missionPick') +
    '<div class="resources"><span>' +
    icon('pair', 22) +
    ' One pair · Two burns</span></div>';
  $('feedback').innerHTML = '<span class="flightStatus">Target 94%</span>';
  const info = Records.contrarian.ideal;
  const q = Flight.timingScore(info.matrix, ...selectors);
  const controls = selectors
    .map(
      (row, k) =>
        '<div class="forecastPilot"><h3 class="' +
        (k ? 'warm' : 'cool') +
        '">' +
        names[k] +
        '</h3>' +
        row
          .map(
            (v, i) =>
              '<button class="timePick" data-act="clock" data-s="' +
              k +
              '" data-i="' +
              i +
              '" aria-label="' +
              names[k] +
              ' ' +
              cname(i) +
              ', spend ' +
              (v ? 'later' : 'now') +
              '">' +
              cue(i, 19) +
              '<span>60% ' +
              (info.frequency_times[k][i] ? 'late' : 'early') +
              '</span><b>' +
              (v ? 'Later' : 'Now') +
              '</b></button>',
          )
          .join('') +
        '</div>',
    )
    .join('');
  $('deck').innerHTML =
    '<div class="timingGame"><div><div class="kicker"><b></b>Bonus flight</div><h2>' +
    (testedTimes ? (q > 0.94 ? 'You cracked it.' : pct(q) + ' covered.') : 'The last pair.') +
    '</h2><p>' +
    (testedTimes
      ? q > 0.94
        ? 'The rare burns are the only ones that need a pair. Your score is ' + pct(q) + '.'
        : 'The more frequent burn may be easy without a pair. Best classical score is 90%.'
      : 'Choose when to spend each half. The forecast tells you which burn is more likely to count. Tap a signal to change timing.') +
    '</p>' +
    btn('forecastHelp', 'Flight rules', 'help', 'link') +
    '</div>' +
    controls +
    '<div class="actions column">' +
    (testedTimes && q > 0.94
      ? btn('dawnLab', 'False dawn', 'route', 'primary')
      : btn('runTimes', 'Test timing', 'go', 'primary')) +
    btn(
      testedTimes ? (q > 0.94 ? 'timingLab' : 'copyTimes') : 'missions',
      testedTimes ? (q > 0.94 ? 'See the proof' : 'Try AI plan') : 'Flight log',
      testedTimes ? (q > 0.94 ? 'lab' : 'pair') : 'back',
      'subtle',
    ) +
    '</div></div>';
  Stage.state.flight = null;
  Stage.state.twisted = false;
  Stage.reset('forecast', palette ? 'cirrus' : '', motion);
}
function scoreText() {
  const c = cert.c;
  return '<strong>' + c.won + ' / ' + c.total + '</strong> weighted flights';
}
function why() {
  const c = cert.c;
  modal(
    'Why can’t they do better?',
    ((current === 0 && mission.m[1][1] < 0) || mission.noise
      ? '<p>Three crossings say “match.” Sun–sun, sun–moon and moon–sun force all four instructions to agree. The moon–moon crossing says “split.” Change any instruction and the break moves to another crossing.</p>'
      : '<p>Every pilot must commit one instruction per signal. We scored every possible plan, including the best response to each plan on the other side.</p>') +
      '<div class="callout"><strong>' +
      num(c.strategies) +
      ' possible plans</strong><br>The best covers ' +
      scoreText() +
      ' (' +
      pct(c.won / c.total) +
      ').</div>' +
      '<p>Sharing a coin before launch would let them pick a different plan on each run. An average of those plans can never exceed the best one.</p>' +
      '<p>A pair lets each pilot choose how to measure a local qubit. Each burn is individually unpredictable. How often they match depends on both choices. Neither pilot can use this to send the other a message.</p>' +
      '<div class="actions">' +
      btn('close', 'Back to flight', 'back') +
      btn('inspect', 'Inspect world', 'lab', 'primary') +
      '</div>',
  );
}
function pilotPlan(side) {
  return (
    '<section class="pilotPlan ' +
    (side ? 'warm' : 'cool') +
    '"><div class="pilotHead"><i></i>' +
    names[side] +
    '<small>Choose burn</small></div><div class="toggleRow">' +
    plans[side]
      .map(
        (v, i) =>
          '<button class="burn" data-act="burn" data-s="' +
          side +
          '" data-i="' +
          i +
          '" title="' +
          names[side] +
          ' sees ' +
          cname(i) +
          '" aria-label="' +
          names[side] +
          ', ' +
          cname(i) +
          ' signal, burn ' +
          (v === 1 ? 'up' : 'down') +
          '. Press to reverse.">' +
          cue(i) +
          icon(v === 1 ? 'up' : 'low') +
          '</button>',
      )
      .join('') +
    '</div></section>'
  );
}
function routeTable(show = true) {
  return (
    '<div class="routes">' +
    Flight.edges(mission.m)
      .map(([i, j, w], k) => {
        const on = show && (!live || k < live.seen),
          ok = plans[0][i] * plans[1][j] * w > 0;
        const mark = on ? (ok ? 'yes' : 'no') : '';
        return (
          '<button class="route ' +
          mark +
          ' ' +
          (activeEdge === k ? 'now' : '') +
          '" data-act="route" data-i="' +
          k +
          '" aria-label="' +
          cname(i) +
          ' and ' +
          cname(j) +
          ', weight ' +
          Math.abs(w) +
          ', ' +
          (w > 0 ? 'match' : 'split') +
          (on ? ', ' + (ok ? 'safe' : 'failed') : '') +
          '">' +
          '<span class="routeSky">' +
          cue(i, 16) +
          cue(j, 16) +
          '</span><span>' +
          (w > 0 ? 'Match' : 'Split') +
          (Math.abs(w) > 1 ? ' ×' + Math.abs(w) : '') +
          '</span>' +
          (on ? icon(ok ? 'check' : 'close', 15) : '') +
          '</button>'
        );
      })
      .join('') +
    '</div>'
  );
}
function routeDetail(k) {
  const [i, j, w] = Flight.edges(mission.m)[k];
  const a = plans[0][i],
    b = plans[1][j];
  const ok = a * b * w > 0;
  const m = cert.optim;
  const rate = (1 + drift * Math.sign(w) * Math.cos(m.left[i] - m.right[j])) / 2;
  modal(
    'Crossing ' + pad(k + 1),
    '<p>Nova sees ' +
      cname(i) +
      ' and burns ' +
      (a > 0 ? 'up' : 'down') +
      '. Sol sees ' +
      cname(j) +
      ' and burns ' +
      (b > 0 ? 'up' : 'down') +
      '.</p>' +
      '<div class="callout">' +
      (w > 0 ? 'This crossing needs matching burns.' : 'This crossing needs opposite burns.') +
      ' Your plan <b>' +
      (ok ? 'succeeds' : 'fails') +
      '</b> here. It carries ' +
      Math.abs(w) +
      ' of ' +
      cert.c.total +
      ' flights by weight.</div>' +
      '<p>With a pair, the simulated agents succeed here ' +
      pct(rate) +
      ' of the time in expectation. Each local burn is still a 50–50 draw.</p>' +
      btn('close', 'Return', 'back'),
  );
}
function playFlight() {
  if (mode !== 'play' || phase !== 'plan') return;
  phase = 'flight';
  live = { seen: 0 };
  const e = Flight.edges(mission.m),
    id = ++epoch;
  const tick = () => {
    if (id !== epoch) return;
    if (live.seen === e.length) {
      phase = 'review';
      activeEdge = null;
      live = null;
      renderGame();
      return;
    }
    const k = live.seen++;
    activeEdge = k;
    const [i, j, w] = e[k];
    const a = plans[0][i],
      b = plans[1][j];
    const pace = motion ? Math.min(1000, Math.max(190, 4400 / e.length)) : 70;
    Stage.fly(a, b, w * a * b > 0, pace * 0.93);
    renderGame();
    nextTimer = setTimeout(tick, pace);
  };
  tick();
}
function flyPair() {
  if (mode !== 'play') return;
  run = (run + 1) >>> 0;
  storeLocal('run', run);
  samples = Flight.simulate(mission.m, cert.optim, 4096, drift, run);
  phase = 'stream';
  let k = 0;
  const id = ++epoch;
  const tick = () => {
    if (id !== epoch) return;
    if (k === 5 || !motion) {
      live = null;
      phase = 'quantum';
      if (
        Flight.score(mission.m, ...plans) === cert.c.won &&
        current >= 0 &&
        (current !== 0 || mission.m[1][1] < 0) &&
        !progressLog.includes(current)
      ) {
        progressLog.push(current);
        storeLocal('completed', progressLog);
      }
      renderGame();
      return;
    }
    live = samples.samples[k++];
    Stage.fly(live.x, live.y, live.ok, 520);
    renderGame();
    nextTimer = setTimeout(tick, 560);
  };
  tick();
}
function dialogPlan() {
  modal(
    'Crossing rules',
    '<p>' +
      mission.note +
      ' Each row is a possible signal pair. Select a crossing to inspect the outcome under your current instructions.</p>' +
      routeTable(phase !== 'plan') +
      '<p>You can revise both manuals before the next launch. Each pilot gets one input only.</p>' +
      btn('close', 'Return', 'back'),
  );
}
function burnLabels() {
  if (phase === 'flight' || phase === 'stream') {
    const [i, j] = phase === 'flight' ? Flight.edges(mission.m)[activeEdge] : [live.i, live.j];
    return [i, j]
      .map(
        (q, s) =>
          '<div class="label signal ' +
          (s ? 'sol' : 'nova') +
          '">' +
          cue(q, 18) +
          ' ' +
          names[s] +
          ' ' +
          icon((phase === 'flight' ? plans[s][q] : s ? live.y : live.x) > 0 ? 'up' : 'low', 17) +
          '</div>',
      )
      .join('');
  }
  return [0, 1]
    .map((i) => '<div class="label ' + (i ? 'sol' : 'nova') + '"><span></span>' + names[i] + '</div>')
    .join('');
}
function renderGame() {
  if (phase === 'night') return night();
  if (phase === 'forecast') return forecast(false);
  const c = cert.c,
    total = c.total,
    cap = c.won / total;
  const won = Flight.score(mission.m, ...plans),
    best = won === c.won;
  const first = phase === 'link',
    ready = phase === 'plan',
    busy = ['stream', 'flight'].includes(phase);
  const expected = Flight.expected(mission.m, cert.optim.left, cert.optim.right, drift);
  const title = current === -1 ? 'Custom flight' : 'Mission ' + pad(current + 1);
  const prefix = '<div class="kicker"><b></b>' + title + '<em>/</em>' + mission.name + '</div>';
  $('game').dataset.phase = phase;
  $('hud').innerHTML =
    '<button class="missionPick" data-act="missions" aria-label="Choose mission, ' +
    mission.name +
    '">' +
    icon('route', 17) +
    '<span>' +
    mission.name +
    '</span>' +
    icon('down', 16) +
    '</button>' +
    '<div class="resources"><span>' +
    icon('off', 18) +
    '<span>Comms off</span></span><i></i><span>' +
    icon('pair', 23) +
    (phase === 'quantum' ? '1 pair / flight' : '1 pair') +
    '</span></div>';
  $('actors').innerHTML =
    burnLabels() +
    (first
      ? '<button id="grip" class="handle" aria-label="Connect Nova to Sol" data-act="connect"></button><div class="handle end"></div>' +
        '<button id="dragHelp" data-act="connect">' +
        icon('pointer', 15) +
        ' Drag to connect</button>'
      : current === 0 && ready
        ? '<button id="twist" data-act="twist">' +
          cue(1, 15) +
          cue(1, 15) +
          ' ' +
          (Stage.state.twisted ? 'Split' : 'Match') +
          ' ' +
          icon('again', 15) +
          '</button>'
        : '');
  const deck = $('deck');
  if (first) {
    deck.innerHTML =
      '<div class="opening"><div>' +
      prefix +
      '<h1>' +
      (current === 0 ? 'Bridge the gap.' : mission.name + '.') +
      '</h1><p>' +
      (current === 0 ? 'Two pilots. No radio. Draw a bridge between their beacons.' : mission.note) +
      '</p></div><div class="actions">' +
      btn('night', 'Night shift', 'star', 'subtle') +
      btn('connect', 'Connect beacons', 'arrow', 'primary') +
      '</div></div>';
    attachDrag();
  } else if (ready) {
    deck.innerHTML =
      '<div class="plan">' +
      '<div class="planText">' +
      prefix +
      '<h2>Plan the burns</h2><p>' +
      mission.note +
      '</p><button class="link" data-act="rules">See all crossings ' +
      icon('arrow', 14) +
      '</button></div>' +
      pilotPlan(0) +
      pilotPlan(1) +
      '<div class="actions">' +
      btn('fly', 'Fly plan', 'go', 'primary') +
      '</div></div>';
  } else if (phase === 'flight' || phase === 'review') {
    let heading = busy
      ? 'In flight…'
      : best
        ? c.won === total
          ? 'Every crossing holds.'
          : 'At the classical limit.'
        : 'A stronger plan exists.';
    const phrase = busy
      ? 'Showing one flight per crossing.'
      : best
        ? c.won === total
          ? 'Your plan covers every route. Entanglement cannot improve it.'
          : 'Even the best shared plan loses ' + (total - c.won) + ' of ' + total + ' by weight.'
        : 'Your plan covers ' +
          won +
          ' / ' +
          total +
          '. Try for ' +
          c.won +
          ' or challenge the agents.';
    deck.innerHTML =
      '<div class="review"><div>' +
      prefix +
      '<h2>' +
      heading +
      '</h2><p>' +
      phrase +
      '</p>' +
      (!busy
        ? '<button class="link" data-act="why">Why ' +
          pct(cap, 2) +
          '? ' +
          icon('arrow', 14) +
          '</button>'
        : '') +
      '</div>' +
      routeTable() +
      '<div class="actions column">' +
      (busy
        ? btn('skip', 'Skip', 'arrow')
        : btn('pair', 'Fly with pair', 'pair', 'primary') + btn('plan', 'Replan', 'again', 'subtle')) +
      '</div></div>';
  } else {
    const gain = (expected - cap) * 100;
    const tiny = cert.advantage && drift === 1 && Math.abs(gain) < 0.005;
    const heading = busy
      ? 'Testing the pair…'
      : tiny
        ? 'A sliver of advantage.'
        : gain > 1e-7
          ? 'Beyond the limit.'
          : gain < -1e-7
            ? 'Save the pair.'
            : 'A perfect tie.';
    deck.innerHTML =
      '<div class="review result"><div>' +
      prefix +
      '<h2>' +
      heading +
      '</h2><p>' +
      (busy
        ? 'Previewing five of 4,096 simulated attempts.'
        : tiny
          ? 'The exact gain is less than 0.005 points. Check the proof in the workshop.'
          : Math.abs(gain) < 1e-7
            ? 'This pair strategy ties the classical score at this contrast.'
            : (gain > 0 ? 'A fresh pair adds ' : 'Noise costs the pair ') +
              Math.abs(gain).toFixed(2) +
              ' points against the best local plan.') +
      '</p>' +
      (!busy
        ? '<button class="link" data-act="inspect">Inspect in the lab ' +
          icon('arrow', 14) +
          '</button>'
        : '') +
      '</div>' +
      '<div class="scores"><div><span>Your plan</span><b>' +
      pct(won / total, 1) +
      '</b></div><div><span>Classical limit</span><b>' +
      pct(cap, 1) +
      '</b></div><div class="lit"><span>Pair average</span><b>' +
      pct(expected, 2) +
      '</b></div>' +
      '<p>' +
      (busy
        ? 'Running the Born sampler…'
        : 'Sampled ' +
          num(samples.wins) +
          ' / 4,096 wins · ' +
          pct(samples.wins / 4096, 2) +
          ' · CPU') +
      '</p>' +
      (mission.noise && !busy
        ? '<label>Contrast ' +
          pct(drift, 0) +
          '<input type="range" id="noise" min="0" max="100" value="' +
          Math.round(drift * 100) +
          '"></label>'
        : '') +
      '</div>' +
      '<div class="actions column">' +
      (busy
        ? btn('skip', 'Skip', 'arrow')
        : btn(
            'next',
            current < 0
              ? 'Workshop'
              : current === 0 && mission.m[1][1] > 0
                ? 'Twist the bridge'
                : current === missions.length - 1
                  ? 'Bonus flight'
                  : 'Next mission',
            'arrow',
            'primary',
          ) + btn('plan', 'Replan', 'again', 'subtle')) +
      '</div></div>';
    if ($('noise'))
      $('noise').onchange = (e) => {
        drift = +e.target.value / 100;
        flyPair();
      };
  }
  $('feedback').innerHTML = busy
    ? '<span class="flightStatus">' +
      (phase === 'stream'
        ? 'Pair simulation'
        : 'Crossing ' + pad(activeEdge + 1) + ' / ' + pad(Flight.edges(mission.m).length)) +
      '</span>'
    : '';
  Stage.reset(phase, palette ? mission.tone : '', motion);
}
function attachDrag() {
  const grip = $('grip');
  let start = null,
    moved = false;
  grip.onpointerdown = (e) => {
    start = e.clientX;
    moved = false;
    grip.setPointerCapture(e.pointerId);
    Stage.state.drag = true;
  };
  grip.onpointermove = (e) => {
    if (start === null) return;
    if (Math.abs(e.clientX - start) > 5) moved = true;
    Stage.state.progress = Stage.progress(e.clientX);
    if (Stage.state.progress > 0.18 && Stage.state.progress < 0.83) {
      const r = grip.getBoundingClientRect();
      if (r.height && Number.isFinite(e.clientY))
        Stage.state.bend = Math.max(
          -0.09,
          Math.min(0.065, (e.clientY - r.top - r.height / 2) / Math.max(1, $('sky').clientWidth)),
        );
    }
  };
  grip.onpointerup = (e) => {
    start = null;
    Stage.state.drag = false;
    if (Stage.progress(e.clientX) > 0.84) {
      phase = 'plan';
      if (current === 0 && Stage.state.bend < -0.042) twist();
      else renderGame();
    } else if (moved) {
      Stage.state.progress = 0;
      Stage.size();
      toast('Keep dragging to the orange beacon.');
    }
  };
  grip.onpointercancel = () => {
    start = null;
    Stage.state.progress = 0;
    Stage.state.drag = false;
  };
  grip.onclick = (e) => {
    if (e.detail && moved) {
      e.preventDefault();
      e.stopPropagation();
      moved = false;
    }
  };
}
const handlers = {
  credits: () =>
    modal(
      'Credits and licenses',
      '<p>Original environment art generated with OpenAI ImageGen. All characters, instruments and interactive graphics are drawn in code. Space Grotesk and IBM Plex Mono are licensed under the SIL OFL.</p><pre>' +
        esc(
          $('attributions')?.textContent ||
            'See NOTICE.md, LICENSE, web/fonts and data/README.md in the source distribution.',
        ) +
        '</pre>',
    ),
  close: () => $('dialog').close(),
  help,
  settings,
  missions: chooseMission,
  why,
  rules: dialogPlan,
  twist,
  forecast: () => forecast(true),
  runTimes: () => {
    testedTimes = true;
    forecast();
  },
  copyTimes: () => {
    selectors = Records.contrarian.ideal.learned.times.map((r) => r.slice());
    testedTimes = true;
    forecast();
  },
  clock: (b) => {
    const { s, i } = b.dataset;
    selectors[s][i] ^= 1;
    testedTimes = false;
    forecast();
    document
      .querySelector('.timePick[data-s="' + s + '"][data-i="' + i + '"]')
      .focus({ preventScroll: true });
  },
  forecastHelp: () =>
    modal(
      'What matters in the storm?',
      '<p>Each pilot sees a local signal and chooses whether to measure now or wait for a second cue. They still send both burns. A hidden detector scores one from each wing.</p>' +
        '<p>For each signal, the forecast shows the more likely scoring beat. The simulator tunes the angles and fixed instructions for your schedule on the known world. Your score is an expectation. A single flight never tells the whole story.</p>' +
        '<p>You have one shared pair. Each pilot measures once and follows a fixed instruction on the other beat. The learning agent had to fit its own policy from 6,000 examples.</p>' +
        btn('close', 'Back to the storm', 'back', 'primary'),
    ),
  select: (b) => {
    prepare(+b.dataset.i);
    go('play');
  },
  connect: () => {
    if (phase === 'link') {
      phase = 'plan';
      renderGame();
    }
  },
  burn: (b) => {
    if (phase === 'plan') {
      const { s, i } = b.dataset;
      plans[s][i] *= -1;
      renderGame();
      document
        .querySelector('.burn[data-s="' + s + '"][data-i="' + i + '"]')
        .focus({ preventScroll: true });
    }
  },
  route: (b) => routeDetail(+b.dataset.i),
  fly: playFlight,
  pair: flyPair,
  plan: () => {
    phase = 'plan';
    live = null;
    renderGame();
  },
  skip: () => {
    clearTimeout(nextTimer);
    epoch++;
    if (phase === 'stream') {
      if (
        Flight.score(mission.m, ...plans) === cert.c.won &&
        current >= 0 &&
        (current !== 0 || mission.m[1][1] < 0) &&
        !progressLog.includes(current)
      ) {
        progressLog.push(current);
        storeLocal('completed', progressLog);
      }
      phase = 'quantum';
    } else phase = 'review';
    activeEdge = null;
    live = null;
    Stage.state.flight = null;
    renderGame();
  },
  inspect: () => {
    window.Research.openMission(mission.m, mission.name);
  },
  next: () => {
    if (current < 0) return go('forge');
    if (current === 0 && mission.m[1][1] > 0) {
      phase = 'plan';
      return twist();
    }
    if (current === missions.length - 1) return forecast(true);
    prepare(current + 1);
    go('play');
  },
};
// Each daily route is reproducible. The agent table never receives the deck seed.
let shift = null;
const dateKey = () => {
  const date = new Date();
  return date.getUTCFullYear() * 10000 + 100 * (date.getUTCMonth() + 1) + date.getUTCDate();
};
function newShift(code) {
  const r = Records.expedition;
  return {
    code,
    rng: Flight.seed((code ^ 0x63aca13d) >>> 0),
    t: 0,
    s: 0,
    stock: r.stock,
    agentStock: r.stock,
    score: 0,
    rival: 0,
    base: 0,
    history: [],
    last: null,
  };
}
function night(reset = false, code = dateKey()) {
  if (!shift || reset) shift = newShift(code);
  clearTimeout(nextTimer);
  epoch++;
  phase = 'night';
  mode = 'play';
  $('dialog').close();
  const d = Records.expedition,
    h = shift,
    done = h.t === d.steps,
    card = d.routes[h.s];
  $('game').dataset.phase = 'night';
  $('hud').innerHTML =
    btn('missions', 'Night shift', 'down', 'missionPick') +
    '<div class="resources"><span>' +
    icon('pair', 23) +
    h.stock +
    ' / ' +
    d.stock +
    ' pairs</span></div>';
  $('actors').innerHTML = burnLabels();
  $('feedback').innerHTML =
    '<div class="nightTrail" aria-label="Flight history">' +
    Array.from(
      { length: d.steps },
      (_, i) =>
        '<span class="' +
        (i === h.t ? 'current' : '') +
        '" title="' +
        (i < h.t
          ? 'Flight ' + (i + 1) + ' · ' + (h.history[i].use ? 'Spent' : 'Saved')
          : 'Flight ' + (i + 1)) +
        '">' +
        (i < h.t ? icon(h.history[i].use ? 'pair' : 'check', 17) : i + 1) +
        '</span>',
    ).join('') +
    '</div>';
  Stage.state.bend = 0;
  Stage.state.twisted = false;
  Stage.reset('night', palette ? ['', 'halo', 'cirrus', 'cirrus', ''][h.s] : '', motion);
  if (done) {
    const diff = h.score - h.rival;
    const previous = readLocal('best', null);
    if (
      !previous ||
      previous.code !== h.code ||
      !Number.isFinite(previous.score) ||
      h.score > previous.score
    )
      storeLocal('best', { code: h.code, score: h.score });
    $('deck').innerHTML =
      '<div class="review result"><div><div class="kicker"><b></b>Shift ' +
      h.code +
      '</div><h2>' +
      (Math.abs(diff) < 1e-7
        ? 'Level with the crew.'
        : diff > 0
          ? 'You beat the crew.'
          : 'The crew wins.') +
      '</h2><p>Expected cargo across seven crossings. ' +
      signed(h.score - h.base, 1) +
      ' over the best classical plan on this route.</p>' +
      btn('ledger', 'Read flight log', 'arrow', 'link') +
      '</div>' +
      '<div class="scores"><div><span>Classical</span><b>' +
      h.base.toFixed(1) +
      '</b></div><div><span>Trained crew</span><b>' +
      h.rival.toFixed(1) +
      '</b></div>' +
      '<div class="lit"><span>You</span><b>' +
      h.score.toFixed(1) +
      '</b></div><p>Best for this shift · ' +
      Math.max(
        h.score,
        previous?.code === h.code && Number.isFinite(previous.score) ? previous.score : 0,
      ).toFixed(1) +
      '</p></div>' +
      '<div class="actions column">' +
      btn('shiftNext', 'New route', 'arrow', 'primary') +
      btn('shiftReplay', 'Retry', 'again', 'subtle') +
      '</div></div>';
    return;
  }
  const [c, q] = d.reward[h.t][h.s];
  const visibility = card.contrast * d.decay ** h.t;
  $('deck').innerHTML =
    '<div class="review result"><div><div class="kicker"><b></b>Night shift · ' +
    (h.t + 1) +
    ' / ' +
    d.steps +
    '</div><h2>' +
    card.name +
    '</h2>' +
    '<p>' +
    (h.t === 0 ? 'Two pairs for seven crossings. Deliver more cargo than the trained crew.' : h.last) +
    '</p>' +
    btn('shiftHelp', 'Forecast and rules', 'help', 'link') +
    '</div>' +
    '<div class="scores nightScores"><div><span>Hold</span><b>' +
    c.toFixed(1) +
    '</b></div><div><span>Spend</span><b>' +
    q.toFixed(1) +
    '</b></div>' +
    '<div class="lit"><span>Gain now</span><b>' +
    signed(q - c, 1) +
    '</b></div><p>' +
    pct(visibility, 1) +
    ' contrast · ' +
    card.cargo +
    ' cargo' +
    (h.t < 6 ? ' · Evacuation next ' + card.next[4] * 10 + '%' : ' · Final crossing') +
    '</p></div>' +
    '<div class="actions column">' +
    btn('useCharge', 'Spend pair', 'pair', 'primary', h.stock ? '' : 'disabled') +
    btn('keepCharge', h.stock ? 'Hold pair' : 'Fly classical', 'arrow', 'secondary') +
    '</div></div>';
}
function stepNight(use) {
  if (phase !== 'night' || !shift || shift.t >= 7 || use > shift.stock) return;
  const h = shift,
    d = Records.expedition,
    i = h.t,
    s = h.s;
  const rival = d.policy[i][h.agentStock][s];
  const [c, q] = d.reward[i][s];
  h.base += c;
  h.score += use ? q : c;
  h.rival += rival ? q : c;
  h.stock -= use;
  h.agentStock -= rival;
  h.history.push({ leg: i + 1, sky: d.routes[s].name, state: s, use, rival, local: c, pair: q });
  h.last =
    'You ' +
    h.score.toFixed(1) +
    ' · Crew ' +
    h.rival.toFixed(1) +
    '. ' +
    (rival ? 'The crew spent a pair.' : 'The crew held.');
  h.t++;
  if (h.t < d.steps) {
    let draw = h.rng() * 10;
    h.s = d.routes[s].next.findIndex((x) => (draw -= x) < 0);
  }
  night();
  Stage.fly(1, 1, true, 420);
}
function nightInfo() {
  const v = Records.expedition,
    weather = v.routes[shift.s];
  modal(
    'Two pairs, seven crossings',
    '<p>Both teams have two stored pairs. Choose before the pilots see their private signals. The best classical plan costs no pairs. Spending one deploys the trained measurements for this sky.</p>' +
      '<p>Points are expected cargo, so one lucky draw can’t decide the race. The pairs lose 1.5% contrast each leg. Local conditions can make them worse. The next flight is unknown to both teams.</p>' +
      '<h3>Next sky</h3><table class="metrics"><tbody>' +
      v.routes
        .map(
          (r, i) =>
            '<tr><td>' +
            r.name +
            '</td><td>' +
            r.cargo +
            ' cargo</td><td>' +
            weather.next[i] * 10 +
            '%</td></tr>',
        )
        .join('') +
      '</tbody></table><p>The crew learned weather transitions from ' +
      v.training.per_state +
      ' examples per sky. Today’s first route repeats on retry. The crew never sees the seed.</p>' +
      btn('close', 'Resume', 'go', 'primary'),
  );
}
function shiftHistory() {
  const d = Records.expedition,
    v = d.values;
  modal(
    'Flight log',
    '<table class="metrics"><thead><tr><th>Sky</th><th>You</th><th>Crew</th><th>Gain</th></tr></thead><tbody>' +
      shift.history
        .map(
          (x) =>
            '<tr><td>' +
            x.sky +
            '</td><td>' +
            (x.use ? 'Spend' : 'Hold') +
            '</td><td>' +
            (x.rival ? 'Spend' : 'Hold') +
            '</td><td>' +
            signed(x.pair - x.local, 1) +
            '</td></tr>',
        )
        .join('') +
      '</tbody></table><p>Over the weather model, holding always gives ' +
      v.classical.toFixed(2) +
      '. Taking the first positive gains gives ' +
      v.greedy.toFixed(2) +
      '. The trained crew averages ' +
      v.fitted.toFixed(2) +
      '. The best reserve policy for these maneuvers averages ' +
      v.optimal.toFixed(2) +
      '.</p>' +
      '<div class="actions">' +
      btn('nightSave', 'Export log', 'download') +
      btn('close', 'Done', 'check', 'primary') +
      '</div>',
  );
}
Object.assign(handlers, {
  night: () => night(),
  nightToday: () => night(true),
  shiftNext: () => night(true, shift.code + 1),
  shiftReplay: () => night(true, shift.code),
  shiftHelp: nightInfo,
  ledger: shiftHistory,
  nightSave: () => download('blackout-shift.json', { seed: shift.code, legs: shift.history }),
  useCharge: () => stepNight(1),
  keepCharge: () => stepNight(0),
});

document.addEventListener('click', (e) => {
  const b = e.target.closest('[data-act]');
  if (!b || b.disabled) return;
  const act = b.dataset.act;
  if (Object.hasOwn(nav, act)) go(act);
  else if (Object.hasOwn(handlers, act)) handlers[act](b, e);
});
$('dialog').addEventListener('click', (e) => {
  if (e.target === $('dialog')) {
    const b = e.target.getBoundingClientRect();
    if (e.clientX < b.x || e.clientX > b.right || e.clientY < b.y || e.clientY > b.bottom)
      $('dialog').close();
  }
});
prepare(0);
go('play');
