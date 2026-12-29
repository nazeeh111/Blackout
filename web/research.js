/* Workshop and field instruments. Use only numbers and fixed UI strings in markup. */
(function () {
  'use strict';
  const out = $('pane'),
    F = Flight;
  let matrix = Records.hot.matrix.map((r) => r.slice()),
    name = 'Polarity',
    lastWorld = null,
    report = F.certify(matrix);
  let search = null,
    searchSeed = 0,
    pick = [0, 0],
    tab = 'pair',
    tuner = null,
    roll = null,
    vis = 1;
  let trace = Records.trace,
    meshReport = Records.dispatch,
    device = { ...Mesh.defaultDevice },
    allow = true;
  let loaded = 'Azure Functions · 2021';
  const menus = {
    pair: 'Pair simulator',
    switch: 'Bridge switch',
    hiddenGain: 'All signals',
    time: 'Two clocks',
    dawn: 'False dawn',
    links: 'Memory test',
    hardware: 'Hardware',
  };
  const header = (title, text, actions = '') =>
    '<header class="pageHead"><div><h1>' +
    title +
    '</h1><p>' +
    text +
    '</p></div><div class="actions">' +
    actions +
    '</div></header>';
  const card = (title, body, action = '') =>
    '<section class="module"><div class="moduleTitle"><h2>' +
    title +
    '</h2>' +
    action +
    '</div>' +
    body +
    '</section>';
  const bar = (k, v, tone, desc = '') =>
    '<div class="barRow"><div><span>' +
    k +
    '</span><b>' +
    pct(v) +
    '</b></div><div class="track"><i style="width:' +
    Math.min(100, Math.max(0, v * 100)) +
    '%;background:' +
    tone +
    '"></i></div>' +
    (desc ? '<p>' + desc + '</p>' : '') +
    '</div>';
  const input = (k, label, value, min, max, step = 1, unit = '') =>
    '<label class="inputRow">' +
    label +
    '<span><input type="number" id="' +
    k +
    '" min="' +
    min +
    '" max="' +
    max +
    '" step="' +
    step +
    '" value="' +
    value +
    '">' +
    unit +
    '</span></label>';
  const options = (values, selected) =>
    values
      .map(
        (v, i) =>
          '<option value="' +
          i +
          '" ' +
          (i === selected ? 'selected' : '') +
          '>' +
          esc(v) +
          '</option>',
      )
      .join('');
  const range = (id, label, v, min, max, step, suffix) =>
    '<label class="range"><span>' +
    label +
    '<output id="' +
    id +
    'Out">' +
    v +
    suffix +
    '</output></span><input id="' +
    id +
    '" type="range" min="' +
    min +
    '" max="' +
    max +
    '" step="' +
    step +
    '" value="' +
    v +
    '"></label>';
  function grid(m, edit, highlight = false) {
    return (
      '<table class="board ' +
      (edit ? 'editable' : '') +
      '"><thead><tr><th></th>' +
      m[0]
        .map((_, j) => '<th scope="col" aria-label="Sol ' + cname(j) + '">' + cue(j) + '</th>')
        .join('') +
      '</tr></thead><tbody>' +
      m
        .map(
          (r, i) =>
            '<tr><th scope="row" aria-label="Nova ' +
            cname(i) +
            '">' +
            cue(i) +
            '</th>' +
            r
              .map((v, j) => {
                const inner =
                  '<span>' + (v === 0 ? '·' : (v > 0 ? '+' : '−') + Math.abs(v)) + '</span>';
                const label =
                  'Nova ' +
                  cname(i) +
                  ', Sol ' +
                  cname(j) +
                  ', ' +
                  (v ? (v > 0 ? 'match ' : 'split ') + Math.abs(v) : 'no crossing');
                return (
                  '<td class="' +
                  (v === 0 ? 'absent' : v < 0 ? 'split' : 'match') +
                  (highlight && !i && !j ? ' focusCell' : '') +
                  '">' +
                  (edit
                    ? '<button data-act="cell" data-i="' +
                      i +
                      '" data-j="' +
                      j +
                      '" aria-pressed="' +
                      (pick[0] === i && pick[1] === j) +
                      '" aria-label="' +
                      label +
                      '">' +
                      inner +
                      '</button>'
                    : inner) +
                  '</td>'
                );
              })
              .join('') +
            '</tr>',
        )
        .join('') +
      '</tbody></table>'
    );
  }
  function graph(m) {
    const edges = F.edges(m),
      max = Math.max(...m.flat().map(Math.abs));
    const h = 190;
    const yy = (i, n) => (n === 1 ? h / 2 : 20 + ((h - 40) * i) / (n - 1));
    const links = edges
      .sort((x, y) => Math.abs(x[2]) - Math.abs(y[2]))
      .map(([i, j, w]) => {
        const y = yy(i, m.length),
          z = yy(j, m[0].length);
        return (
          '<path d="M45 ' +
          y +
          ' C145 ' +
          y +
          ' 205 ' +
          z +
          ' 305 ' +
          z +
          '" fill="none" stroke="' +
          (w > 0 ? '#8edaff' : '#ff955f') +
          '" stroke-opacity=".78" stroke-width="' +
          (1 + (5 * Math.abs(w)) / max) +
          '" ' +
          (w < 0 ? 'stroke-dasharray="7 5"' : '') +
          '/>'
        );
      })
      .join('');
    const points = [m, m[0]]
      .map((r, s) =>
        r
          .map((_, i) => {
            const x = s ? 305 : 45,
              y = yy(i, r.length);
            return (
              '<circle cx="' +
              x +
              '" cy="' +
              y +
              '" r="10" fill="#081327" stroke="' +
              swatch(s) +
              '" stroke-width="2"/><text x="' +
              (s ? 326 : 25) +
              '" y="' +
              (y + 4.5) +
              '" font-size="12" fill="' +
              swatch(s) +
              '" text-anchor="' +
              (s ? 'start' : 'end') +
              '">' +
              (s ? 'S' : 'N') +
              (i + 1) +
              '</text>'
            );
          })
          .join(''),
      )
      .join('');
    return (
      '<svg class="network" viewBox="0 0 350 190" role="img" aria-label="Each solid link asks for matching burns. Dashed links need opposite burns. Width shows traffic.">' +
      links +
      points +
      '</svg>'
    );
  }
  function update(m, title, remember = true) {
    const copy = F.validate(m);
    if (remember) lastWorld = { m: matrix, name };
    report = F.certify(copy);
    matrix = copy;
    name = title;
    tuner = null;
    roll = null;
    vis = 1;
    pick = [Math.min(pick[0], m.length - 1), Math.min(pick[1], m[0].length - 1)];
  }
  function setCell(value) {
    if (!Number.isInteger(value) || Math.abs(value) > 99)
      return toast('Use an integer from −99 to 99.');
    const m = matrix.map((r) => r.slice());
    m[pick[0]][pick[1]] = value;
    try {
      update(m, 'Custom crossing');
      workshop();
    } catch (e) {
      toast(e.message);
    }
  }
  function certificateButton() {
    return btn('proof', 'Save proof', 'download', 'secondary', report.witness ? '' : 'disabled');
  }
  function compare(r = report) {
    const c = r.c.won / r.c.total,
      gap = 100 * (r.lower - c);
    return (
      '<div class="compare">' +
      bar(
        'Classical limit',
        c,
        '#8fdcf6',
        num(r.c.strategies) + ' plans. Shared randomness cannot improve their best score.',
      ) +
      bar('One entangled pair', r.lower, '#ff9359', 'Physical strategy on a simulated Bell pair.') +
      '<div class="verdict"><span>' +
      (r.advantage ? 'Quantum advantage' : 'Proven tie') +
      '</span><b>' +
      (r.advantage && gap < 0.0005 ? '&lt;0.0005' : signed(gap, 3)) +
      ' pp</b></div>' +
      '<p class="small">' +
      (r.advantage
        ? 'Any quantum strategy is bounded above by ' +
          pct(Math.ceil(r.upper * 1e7) / 1e7, 5) +
          '. The proof stores exact fractions.'
        : 'No quantum device can beat this classical plan in this game.') +
      '</p></div>'
    );
  }
  function editPanel() {
    const [i, j] = pick,
      w = matrix[i][j];
    return (
      '<div class="cellEdit"><div class="signals">' +
      cue(i, 24) +
      icon('arrow', 17) +
      cue(j, 24) +
      '</div>' +
      '<div class="segments">' +
      ['Match', 'Split', 'Off']
        .map(
          (k, n) =>
            '<button data-act="kind" data-k="' +
            n +
            '" aria-pressed="' +
            ((w > 0 ? 0 : w < 0 ? 1 : 2) === n) +
            '">' +
            k +
            '</button>',
        )
        .join('') +
      '</div>' +
      '<label>Weight <input id="weight" type="number" min="1" max="99" value="' +
      (Math.abs(w) || 1) +
      '"></label></div>'
    );
  }
  function workshop() {
    const ro = matrix.length,
      co = matrix[0].length;
    const found = search
      ? '<div class="callout">Seed ' +
        searchSeed +
        ' · ' +
        search.tested +
        ' unique candidates · ' +
        search.kept +
        ' switches. The best found adds <b>' +
        ((search.hot.lower - search.cold.upper) * 100).toFixed(3) +
        ' points</b> at fixed classical score. ' +
        btn('switchLab', 'Compare both', 'arrow', 'link') +
        '</div>'
      : '';
    out.innerHTML =
      header(
        'World workshop',
        'Build a flight, change one crossing, or let the agents search for a hidden advantage.',
        btn('loadworld', 'Load', 'down') +
          btn('saveworld', 'Save world', 'download') +
          btn('launchworld', 'Fly world', 'go', 'primary'),
      ) +
      '<div class="workspace">' +
      card(
        esc(name),
        '<div class="tools"><label>Nova <select id="rows">' +
          options([1, 2, 3, 4, 5, 6], ro - 1) +
          '</select></label><label>Sol <select id="cols">' +
          options([1, 2, 3, 4, 5, 6], co - 1) +
          '</select></label>' +
          btn('undo', 'Undo', 'again', 'subtle', lastWorld ? '' : 'disabled') +
          '</div>' +
          '<div class="boardContainer">' +
          grid(matrix, true) +
          '</div>' +
          editPanel() +
          '<p class="small">Rows are Nova’s signals. Columns are Sol’s. A positive weight asks them to match. A negative one asks them to split. Choose a cell, then set its rule and traffic weight.</p>',
        btn('presets', 'Presets', 'down', 'subtle'),
      ) +
      card(
        'What changes?',
        compare() +
          '<div class="actions">' +
          btn('pairLab', 'Try angles', 'lab', 'primary') +
          certificateButton() +
          btn('detectors', 'Processor counts', 'lab', 'subtle') +
          '</div>' +
          '<details><summary>See the routes</summary>' +
          graph(matrix) +
          '<p class="small">Line width shows traffic. Dashed routes require opposite burns.</p></details>',
      ) +
      '</div><section class="discovery"><div><h2>Find a one-edit pair</h2><p>Mutate weighted 3 × 3 worlds. Keep only reversals that preserve the classical limit and turn a tie into an advantage.</p></div>' +
      btn('hunt', 'Evolve worlds', 'arrow', 'secondary') +
      '</section>' +
      found;
    $('weight').onchange = (e) => {
      const v = Number(e.target.value);
      if (!Number.isInteger(v) || v < 1 || v > 99) {
        e.target.value = Math.abs(matrix[pick[0]][pick[1]]) || 1;
        return toast('Weight must be 1–99.');
      }
      setCell((matrix[pick[0]][pick[1]] < 0 ? -1 : 1) * v);
    };
    for (const key of ['rows', 'cols'])
      $(key).onchange = () => {
        const n = Number($('rows').value) + 1,
          k = Number($('cols').value) + 1;
        const m = Array.from({ length: n }, (_, i) =>
          Array.from({ length: k }, (_, j) => matrix[i]?.[j] ?? 1),
        );
        if (!m.flat().some(Boolean)) m[0][0] = 1;
        update(m, 'Custom crossing');
        workshop();
      };
  }
  function lab() {
    out.innerHTML =
      header(
        'Coordination lab',
        'Test what is possible when each pilot has only one side of the story.',
        btn('forge', 'Edit world', 'forge'),
      ) +
      '<nav class="tabs" aria-label="Experiments">' +
      Object.entries(menus)
        .map(
          ([k, v]) =>
            '<button data-act="study" data-id="' +
            k +
            '" ' +
            (tab === k ? 'aria-current="page"' : '') +
            '>' +
            v +
            '</button>',
        )
        .join('') +
      '</nav><div id="study"></div>';
    ({
      pair: pairLab,
      switch: switchLab,
      hiddenGain,
      time: timing,
      dawn,
      links: links,
      hardware: hardware,
    })[tab]();
  }
  const degree = (a) => (a * 180) / Math.PI;
  const decimal = (a) => Math.round(degree(Math.atan2(Math.sin(a), Math.cos(a))) * 10) / 10;
  function pairLab() {
    if (!tuner) tuner = [report.optim.left.slice(), report.optim.right.slice()];
    const knobs = tuner
      .map(
        (a, s) =>
          '<div class="knobs"><h3 class="' +
          (s ? 'warm' : 'cool') +
          '">' +
          names[s] +
          '</h3>' +
          a.map((v, i) => range('ang' + s + i, cname(i), decimal(v), -180, 180, 0.1, '°')).join('') +
          '</div>',
      )
      .join('');
    $('study').innerHTML =
      '<div class="workspace">' +
      card(
        'Tune the measurements',
        '<p>Both pilots share a fresh pair. Each uses the angle next to their own signal, then fires up or down according to the outcome.</p><div id="dials"></div><div class="controls">' +
          knobs +
          '</div>' +
          range('contrast', 'Pair contrast', Math.round(vis * 100), 0, 100, 1, '%') +
          '<div class="actions">' +
          btn('opt', 'Train angles', 'lab', 'primary') +
          btn('scramble', 'Scramble', 'again') +
          '</div>',
        '<span class="mono">' + esc(name) + '</span>',
      ) +
      card(
        'Predicted flight score',
        '<div id="measurements"></div><div class="actions">' +
          btn('sample', 'Simulate 4,096', 'go', 'primary') +
          certificateButton() +
          '</div>' +
          '<div id="roll"></div><details><summary>What does the proof cover?</summary><p>The saved proof covers the best ideal strategy found for this world. Your current angles and noise belong to the separate sample log. Check the ideal file with <code>python3 verify.py FILE</code>.</p></details>',
      ) +
      '</div>';
    tuner.forEach((row, s) =>
      row.forEach((_, i) => {
        const input = $('ang' + s + i);
        input.oninput = () => {
          tuner[s][i] = (Number(input.value) * Math.PI) / 180;
          $(input.id + 'Out').textContent = input.value + '°';
          roll = null;
          updatePair();
        };
      }),
    );
    $('contrast').oninput = (e) => {
      vis = +e.target.value / 100;
      $('contrastOut').textContent = e.target.value + '%';
      roll = null;
      updatePair();
    };
    updatePair();
  }
  function updatePair() {
    const c = report.c.won / report.c.total,
      q = F.expected(matrix, ...tuner, vis);
    const compass = tuner
      .map((row, s) => {
        const x = s ? 240 : 80;
        return (
          '<circle cx="' +
          x +
          '" cy="69" r="57" stroke="#43506c" fill="#0a1224"/><path stroke="#263550" d="M' +
          x +
          ' 12v114 M' +
          (x - 57) +
          ' 69h114"/>' +
          row
            .map(
              (a, i) =>
                '<line x1="' +
                x +
                '" y1="69" x2="' +
                (x + 46 * Math.sin(a)) +
                '" y2="' +
                (69 - 46 * Math.cos(a)) +
                '" stroke="' +
                swatch(s) +
                '" stroke-width="2"/>' +
                '<text x="' +
                (x + 57 * Math.sin(a)) +
                '" y="' +
                (73 - 57 * Math.cos(a)) +
                '" stroke="#0c1429" stroke-width="3" paint-order="stroke" font-size="13" text-anchor="middle" fill="' +
                swatch(s) +
                '">' +
                (i + 1) +
                '</text>',
            )
            .join('') +
          '<circle cx="' +
          x +
          '" cy="69" r="3.8" fill="' +
          swatch(s) +
          '"/>'
        );
      })
      .join('');
    $('dials').innerHTML =
      '<svg viewBox="0 0 320 138" role="img" aria-label="Measurement axes for each flight signal">' +
      compass +
      '</svg>';
    $('measurements').innerHTML =
      bar('Best classical', c, '#91e2ff') +
      bar('Your settings', q, '#ff955f') +
      '<div class="verdict"><span>Difference</span><b>' +
      signed(100 * (q - c), 3) +
      ' pp</b></div>' +
      '<p class="small">Every local outcome is 50–50. For two measurement angles, the match probability is one half plus half the contrast times the cosine of their difference.</p>';
    $('roll').innerHTML = roll
      ? '<div class="callout"><strong>' +
        num(roll.wins) +
        ' wins · ' +
        pct(roll.wins / roll.trials) +
        '</strong><p>One CPU sample. Every trial counts. The central sampler draws from the joint distribution.</p>' +
        btn('saveRoll', 'Save counts', 'download', 'link') +
        '</div>'
      : '';
  }
  function switchLab() {
    const cold = search?.cold || F.certify(Records.cold.matrix),
      hot = search?.hot || F.certify(Records.hot.matrix);
    const fixed = hot.c.won / hot.c.total;
    $('study').innerHTML =
      '<div class="claim"><span class="kicker">One changed sign · same inputs</span><h2>' +
      pct(fixed) +
      ' stays fixed. The pair gains ' +
      ((hot.lower - cold.upper) * 100).toFixed(3) +
      ' points.</h2>' +
      '<p>Flip the top-left crossing. The signal odds and every traffic weight stay the same. Even the best shared plan keeps the same score.</p></div>' +
      '<div class="workspace">' +
      [cold, hot]
        .map((d, i) =>
          card(
            i ? 'Crossing B · gain' : 'Crossing A · tie',
            '<div class="boardContainer">' +
              grid(d.m, false, true) +
              '</div>' +
              compare(d) +
              btn(i ? 'tryhot' : 'trycold', 'Open this world', 'arrow'),
          ),
        )
        .join('') +
      '</div>' +
      '<div class="storyText"><h2>When will a reversal matter?</h2><p>Delete a crossing and find the best plan twice, once forcing the two endpoints to match and once forcing them to split. A reversal preserves the classical score exactly when these two values agree.</p>' +
      '<p>Next, treat the remaining crossings as a circuit. A sign tells us if rotating neighbouring instructions apart gains or loses points. A sufficiently stiff connection prevents any improvement. The proof calculates this threshold for each orientation.</p>' +
      (!search
        ? '<p>For this world, a split crossing closes the gap at weight 8. With a matching crossing no finite weight closes it. The Python search examined ' +
          num(Records.switch.unique) +
          ' distinct proposals. It started from a feasible family. The test set contained ' +
          Records.heldout.tested +
          ' other graphs, including ' +
          Records.heldout.neutral +
          ' neutral reversals and ' +
          Records.heldout.flips +
          ' actual switch. A separate set of ' +
          Records.boundary.count +
          ' boundary tests found ' +
          Records.boundary.switches +
          ' switches with no prediction errors.</p>'
        : '<p>This browser search ran with seed ' +
          searchSeed +
          '. Its result may differ from the CPU study.</p>') +
      '<div class="actions">' +
      btn('hunt', 'Search again', 'again') +
      btn('switchdata', 'Save both proofs', 'download') +
      '</div></div>';
  }
  let drop = [
      [true, true, true],
      [true, true, true],
    ],
    orientation = 'hot';
  function hiddenGain() {
    const m = Records.dense[orientation].matrix;
    const chosen = m.filter((r, i) => drop[0][i]).map((r) => r.filter((w, j) => drop[1][j]));
    const reduced = F.certify(chosen);
    const chips = drop
      .map(
        (r, s) =>
          '<div class="toggleSettings"><h3>' +
          names[s] +
          '</h3>' +
          r
            .map(
              (on, i) =>
                '<button class="dropper" aria-pressed="' +
                on +
                '" data-act="drop" data-s="' +
                s +
                '" data-i="' +
                i +
                '" aria-label="' +
                names[s] +
                ' ' +
                cname(i) +
                '">' +
                cue(i, 21) +
                icon(on ? 'check' : 'close', 14) +
                '</button>',
            )
            .join('') +
          '</div>',
      )
      .join('');
    $('study').innerHTML =
      '<div class="claim"><span class="kicker">A test that needs every signal</span><h2>' +
      (reduced.advantage ? 'The whole network has an advantage.' : 'The gap is gone.') +
      '</h2>' +
      '<p>Remove any signal and the quantum advantage vanishes. Put it back, then reverse just the first crossing. Neither change can be detected by looking for an advantage in smaller games.</p></div>' +
      '<div class="workspace">' +
      card(
        'Choose which signals survive',
        '<div class="actions">' +
          btn(
            'polarity',
            orientation === 'hot' ? 'Reverse crossing' : 'Restore crossing',
            'again',
            'secondary',
          ) +
          btn('restoreAll', 'All signals', null, 'subtle') +
          '</div>' +
          '<div class="signalGrid">' +
          chips +
          '</div>' +
          graph(chosen) +
          '<p class="small">Solid paths require matching burns. Broken paths require opposite burns. Surviving signals are numbered again after each removal.</p>',
      ) +
      card(
        chosen.length + ' × ' + chosen[0].length + ' remaining signals',
        compare(reduced) +
          '<div class="actions">' +
          btn('playHidden', 'Open in workshop', 'forge', 'primary') +
          btn('saveHidden', 'Save proof', 'download') +
          '</div>',
      ) +
      '</div><section class="storyText"><h2>Why scan the whole graph?</h2><p>The search changed one sign without altering the input distribution. Both orientations score exactly 219 out of 235 classically. In one orientation even quantum controllers tie this score. The other can reach 93.6899% with a pair. Its advantage is fragile, disappearing below roughly 98.86% contrast for the fitted measurements.</p>' +
      '<p>There are seven ways to choose a nonempty subset of three signals for each player. Seven times seven, minus the full network, leaves 48 smaller games. Blackout verified a tie in each of those, for both orientations. Each smaller world keeps the surviving weights and renormalizes their probabilities.</p></section>';
  }
  function selectedMatrix() {
    return Records.dense[orientation].matrix
      .filter((r, i) => drop[0][i])
      .map((r) => r.filter((w, j) => drop[1][j]));
  }
  Object.assign(handlers, {
    polarity: () => {
      orientation = orientation === 'cold' ? 'hot' : 'cold';
      hiddenGain();
    },
    drop: (b) => {
      const { s, i } = b.dataset;
      if (drop[s][i] && drop[s].filter(Boolean).length === 1)
        return toast('Keep at least one signal for each pilot.');
      drop[s][i] = !drop[s][i];
      hiddenGain();
      document
        .querySelector('.dropper[data-s="' + s + '"][data-i="' + i + '"]')
        .focus({ preventScroll: true });
    },
    restoreAll: () => {
      drop = [
        [true, true, true],
        [true, true, true],
      ];
      orientation = 'hot';
      hiddenGain();
    },
    playHidden: () => {
      update(selectedMatrix(), 'All signals');
      go('forge');
    },
    saveHidden: () => download('signal-proof.json', F.certify(selectedMatrix()).witness),
  });

  function timing() {
    const p = Records.pulses,
      eg = p.seeds[0],
      c = p.controls;
    const transfer = [4, 20, 60].map((d) => [
      d,
      p.transfer.filter((r) => r.drift === d && r.frozen > r.classical).length,
    ]);
    $('study').innerHTML =
      '<div class="workspace">' +
      card(
        'Spend now or wait?',
        '<p>Each pilot makes two burns. A hidden detector keeps one burn from each side. Each pilot sees a first signal and later an echo. The first burn cannot be revised.</p>' +
          '<div class="timePolicy">' +
          [0, 1]
            .map(
              (s) =>
                '<h3>' +
                names[s] +
                '</h3><div>' +
                eg[s ? 'right' : 'left']
                  .map((v, i) => '<span>' + cue(i) + ' ' + (v ? 'Wait' : 'Use now') + '</span>')
                  .join('') +
                '</div>',
            )
            .join('') +
          '</div>' +
          '<p>A trained policy uses each half exactly once. In ' +
          pct(eg.different_beats) +
          ' of trials the pilots read at different times.</p>' +
          range('timingV', 'Pair contrast', 100, 0, 100, 1, '%') +
          btn('savePulse', 'Save study', 'download'),
      ) +
      card(
        'Does the timing matter?',
        '<div id="timeResult"></div><details><summary>What are the stronger controls?</summary><p>The fixed-time team can draw from a hypothetical no-signalling resource, but must choose both read times in advance. Another team gets fresh resources at both beats and may keep classical memories. Each line is an upper bound. Exceeding it is a sufficient test.</p></details>',
      ) +
      '</div>' +
      '<div class="storyText"><h2>Did the agent need to learn?</h2><p>A hand-written four-setting plan scores ' +
      pct(Records.contrarian.prior.hand, 4) +
      ', slightly higher than our learner. In that optical world, the preview predicts the scored beat on both sides ' +
      pct(Records.contrarian.prior.clock_predictability[2]) +
      ' of the time.</p>' +
      '<h2>Try the reversed forecast</h2><p>In the bonus world, every preview favors the wrong beat 60 to 40. The frequent events have a perfect ordinary plan. Entanglement only helps on the rare ones. A learned schedule scores ' +
      pct(Records.contrarian.ideal.score, 4) +
      ' against 90% local and an upper bound of 93.3334% for preselected times.</p>' +
      '<p>The optimum is 94.1421%. Across 32 relabelled missions, a frozen plan averages 52.81%. With 1,024 new logged examples per world, training clears the fixed-time bound on all 32. These are new labels on the same rules. The original runs shared the logging seed. Here is what happens with separate seeds.</p>' +
      '<div class="tableScroll"><table class="metrics"><thead><tr><th>Flights</th><th>Trained above bound</th><th>Unique structure</th></tr></thead><tbody>' +
      Records.learning
        .map(
          (z) =>
            '<tr><td>' +
            z.episodes +
            '</td><td>' +
            z.program_above_fixed +
            ' / 32</td><td>' +
            z.unique +
            ' / 32</td></tr>',
        )
        .join('') +
      '</tbody></table></div>' +
      '<p>A second learner knows the family of rules. After 64 examples it found a unique solution in 27 cases. In 19 of 32 worlds outside this family the early evidence was misleading. New trials exposed the mismatch.</p><div class="actions">' +
      btn('playBonus', 'Try the timing puzzle', 'go', 'primary') +
      btn('saveBonus', 'Save timing data', 'download') +
      '</div></div>' +
      '<div class="storyText"><h2>Where transfer fails</h2><p>Eight training seeds used 6,000 replayed flights each. Seed zero was designated for transfer. We froze its decisions and changed the interfering fields on 72 unseen missions. Each test gets its own exact classical benchmark.</p>' +
      '<table class="metrics"><thead><tr><th>Field perturbation</th><th>Missions beating classical</th></tr></thead><tbody>' +
      transfer.map(([d, n]) => '<tr><td>±' + d + ' units</td><td>' + n + ' / 24</td></tr>').join('') +
      '</tbody></table>' +
      '<p>The mission generator optimized field amplitudes and exposure. The physics is a contrast-weighted interference model. No optical apparatus was run.</p></div>';
    const refresh = () => {
      const v = +$('timingV').value / 100,
        q0 = eg.score,
        q97 = eg.noisy_97,
        Q = q0 - ((1 - v) * (q0 - q97)) / 0.03;
      $('timingVOut').textContent = pct(v, 0);
      $('timeResult').innerHTML =
        bar('Best classical', c.classical, '#a5b7d4') +
        bar('One pilot on a fixed clock', Math.max(...Object.values(c.fixed_one_quantum)), '#9ccae3') +
        bar('Both fixed · no signalling', Math.max(...Object.values(c.fixed_both_ns)), '#7ccae9') +
        bar('Fresh resource each beat', c.fresh_ns, '#73b9d5') +
        bar('Learned policy', Q, '#ff955f') +
        '<p class="small">' +
        (Q > c.ceiling
          ? 'The learned policy clears every displayed bound.'
          : Q > c.classical
            ? 'It beats the classical limit, but does not clear every timing bound.'
            : 'Prefer the local plan at this contrast.') +
        '</p>';
    };
    $('timingV').oninput = refresh;
    $('timingV').value = '100';
    refresh();
  }
  let calibration = Records.memory.calibration;
  let sweep = Receiver.parse(calibration);
  let schedule = Receiver.optimize(sweep, [sweep.find((r) => r.ok).j]);
  let fitted = false,
    leaked = 0;
  function slotMarkup() {
    return sweep
      .map((r) => {
        const chosen = schedule.slots.includes(r.j),
          bar = Math.max(5, Math.min(100, 275 * (r.peak - 0.5)));
        const label =
          'Slot ' +
          r.j +
          ', ' +
          r.ns +
          ' nanoseconds' +
          (r.ok ? ', fitted best ' + pct(r.peak) : ', outside isolation window');
        return (
          '<button data-act="listenAt" id="slot' +
          r.j +
          '" data-id="' +
          r.j +
          '" aria-pressed="' +
          chosen +
          '" title="' +
          label +
          '" aria-label="' +
          label +
          '" ' +
          (r.ok ? '' : 'disabled') +
          '><i><em style="height:' +
          bar +
          '%"></em></i>' +
          r.j +
          '</button>'
        );
      })
      .join('');
  }
  function fieldReadout() {
    const n = schedule.slots.length,
      cap = Receiver.cap(n, leaked / 100);
    const diff = schedule.score - cap;
    const axes = (pair) => pair.map((a) => decimal(a) + '°').join('   /   ');
    $('slots').innerHTML = slotMarkup();
    $('slotExplanation').textContent =
      'Each slot lasts ' +
      num(calibration.step_ns) +
      ' ns. ' +
      sweep.filter((v) => v.ok).length +
      ' of ' +
      sweep.length +
      ' can answer in time. Bar height shows the fitted score with individually tuned angles. A striped slot would leave time for a message.';
    $('aheadOut').textContent = leaked + '%';
    $('scheduleRead').innerHTML =
      '<span class="eyebrow">' +
      (fitted ? 'Learned schedule' : 'Your schedule') +
      '  ·  ' +
      n +
      ' ' +
      (n === 1 ? 'deadline' : 'deadlines') +
      '</span><div class="figure ' +
      (diff > 1e-10 ? 'warm' : 'cool') +
      '">' +
      signed(100 * diff) +
      '<small> pts</small></div>' +
      '<p>' +
      (diff > 1e-10
        ? 'The fitted plan clears the fresh-supply limit. Test it on new trials before drawing a conclusion.'
        : n === 1
          ? 'A fresh supply knows the only possible deadline. Pick more slots to make its job harder.'
          : 'There is no predicted separation here. Try removing weak slots or reducing the advance warning.') +
      '</p>' +
      bar('Fitted memory', schedule.score, '#ff955f') +
      bar('Fresh supply ceiling', cap, '#91e2ff') +
      '<details><summary>Local detector angles</summary><p>Nova uses the same two angles for every call. Sol selects a pair when his clock rings. Read the angle for your private bit, 0 or 1.</p>' +
      '<div class="tableScroll"><table class="metrics"><thead><tr><th>Pilot</th><th>Bit 0 / Bit 1</th></tr></thead><tbody><tr><td>Nova · now</td><td>' +
      axes(schedule.early) +
      '</td></tr>' +
      schedule.slots
        .map(
          (j) =>
            '<tr><td>Sol · ' +
            num(j * calibration.step_ns) +
            ' ns</td><td>' +
            axes(schedule.late[j]) +
            '</td></tr>',
        )
        .join('') +
      '</tbody></table></div>' +
      '<p class="small">Within ' +
      (100 * Math.max(0, schedule.upper - schedule.margin)).toFixed(4) +
      ' points of the relaxed fit ' +
      (fitted ? 'over all slot selections' : 'for your chosen slots') +
      ' before advance warning. Model estimates only.</p></details>' +
      '<div class="actions">' +
      btn('receiverPreview', 'Export angles', 'download', 'subtle') +
      btn('memoryProof', 'Why this limit?', 'arrow', 'subtle') +
      '</div>';
  }
  const stars = [0, 1, 2, 3, 4, 5, 6, 7];
  let cables = stars.slice(),
    anchor = null,
    historyStack = [];
  function dawn() {
    const score = Receiver.clockChallenge(cables),
      labels = score.labels;
    const plot = (upper) =>
      '<div class="constellation ' +
      (upper ? 'top' : 'bottom') +
      '">' +
      labels
        .map((value, j) => {
          const peer = upper ? cables[j] : cables.indexOf(j);
          const selected = upper ? peer === anchor : j === anchor;
          const title =
            (upper ? 'Nova' : 'Sol') +
            ' · call ' +
            (j + 1) +
            ' · beat ' +
            (value + 1) +
            ', linked to beat ' +
            (labels[peer] + 1);
          if (upper)
            return (
              '<span class="' +
              (selected ? 'picked' : '') +
              '" aria-label="' +
              title +
              '">' +
              (value + 1) +
              '</span>'
            );
          return (
            '<button aria-label="' +
            title +
            '" title="' +
            title +
            '" aria-pressed="' +
            selected +
            '" id="tether' +
            j +
            '" data-act="tether" data-id="' +
            j +
            '">' +
            (value + 1) +
            '</button>'
          );
        })
        .join('') +
      '</div>';
    const links = cables
      .map((j, i) => {
        const a = i * 100 + 50,
          b = j * 100 + 50;
        const picked = j === anchor;
        const hue = picked ? '#fff4c4' : labels[j] !== labels[i] ? '#ffa777' : '#78cdea';
        const path = 'M' + a + ',0 C' + a + ',150 ' + b + ',54 ' + b + ',204';
        return (
          '<g opacity="' +
          (anchor !== null && !picked ? '.35' : '1') +
          '"><path d="' +
          path +
          '" stroke="#060e23" stroke-width="11"/><path d="' +
          path +
          '" stroke="' +
          hue +
          '" stroke-width="' +
          (picked ? 6 : 3.7) +
          '"/>' +
          (motion && picked
            ? '<circle r="6" fill="#fffde5"><animateMotion path="' +
              path +
              '" dur="1.3s" repeatCount="indefinite"/></circle>'
            : '') +
          '</g>'
        );
      })
      .join('');
    const info = score.won
      ? 'Both pilots still get exactly the same mix of calls. You changed only who has to answer when. The stored pair now beats every independent fixed supply.'
      : anchor === null
        ? 'Tap two of Sol’s orange circles to swap their links. Give the stored pair a win without changing either pilot’s clock.'
        : 'Pick another orange circle. The two calls will trade partners. Tap the lit circle again to let go.';
    const thread =
      '<div class="transit ' +
      (score.won ? 'success' : '') +
      '"><div class="railName"><b>Nova</b><span>Call times · fixed</span></div>' +
      plot(true) +
      '<svg class="tetherMap" viewBox="0 0 800 204" preserveAspectRatio="none" fill="none" aria-hidden="true">' +
      links +
      '</svg>' +
      plot(false) +
      '<div class="railName"><b>Sol</b><span>' +
      (anchor === null ? 'Choose two links' : 'Choose a partner') +
      '</span></div></div>';
    const move = historyStack.length;
    const claim = score.won
      ? 'You separated the clocks.'
      : score.aligned
        ? 'The clocks are locked.'
        : 'The fresh supply may still win.';
    $('study').innerHTML =
      '<div class="workspace reverse">' +
      card(
        'False dawn',
        '<p>One randomly chosen thread lights up per flight. Its numbers tell the pilots when to act. Each gets a fresh private bit at that instant and plays the first mission.</p>' +
          thread +
          '<p role="status" class="dawnFeedback">' +
          info +
          '</p><div class="actions">' +
          btn('dawnUndo', 'Undo', 'back', 'secondary', move ? '' : 'disabled') +
          btn('dawnHint', 'Hint', 'help', 'subtle') +
          btn('dawnReset', 'Reset', 'again', 'subtle') +
          '</div>',
        '<span class="mono">' + move + ' ' + (move === 1 ? 'swap' : 'swaps') + '</span>',
      ) +
      card(
        claim,
        '<div class="clockDelta ' +
          (score.won ? 'success' : '') +
          '">' +
          signed(100 * (score.stored - score.fresh)) +
          ' <small>points</small></div>' +
          '<p class="small">Stored pair minus the independent supply ceiling</p>' +
          bar('Stored pair · 80% contrast', score.stored, '#ff955f') +
          bar(
            score.aligned || score.crossed ? 'Best fresh supply' : 'Fresh supply ceiling',
            score.fresh,
            '#91e2ff',
          ) +
          bar('Ordinary instructions', 0.75, '#a4b1cd') +
          '<div class="limitRail" aria-label="' +
          score.best +
          ' of 8 timing units">' +
          stars.map((i) => '<i class="' + (i < score.best ? 'used' : '') + '"></i>').join('') +
          '</div>' +
          '<p>The supply can collect at most <b>' +
          score.best +
          ' of 8</b> units of the quantum bonus. Get it down to 2. Neither pilot may save a fresh qubit for later.</p>' +
          '<div class="actions">' +
          (score.won
            ? btn('dawnOptimal', 'Go beyond eight', 'arrow', 'primary')
            : btn('dawnSolve', 'Watch the solution', 'go', 'secondary')) +
          btn('dawnProof', 'Why this limit?', 'lab', 'subtle') +
          '</div>',
      ) +
      '</div>' +
      '<div class="storyText"><h2>What changed?</h2><p>Half of Nova’s calls land on beat one. So do half of Sol’s. The remaining four beats are equally likely on either clock. Those facts survive every swap. The changed links make it harder to know the other clock from your own.</p>' +
      '<p>Fresh systems can be delivered at any fixed pair of times. They are independent across links. Only classical notes carry over between beats. In the competing plan the same entangled pair can wait for both calls. A switch that delivers a qubit on demand would change this game.</p></div>';
  }
  function readOptimum() {
    const d = Records.retimed.optimal;
    const fraction = (s) => {
      const [n, v = 1] = s.split('/').map(Number);
      return n / v;
    };
    const matrix = d.mass.map((r) => r.map((s) => Math.round(25 * fraction(s))));
    const total = matrix.flat().reduce((s, x) => s + x, 0);
    const body =
      '<p>Allow ' +
      num(total) +
      ' equally likely threads with the same local frequencies. The agent can cut the fresh supply ceiling to <strong>77.07%</strong>. This layout maximizes the guaranteed gap under the matching bound.</p>' +
      '<div class="tableScroll"><table class="metrics"><thead><tr><th>Nova / Sol</th>' +
      matrix.map((_, i) => '<th>' + (i + 1) + '</th>').join('') +
      '</tr></thead><tbody>' +
      matrix
        .map(
          (row, i) =>
            '<tr><td>' + (i + 1) + '</td>' + row.map((n) => '<td>' + n + '</td>').join('') + '</tr>',
        )
        .join('') +
      '</tbody></table></div><p>Pick one square in each row and each column. Their counts always sum to 40. That is one fifth of the total. Every layout has some matching at least that large.</p>' +
      '<p class="small">The saved proof includes exact rational masses and a separate upper certificate. Run <code>python3 verify_design.py blackout-clock.json</code> from the source folder.</p><div class="actions">' +
      btn('dawnSave', 'Save proof', 'download', 'primary') +
      btn('close', 'Close') +
      '</div>';
    modal('A denser sky', body);
  }
  Object.assign(handlers, {
    dawnLab: () => installTab('dawn'),
    tether: (button) => {
      const j = Number(button.dataset.id);
      if (anchor === null || anchor === j) anchor = anchor === j ? null : j;
      else {
        historyStack.push(cables.slice());
        const a = cables.indexOf(anchor),
          b = cables.indexOf(j);
        [cables[a], cables[b]] = [cables[b], cables[a]];
        anchor = null;
      }
      dawn();
      $('tether' + j).focus({ preventScroll: true });
    },
    dawnReset: () => {
      cables = stars.slice();
      historyStack = [];
      anchor = null;
      dawn();
    },
    dawnUndo: () => {
      if (historyStack.length) cables = historyStack.pop();
      anchor = null;
      dawn();
    },
    dawnHint: () =>
      modal(
        'A clue in the repetition',
        '<p>Every beat-one call currently linked to another beat-one call is a chance to move. Link those early calls to late ones. You can win in four swaps from the start.</p>' +
          btn('close', 'Try it', 'arrow', 'primary'),
      ),
    dawnSolve: () => {
      historyStack.push(cables.slice());
      cables = [4, 5, 6, 7, 0, 1, 2, 3];
      anchor = null;
      dawn();
    },
    dawnProof: () =>
      modal(
        'One bonus per time',
        '<p>For a fixed beat on Nova’s clock, add up all the improvements Sol can get from independent fresh systems at all his possible times. The total cannot exceed the bonus from one perfect pair. The same is true with the roles reversed.</p><p>That leaves one unit per row and one per column. The strongest allocation under that rule matches different rows to different columns. We check all 120 matches. At the starting and fully crossed schedules, the bound can be reached.</p><p class="small">Elsewhere it is a ceiling. A negative margin need not mean a loss. The full proof and the clock optimizer are in the source.</p>' +
          btn('close', 'Got it', 'check', 'primary'),
      ),
    dawnOptimal: readOptimum,
    dawnSave: () => download('blackout-clock.json', Records.retimed.optimal),
  });

  // An arrival can respond to several possible calls in the same trial.
  // The bars share one physical time axis. Closed endpoints count.
  function windowBench(mode) {
    const study = $('study');
    const saved = Records.memory.plan,
      audit = Records.memory.audits.learned;
    const reference = Records.windows;
    const row = reference.schedule.spec.windows;
    const measured = mode === 'spacing',
      unit = measured ? 1000 : 1;
    const max = measured ? 150000 : 1300,
      init = measured ? row[1][0] : 0;
    const question = measured
      ? 'Can twelve calls share one fresh pair?'
      : 'How far back must a receiver reach?';
    const narrative = measured
      ? 'Try twelve hypothetical call times. Each permits 107.4 ns for an answer. A supply with instant measurements can serve every window crossing the orange line with one delivery.'
      : 'In the CPU test, Sol answered within 70 ns. Allow access to qubits arriving before his call as well. Find the first setting where the independent supply ceiling can explain the score.';
    const threshold = measured ? row[0][1] + 1 : audit.lookback.minimum_ns;
    study.innerHTML =
      '<div class="workspace">' +
      card(
        question,
        '<p>' +
          narrative +
          '</p>' +
          range(
            'winSpan',
            measured ? 'Time between calls' : 'Access before a call',
            init,
            0,
            max,
            1,
            '',
          ) +
          '<div id="beatsDiagram"></div><div class="actions">' +
          btn('winFind', measured ? 'Separate the calls' : 'Find threshold', 'arrow', 'primary') +
          btn('winReset', 'Reset', 'again', 'subtle') +
          '</div>',
      ) +
      card(
        'One arrival, many possibilities',
        '<div id="winRead" aria-live="polite"></div><div class="actions">' +
          btn(
            measured ? 'winAccess' : 'winSpacing',
            measured ? 'Try the CPU run' : 'Try the lab geometry',
            'arrow',
            'secondary',
          ) +
          btn('fixedClock', 'Back to memory', 'back', 'subtle') +
          '</div>',
        '<span class="eyebrow">' + (measured ? 'What if?' : 'Simulation') + '</span>',
      ) +
      '</div><div class="storyText"><h2>What the bars mean</h2><p>Each row is a different possible call. Only one occurs. The orange line marks a shared arrival time. Count the rows it touches, even at the ends. That fraction bounds how much of a perfect pair’s bonus an independent supply can earn.</p><p>' +
      (measured
        ? 'This is a hypothetical schedule using published timing figures and counts from the Zurich superconducting Bell test. It assumes unchanged performance, no extra delays and the earliest call at time zero. No such retiming was measured. The minimum distance is a vacuum light-travel calculation on a 1 ps grid, without an engineering margin.'
        : 'The test uses the original simulated run, independent of your other settings. Earlier systems outside each bar may contribute only through classical records made before the bit arrived. A switch, correlated source, coherent relay or information leak can explain a high score in other ways. This calculation does not measure the lifetime of an individual qubit.') +
      '</p><p class="small">Use the windows command in the source to optimize a schedule and export an exact certificate.</p></div>';
    const slider = $('winSpan');
    function redraw() {
      const v = Number(slider.value);
      const windows = measured
        ? row.map((r, i) => [i * v, i * v + r[1] - r[0]])
        : saved.slots.map((j) => [j * saved.step_ns - v, j * saved.step_ns + saved.deadline_ns]);
      const peak = Receiver.overlap(windows);
      const left = Math.min(0, ...windows.map((r) => r[0])),
        end = Math.max(...windows.map((r) => r[1]));
      const pos = (x) => (100 * (x - left)) / (end - left);
      const ns = (x) => (x / unit).toLocaleString('en-US', { maximumFractionDigits: 3 }) + ' ns';
      $('winSpanOut').textContent = ns(v);
      $('beatsDiagram').innerHTML =
        '<div class="windowRail" aria-hidden="true"><i style="left:' +
        pos(peak.time) +
        '%"></i>' +
        windows
          .map(
            ([l, r]) =>
              '<div><b style="left:' +
              pos(l) +
              '%;width:' +
              (pos(r) - pos(l)) +
              '%" class="' +
              (l <= peak.time && peak.time <= r ? 'hit' : '') +
              '"></b></div>',
          )
          .join('') +
        '</div><div class="windowAxis"><span>' +
        ns(left) +
        '</span><span>' +
        ns(end) +
        '</span></div>';
      const metric = measured ? row[0][2] / 1e12 : audit.lookback.mean_floor / 1e12;
      const gap = metric - peak.bound;
      const distance = ((end + 1) * 299792458) / 1e12;
      const message = measured
        ? (gap > 0
            ? 'The projection clears the ceiling. Now check the distance.'
            : 'The projection does not clear this ceiling. A spacing above 107.4 ns removes all overlap.') +
          ' This timing needs a light-travel horizon of at least ' +
          ns(end + 1) +
          ' on the grid, about ' +
          distance.toFixed(2) +
          ' m. The published horizon was 109.489 ns.'
        : gap > 0
          ? 'The simulated lower confidence limit still clears this ceiling. Increase access to earlier arrivals.'
          : 'The ceiling now reaches the simulation’s lower confidence limit. This test can no longer exclude that much access. The earliest such threshold is ' +
            threshold +
            ' ns.';
      $('winRead').innerHTML =
        '<div class="figure ' +
        (gap > 0 ? 'warm' : 'cool') +
        '">' +
        peak.count +
        '<small> of ' +
        windows.length +
        ' calls</small></div>' +
        '<p>Maximum overlap at ' +
        ns(peak.time) +
        '. ' +
        message +
        '</p>' +
        bar(
          measured ? 'Projected score · archive' : 'Fixed-length lower limit · CPU',
          metric,
          '#ff955f',
        ) +
        bar('Independent supply ceiling', peak.bound, '#91e2ff');
    }
    slider.oninput = redraw;
    const set = (v) => {
      slider.value = String(v);
      redraw();
    };
    handlers.winFind = () => set(threshold);
    handlers.winReset = () => set(init);
    set(init);
  }
  handlers.winAccess = () => windowBench('lookback');
  handlers.winSpacing = () => windowBench('spacing');
  function links() {
    const m = Records.memory,
      report = m.audits.learned;
    $('study').innerHTML =
      '<div class="workspace">' +
      card(
        'When will Sol be called?',
        '<p>Nova must reply now. Sol’s call lands at random in one of your selected slots. A stored qubit fades as he waits. Could an unlimited stream of fresh pairs do better?</p>' +
          '<div id="slots" class="slotRail" role="group" aria-label="Possible deadlines"></div>' +
          '<p class="small" id="slotExplanation"></p>' +
          '<div class="actions">' +
          btn('fitClock', 'Learn schedule', 'arrow', 'primary') +
          btn('resetClock', 'One slot', 'again', 'subtle') +
          '</div>' +
          range('ahead', 'Deadline revealed in advance', leaked, 0, 100, 1, '%') +
          '<p class="small">On this share of calls the fresh supply and Nova are told the exact slot. The stored plan stays fixed.</p>',
      ) +
      card(
        'Keep a qubit or order fresh?',
        '<div id="scheduleRead" aria-live="polite"></div>',
        '<span class="eyebrow">' +
          (calibration === m.calibration ? 'CPU model' : 'Local data') +
          '</span>',
      ) +
      '</div><section class="discovery"><div><h2>Calibrate a receiver</h2><p>Load eight probe counts per slot for a local fit. The command-line tool freezes a test plan and audits raw trials.</p></div><div class="actions">' +
      btn('winAccess', 'Test overlapping calls', 'arrow', 'secondary') +
      btn('loadProbes', 'Load calibration', 'lab') +
      btn(
        'resetProbes',
        calibration === m.calibration ? 'Get example' : 'Use example',
        calibration === m.calibration ? 'download' : 'again',
        'subtle',
      ) +
      '</div></section>' +
      '<div class="storyText"><h2>The held-out run</h2><p>The included CPU experiment picked eight slots, skipping two bad ones in the first nine. The team won <b>' +
      num(report.wins) +
      ' of ' +
      num(report.attempts) +
      '</b> new trials. Its ' +
      num(report.unavailable) +
      ' unavailable pairs, ' +
      num(report.missing_detector_outputs) +
      ' missing detector responses and ' +
      num(report.late_outputs) +
      ' late replies still count.</p>' +
      bar('Learned policy · CPU sample', report.score, '#ff955f') +
      bar('Independent supply · exact limit', report.independent_supply_cap, '#91e2ff') +
      bar('Independent supply · CPU sample', m.audits.independent.score, '#91e2ff') +
      bar('Ordinary plan · CPU sample', m.audits.local.score, '#a4b1cd') +
      '<p>When the phase drift changed, the same frozen measurements scored ' +
      pct(m.transfer[3].frozen) +
      '. Learning from a new set of probe counts restored ' +
      pct(m.transfer[3].adapted) +
      '. These are expected scores in a simulator.</p>' +
      '<div class="actions">' +
      btn('memoryRun', 'Save example plan', 'download', 'secondary') +
      btn('movingClock', 'Try two moving clocks', 'arrow', 'subtle') +
      '</div></div>';
    $('ahead').value = leaked;
    $('ahead').oninput = (e) => {
      leaked = Number(e.target.value);
      fieldReadout();
    };
    fieldReadout();
  }
  function movingClock() {
    $('study').innerHTML =
      '<div class="workspace">' +
      card(
        'Two moving clocks',
        '<p>Each pilot gets a private bit at a different random beat. Both must reply immediately. Can one pair survive long enough to win?</p>' +
          range('beats', 'Possible beats', 16, 2, 64, 1, '') +
          range('tau', 'Coherence in beats', 100, 1, 2000, 1, '') +
          '<label class="checkRow"><input id="idealClock" type="checkbox" checked> Ideal storage and readout</label>' +
          '<p class="small">With noise enabled, contrast starts at 98%. Each half decays exponentially. Angle errors have a 0.03 radian standard deviation.</p>' +
          btn('fixedClock', 'One moving clock', 'back', 'subtle'),
      ) +
      card('The price of fixed timing', '<div id="clockRead"></div>') +
      '</div>' +
      '<div class="storyText"><h2>Two kinds of competition</h2><p>First, allow arbitrarily many independent quantum systems assigned to fixed beats. The pilots may keep only classical records between beats. The ceiling depends on how well one clock predicts the other.</p><p>Then imagine stronger devices that can solve the four-input game perfectly without sending a message. Assign one such device to each selected pair of beats. Each uncovered pair gets at most 75%. A staircase wiring reaches this bound exactly for every budget on the uniform clock. These devices are hypothetical.</p></div>';
    const refresh = () => {
      const k = +$('beats').value,
        tau = +$('tau').value,
        ideal = $('idealClock').checked,
        n = k * (k - 1);
      $('beatsOut').textContent = k;
      $('tauOut').textContent = tau;
      $('tau').disabled = ideal;
      let v = 0;
      for (let i = 0; i < k; i++)
        for (let j = 0; j < k; j++) if (i !== j) v += Math.exp(-(i + j) / tau);
      const q = 0.5 + (ideal ? 1 : (0.98 * Math.exp(-(0.03 ** 2)) * v) / n) / (2 * Math.SQRT2);
      const count = Math.max(0, Math.ceil((4 * q - 3) * n));
      const full = Math.floor(count / (k - 1)),
        tail = count % (k - 1);
      const cells = [];
      for (let i = 0; i < k; i++) {
        const len = i < full ? k : i === full && tail ? tail + Number(tail > full) : 0;
        for (let j = 0; j < k; j++) {
          const color = i === j ? '#465473' : j < len ? '#ff9964' : '#26354b';
          cells.push(
            '<rect x="' + j + '" y="' + i + '" width=".86" height=".86" fill="' + color + '"/>',
          );
        }
      }
      $('clockRead').innerHTML =
        bar('Stored pair', q, '#ff955f') +
        bar('Fixed quantum ceiling', Receiver.cap(k - 1), '#91e2ff') +
        '<div class="boxSchedule"><svg viewBox="0 0 ' +
        k +
        ' ' +
        k +
        '" role="img" aria-label="' +
        count +
        ' preassigned links on a ' +
        k +
        ' by ' +
        k +
        ' clock">' +
        cells.join('') +
        '</svg><div><div class="figure">' +
        num(count) +
        '</div><p class="small">' +
        (count === 0
          ? 'Ordinary instructions already match or beat the stored pair.'
          : 'Minimum number of fixed, hypothetical non-signalling links needed to match or exceed this score. Grey same-beat links are free.') +
        '</p></div></div>';
    };
    for (const [key, value] of [
      ['beats', 16],
      ['tau', 100],
    ]) {
      $(key).value = value;
      $(key).oninput = refresh;
    }
    $('idealClock').checked = true;
    $('idealClock').onchange = refresh;
    refresh();
  }
  function importProbes() {
    modal(
      'Calibrate a receiver',
      '<p>Choose a Blackout calibration JSON file. Every slot needs positive and reversed match counts for ZZ, ZX, XZ and XX. The preview stays on this device.</p><input id="probeInput" type="file" accept=".json"><p id="probeError" role="alert"></p>' +
        btn('getProbes', 'Download sample', 'download', 'subtle'),
    );
    $('probeInput').onchange = async (e) => {
      try {
        const f = e.target.files[0];
        if (!f) return;
        if (f.size > 500000) throw Error('Use a file under 500 KB.');
        const raw = JSON.parse(await f.text()),
          parsed = Receiver.parse(raw);
        const policy = Receiver.optimize(parsed);
        calibration = raw;
        sweep = parsed;
        schedule = policy;
        fitted = true;
        leaked = 0;
        $('dialog').close();
        links();
      } catch (e) {
        $('probeError').textContent =
          e instanceof SyntaxError || e instanceof TypeError
            ? 'Invalid calibration. Check the sample structure.'
            : e.message;
      }
    };
  }
  let processor = 'fez',
    trainingWorld = 'selective',
    transfer = null;
  function deviceView() {
    const programs = Records.detectors.series;
    const train = programs[processor + '_roundrobin'];
    const hold = programs[processor + '_blocked_static'];
    const world = trainingWorld === 'selective' ? Records.selective.full.matrix : matrix;
    const model = F.wire(world, train.data);
    const seen = F.playProgram(world, hold.data, model.controllers);
    const classical = F.classical(world),
      cap = classical.won / classical.total;
    transfer = {
      world,
      training: train.data,
      held: hold.data,
      training_score: model.training,
      controllers: model.controllers,
      tried: model.tried,
      evaluation: seen,
      classical: cap,
      evidence:
        'Retrospective projection from published count tables, with a shared output sign flip. No new job.',
    };
    const describe = ([index, sign]) =>
      index === -1 ? (sign === 1 ? 'Hold +' : 'Hold −') : (sign < 0 ? 'Flip ' : 'Read ') + index;
    const local = hold.frame.local;
    const tabs = [
      ['fez', 'Fez · 0 / 1'],
      ['torino', 'Torino · 40 / 41'],
    ]
      .map(
        ([k, t]) =>
          '<button data-act="deviceName" data-device="' +
          k +
          '" aria-pressed="' +
          (processor === k) +
          '">' +
          t +
          '</button>',
      )
      .join('');
    const rules = model.controllers
      .map(
        (tab, i) =>
          '<div><h3 class="' +
          (i ? 'warm' : 'cool') +
          '">' +
          names[i] +
          '</h3>' +
          tab.map((v, j) => '<span>' + cue(j, 17) + describe(v) + '</span>').join('') +
          '</div>',
      )
      .join('');
    const win = seen > cap + 1e-12;
    const decision = win
      ? 'The frozen wiring clears the classical limit.'
      : Math.abs(seen - cap) < 1e-12
        ? 'The shared plan suffices.'
        : 'The calibration did not transfer.';
    return (
      '<section class="discovery"><div><span class="kicker">Published IBM processor counts · 98,304 shots</span>' +
      '<h2>Does the plan survive a different schedule?</h2><p>Fit a local response on interleaved settings. Freeze it, then evaluate on the separately recorded blocks. Each pilot can ignore the device on any signal.</p></div>' +
      '<div class="segments">' +
      tabs +
      '</div></section><div class="workspace">' +
      card(
        'Program the pilots',
        '<div class="segments"><button data-act="quietProbe" aria-pressed="' +
          (trainingWorld === 'selective') +
          '">Quiet channel</button><button data-act="myProbe" aria-pressed="' +
          (trainingWorld !== 'selective') +
          '">My workshop</button></div>' +
          '<p>' +
          (trainingWorld === 'selective'
            ? 'A heavy channel is easy to save with ordinary instructions. Only the lighter routes are in conflict.'
            : 'We are using the matrix currently open in your workshop.') +
          '</p>' +
          '<div class="timePolicy">' +
          rules +
          '</div><p class="small">Read measures the indicated setting. Flip reverses its output. Hold sends a fixed response. The optimizer covers ' +
          num(model.tried) +
          ' joint programs with exact best responses.</p>' +
          '<div class="actions">' +
          btn('probeWorld', 'See this world', 'forge') +
          btn('saveTransfer', 'Export wiring', 'download', 'subtle') +
          '</div>',
      ) +
      card(
        decision,
        bar('Best ordinary plan', cap, '#91e2ff') +
          bar('Interleaved · fit', model.training, '#a4b1cd') +
          bar('Blocked · frozen', seen, '#ff955f') +
          '<div class="verdict"><span>Projected change</span><b>' +
          signed(100 * (seen - cap), 3) +
          ' pts</b></div>' +
          '<p>' +
          (local
            ? 'This four-setting table has a shared-coin simulation once both outcomes have been flipped by the same fair sign. That model cannot help on any mission.'
            : 'A suitable choice of signs violates the classical four-setting inequality in this table. That does not guarantee a gain in every world.') +
          '</p>' +
          '<div class="actions">' +
          btn('showCal', 'Inspect the data', 'lab') +
          btn('saveCal', 'Save counts', 'download', 'subtle') +
          '</div>',
      ) +
      '</div><p class="credit">Pal et al. · Fez and Torino research data · 2025. This reuses averaged products from individual chips after symmetrizing the outputs. Settings were scheduled. A change in response could reflect drift. No isolated, timed game ran on either chip.</p>'
    );
  }
  Object.assign(handlers, {
    deviceName: (b) => {
      processor = b.dataset.device;
      hardware();
    },
    quietProbe: () => {
      trainingWorld = 'selective';
      hardware();
    },
    myProbe: () => {
      trainingWorld = 'workshop';
      hardware();
    },
    probeWorld: () => {
      if (trainingWorld === 'selective') update(Records.selective.full.matrix, 'Quiet channel');
      go('forge');
    },
    detectors: () => {
      trainingWorld = 'workshop';
      installTab('hardware');
    },
    saveTransfer: () => download('blackout-device.json', transfer),
    saveCal: () => download('instrument.json', transfer.held),
    showCal: () => {
      const f = Records.detectors.series[processor + '_blocked_static'];
      const pair = (v) => Number(v.split('/')[0]) / Number(v.split('/')[1] || 1);
      const table = (p) => p.map((v) => (v > 0 ? '+' : '−')).join(' ');
      modal(
        'The four recorded settings',
        '<p>Entries are equal outcomes out of 6,144 unfiltered shots for each setting pair. We reverse a single output sign for the anticorrelated measurements.</p>' +
          '<div class="tableScroll"><table class="metrics"><thead><tr><th>Setting</th><th>Interleaved</th><th>Blocked</th></tr></thead><tbody>' +
          ['00', '01', '10', '11']
            .map(
              (s, j) =>
                '<tr><td>' +
                s +
                '</td><td>' +
                num(transfer.training.same[j]) +
                '</td><td>' +
                num(transfer.held.same[j]) +
                '</td></tr>',
            )
            .join('') +
          '</tbody></table></div><p>Blocked table · best four-setting score ' +
          pct(pair(f.frame.best_score), 3) +
          '. The classical limit is 75%.</p>' +
          (f.frame.local
            ? '<p>Sample one of these local response tables using the stated frequencies. Apply a shared fair sign to both results. This reproduces all four symmetrized distributions exactly.</p>' +
              '<div class="tableScroll"><table class="metrics"><thead><tr><th>Nova</th><th>Sol</th><th>Probability</th></tr></thead><tbody>' +
              f.frame.mixture
                .map(
                  (p) =>
                    '<tr><td>' +
                    table(p.left) +
                    '</td><td>' +
                    table(p.right) +
                    '</td><td>' +
                    p.probability +
                    '</td></tr>',
                )
                .join('') +
              '</tbody></table></div>'
            : '<p>Any shared-coin model must miss one of four equal-weight crossings. This table lies outside that model. Independence and timing would need separate checks.</p>') +
          btn('close', 'Close', 'check', 'primary'),
      );
    },
  });

  function hardware() {
    const z = Records.zurich;
    const corr = z.counts.map(([a, b, c, d]) => (a + d - b - c) / (a + b + c + d));
    const S = corr[0] - corr[1] + corr[2] + corr[3];
    const shots = z.counts.flat().reduce((a, b) => a + b, 0);
    $('study').innerHTML =
      '<div class="claim"><span class="kicker">Published hardware · Zurich 2023</span><h2>' +
      num(shots) +
      ' trials on superconducting qubits</h2><p>We recomputed the score from four published count tables. This hardware experiment predates Blackout. No new processor job ran.</p></div>' +
      '<div class="workspace">' +
      card(
        'Recompute the score',
        '<div class="tableScroll"><table class="metrics"><thead><tr><th>Inputs</th>' +
          z.outcomes.map((x) => '<th>' + x + '</th>').join('') +
          '</tr></thead><tbody>' +
          z.counts
            .map(
              (r, i) =>
                '<tr><td>' +
                z.settings[i] +
                '</td>' +
                r.map((n) => '<td>' + num(n) + '</td>').join('') +
                '</tr>',
            )
            .join('') +
          '</tbody></table></div>' +
          '<p>For each row, subtract opposite outcomes from equal outcomes and divide by the row total. Subtract the second row’s result from the sum of the others.</p><div class="verdict">Bell statistic S <b>' +
          S.toFixed(5) +
          '</b></div>' +
          btn('hardwareData', 'Save counts', 'download'),
      ) +
      card(
        'Uniform setting score',
        bar('Classical limit', 0.75, '#a5b7d4') +
          bar('Published data', 0.5 + S / 8, '#ff955f') +
          bar('Ideal pair', 0.5 + Math.SQRT2 / 4, '#91e2ff') +
          '<p>A win requires equal outputs except on input 01. We weight the four settings equally. The first mission uses the same rule after swapping Nova’s signal labels.</p>' +
          '<p class="small">Storz et al., Nature 2023, DOI 10.1038/s41586-023-05885-0. Counts from the ETH thesis, Table 5.5. Source links are in the saved file.</p>',
      ) +
      '</div>' +
      deviceView() +
      '<div class="storyText"><h2>Take a mission to a processor</h2><p>The source package includes a circuit exporter and shot ledger. A single chip can test the rotations and readout. Testing remote isolation also requires separately controlled stations, independent settings and verified timing.</p></div>';
  }
  function presets() {
    modal(
      'Load a world',
      '<div class="missionList">' +
        missions
          .slice(0, 4)
          .map(
            (m, i) =>
              '<button data-act="preset" data-i="' +
              i +
              '"><strong>' +
              m.name +
              '</strong>' +
              m.m.length +
              ' × ' +
              m.m[0].length +
              icon('arrow') +
              '</button>',
          )
          .join('') +
        '</div>',
    );
  }
  function importWorld() {
    modal(
      'Load a world',
      '<p>Open a world or a proof. We read the integer matrix and recompute both limits locally.</p><input type="file" id="worldFile" accept=".json"><p id="ioError" role="alert"></p>' +
        btn('loadsaved', 'Open last local save', 'again'),
    );
    $('worldFile').onchange = async (e) => {
      try {
        const f = e.target.files[0];
        if (!f) return;
        if (f.size > 200000) throw Error('World files must be smaller than 200 KB.');
        const data = JSON.parse(await f.text());
        update(data.matrix ?? data, 'Imported world');
        $('dialog').close();
        workshop();
      } catch {
        $('ioError').textContent =
          'Invalid world. Use a rectangular matrix up to 6 × 6 with integer weights between −99 and 99.';
      }
    };
  }
  function launch() {
    prepare(-1, {
      name: 'Custom world',
      m: matrix.map((r) => r.slice()),
      tone: 'halo',
      note: 'Match on positive routes. Split on negative ones. Inspect the crossings before launch.',
    });
    go('play');
  }
  function startSearch() {
    searchSeed = (searchSeed + 199) >>> 0;
    search = F.evolve(searchSeed);
    update(search.hot.m, 'Search ' + searchSeed);
    if (mode === 'lab') {
      tab = 'switch';
      lab();
    } else workshop();
  }
  function installTab(k) {
    tab = k;
    go('lab');
  }
  Object.assign(handlers, {
    listenAt: (b) => {
      const j = Number(b.dataset.id);
      if (!sweep.some((r) => r.ok && r.j === j)) return;
      const ns = schedule.slots.includes(j)
        ? schedule.slots.filter((t) => t !== j)
        : [...schedule.slots, j];
      if (!ns.length) return toast('Keep one slot open for Sol.');
      schedule = Receiver.optimize(sweep, ns);
      fitted = false;
      fieldReadout();
      $('slot' + j).focus({ preventScroll: true });
    },
    resetClock: () => {
      schedule = Receiver.optimize(sweep, [sweep.find((r) => r.ok).j]);
      fitted = false;
      fieldReadout();
    },
    fitClock: () => {
      schedule = Receiver.optimize(sweep);
      fitted = true;
      fieldReadout();
      toast('Fitted one early table and ' + schedule.slots.length + ' receiver settings.');
    },
    memoryProof: () =>
      modal(
        'Why a fresh stream has a limit',
        '<p>Nova answers once. Sol can remember earlier readings but must give up each qubit when its slot ends. His fresh systems are independent across slots.</p><p>Across all possible deadlines, their total improvement over ordinary play cannot exceed the bonus from one perfectly timed pair. The proof separates Nova’s measurement into independent contributions for each arrival.</p><p>With eight equal chances, the most a fresh stream can earn is 75% plus one eighth of that 10.355-point bonus. Measuring a perfect pair in the first slot achieves it. If the call comes later, Sol saves a fixed reading from that first pair.</p><p>Knowing the time early, rerouting a share on demand or keeping quantum memory changes the rules. The full proof is in <code>docs/memory.md</code> in the source.</p>',
      ),
    memoryRun: () => download('blackout-memory-plan.json', Records.memory.plan),
    loadProbes: importProbes,
    getProbes: () => download('blackout-calibration.json', Records.memory.calibration),
    resetProbes: () => {
      if (calibration === Records.memory.calibration) return handlers.getProbes();
      calibration = Records.memory.calibration;
      sweep = Receiver.parse(calibration);
      schedule = Receiver.optimize(sweep, [sweep.find((r) => r.ok).j]);
      fitted = false;
      leaked = 0;
      links();
    },
    receiverPreview: () =>
      download('blackout-receiver.json', {
        format: 'blackout.memory-preview/1',
        calibration,
        uniform: true,
        leak: leaked / 100,
        ...schedule,
        cap: Receiver.cap(schedule.slots.length, leaked / 100),
        angles: 'radians from Z toward X',
        use: 'Exploratory preview. Freeze a separate CLI plan for a new trial.',
      }),
    fixedClock: () => {
      links();
      $('study').scrollIntoView?.({ block: 'start' });
    },
    movingClock: () => {
      movingClock();
      $('study').scrollIntoView?.({ block: 'start' });
    },
    timingLab: () => installTab('time'),
    playBonus: () => {
      go('play');
      forecast(true);
    },
    saveBonus: () => download('blackout-forecast.json', Records.contrarian),
    study: (b) => installTab(b.dataset.id),
    pairLab: () => installTab('pair'),
    switchLab: () => installTab('switch'),
    cell: (b) => {
      pick = [+b.dataset.i, +b.dataset.j];
      workshop();
      document.querySelector('.editable button[aria-pressed="true"]').focus({ preventScroll: true });
    },
    kind: (b) => {
      const w = Math.abs(matrix[pick[0]][pick[1]]) || 1;
      setCell([w, -w, 0][+b.dataset.k]);
    },
    undo: () => {
      if (lastWorld) {
        update(lastWorld.m, lastWorld.name);
        workshop();
      }
    },
    opt: () => {
      const o = F.optimize(matrix, 12, 450, 314);
      tuner = [o.left, o.right];
      roll = null;
      pairLab();
      toast('Trained two local measurement tables.');
    },
    scramble: () => {
      tuner = tuner.map((r) => r.map(() => Math.PI * (Math.random() * 2 - 1)));
      roll = null;
      pairLab();
    },
    sample: () => {
      roll = F.simulate(matrix, { left: tuner[0], right: tuner[1] }, 4096, vis, ++run);
      updatePair();
    },
    saveRoll: () => download('blackout-counts.json', { matrix, angles: tuner, ...roll }),
    tryhot: () => {
      update(search?.hot.m || Records.hot.matrix, 'Crossing B');
      go('forge');
    },
    trycold: () => {
      update(search?.cold.m || Records.cold.matrix, 'Crossing A');
      go('forge');
    },
    switchdata: () =>
      download('blackout-switch.json', {
        cold: search?.cold.witness || Records.cold,
        hot: search?.hot.witness || Records.hot,
      }),
    savePulse: () => download('blackout-two-beats.json', Records.pulses),
    hardwareData: () => download('zurich-counts.json', Records.zurich),
    proof: () => {
      if (report.witness) download('blackout.witness.json', report.witness);
    },
    presets,
    preset: (b) => {
      const p = missions[+b.dataset.i];
      update(p.m, p.name);
      $('dialog').close();
      workshop();
    },
    saveworld: () => {
      storeLocal('world', matrix);
      download('blackout-world.json', { format: 'blackout.world/1', matrix });
    },
    loadworld: importWorld,
    loadsaved: () => {
      try {
        update(readLocal('world', null), 'Saved world');
        $('dialog').close();
        workshop();
      } catch {
        $('ioError').textContent = 'No valid local world yet. Save one in the workshop first.';
      }
    },
    hunt: startSearch,
    launchworld: launch,
  });
  function view(where) {
    if (where === 'forge') workshop();
    if (where === 'lab') lab();
    if (where === 'dispatch') dispatchView();
  }
  function openMission(m, title) {
    update(m, title);
    installTab('pair');
  }
  window.Research = { view, openMission };
  let ceiling = null;
  function networkProof(patch) {
    ceiling = Mesh.capacity(trace, meshReport, patch);
    if (!ceiling) return toast('A message can change this decision.');
    const r = ceiling;
    const rows = r.contexts
      .map((g, index) => {
        const key = (v) => (v === 3 ? '–' : v + 1);
        return (
          '<tr><td>' +
          key(g.code >> 2) +
          ' / ' +
          key(g.code % 4) +
          '</td><td>' +
          num(g.paired) +
          '</td><td>' +
          num(g.local) +
          '</td><td>' +
          num(g.feasible, 3) +
          '</td><td>' +
          signed(g.netBeforeOffer, 2) +
          '</td><td>' +
          btn(
            'contextProof',
            '',
            'download',
            'icononly',
            'aria-label="Save proof for group ' +
              g.code +
              '" data-i="' +
              index +
              '" ' +
              (g.proof ? '' : 'disabled'),
          ) +
          '</td></tr>'
        );
      })
      .join('');
    modal(
      'Hindsight · ' + (patch === 'as built' ? 'original network' : 'swap ' + patch),
      '<p>Give both teams the entire test distribution in advance, while hiding current remote arrivals. Every row fixes the last shared pair of classes. A dash means no earlier launch.</p>' +
        '<div class="callout"><b>' +
        num(r.local) +
        ' local misses</b> &nbsp;·&nbsp; ' +
        num(r.possible, 4) +
        ' achievable with ideal pairs.<br>At your budget, gating these fitted strategies could save <b>' +
        num(r.net, 4) +
        '</b> net launches against that local plan.</div>' +
        '<div class="tableScroll"><table class="metrics"><thead><tr><th>Earlier</th><th>Paired</th><th>Local</th><th>Ideal</th><th>Δ*</th><th>Proof</th></tr></thead><tbody>' +
        rows +
        '</tbody></table></div>' +
        '<p class="small">* Savings per context with your contrast and use price, before supply and offer fees. This is a hindsight estimate, independent of the trained result. For this wiring, even unrestricted quantum strategies in the snapshot model miss at least ' +
        (Math.floor(r.minimum * 10000) / 10000).toFixed(4) +
        ' launches in expectation.</p>' +
        '<div class="actions">' +
        btn('capacityData', 'Save all proofs', 'download') +
        btn('close', 'Close', null, 'primary') +
        '</div>',
      'large',
    );
  }
  Object.assign(handlers, {
    capacityBase: () => networkProof('as built'),
    capacityEdit: () => networkProof(meshReport.classical.patch),
    contextProof: (b) => download('blackout-context.json', ceiling.contexts[+b.dataset.i].proof),
    capacityData: () =>
      download('blackout-capacity.json', { assumptions: meshReport.device, result: ceiling }),
  });
  function inputNumber(k) {
    const e = $(k),
      v = Number(e.value);
    if (e.value === '' || !Number.isFinite(v) || v < Number(e.min) || v > Number(e.max))
      throw Error(
        'Enter a value from ' +
          e.min +
          ' to ' +
          e.max +
          ' for ' +
          e.parentElement.parentElement.firstChild.textContent +
          '.',
      );
    return v;
  }
  let comparison = null;
  function liveDetails(data) {
    const r = data.live;
    if (r.protocol === 'current-message')
      return '<p>A timely message removes contention. Both teams can use it.</p>';
    const context = data.history;
    const better = r.misses < r.frozen;
    const armNames = {
      frozen: 'Frozen',
      class: 'Class only',
      private: 'Private memory',
      delayed: 'Delayed classes',
      last_pair: 'Last settled pair',
      second_phase: 'Subsecond timing',
      epoch: 'Hour',
    };
    const rows = Object.entries(r.arms)
      .map(
        ([key, row]) =>
          '<tr><td>' +
          armNames[key] +
          '</td><td>' +
          num(row.loss, 2) +
          '</td><td>' +
          num(row.best) +
          '</td><td>' +
          pct(r.final_weights[key], 1) +
          '</td></tr>',
      )
      .join('');
    return (
      '<div class="liveCall"><div><span class="kicker">Old messages only · no entanglement</span>' +
      '<h2>' +
      (better ? 'Learning from old messages pays.' : 'The frozen plan does better.') +
      '</h2>' +
      '<p>The selected plan on ' +
      (r.patch === 'as built' ? 'the original network' : 'the network with swap ' + r.patch) +
      ' misses <b>' +
      num(r.frozen) +
      '</b>. A controller that updates as messages arrive averages <b>' +
      num(r.misses, 2) +
      '</b>. This comparison leaves a settlement block before both cuts.</p></div>' +
      '<div class="stat"><strong>' +
      signed(r.saved) +
      '</strong><span>Launches saved</span></div></div>' +
      '<p>Every frame, shared random numbers choose both local tables before either dispatcher learns the other’s class. A message from frame 1 first affects frame ' +
      num(1 + r.lag) +
      '. The mixture updates across ' +
      num(r.paired) +
      ' simultaneous launches. Other frames have no collision loss.</p>' +
      '<details><summary>Inspect the delayed learner</summary><p>Each row is one component by itself. Hindsight is the best fixed table per context given the test mix. The last column is the weight after all pending labels arrive. The ensemble changes its weights throughout the run.</p>' +
      '<div class="tableScroll"><table class="metrics"><thead><tr><th>Information</th><th>Misses</th><th>Hindsight</th><th>Final share</th></tr></thead><tbody>' +
      rows +
      '</tbody></table></div>' +
      '<p>The bound for the ideal update rule is ' +
      (Math.ceil(r.guarantee * 100) / 100).toFixed(2) +
      ' expected misses on this sequence. It charges for ' +
      num(r.unsettled_pairs) +
      ' outstanding feedback events across predictions. This is a mathematical performance bound, independent of future traffic estimates.</p></details>' +
      (context
        ? '<details><summary>Give both teams the same memory</summary>' +
          '<p>Change the public cue to the last simultaneous pair of requests whose messages have arrived. Fix a table for every such cue. The private information remains each dispatcher’s class and prior busy bit.</p>' +
          '<div class="tableScroll"><table class="metrics"><thead><tr><th>Same information</th><th>Misses</th></tr></thead><tbody>' +
          '<tr><td>Validation-selected local</td><td>' +
          num(context.local) +
          '</td></tr>' +
          '<tr><td>Rule that protects repeat callers</td><td>' +
          num(context.anchor) +
          '</td></tr>' +
          '<tr><td>Best local in hindsight</td><td>' +
          num(context.hindsight) +
          '</td></tr>' +
          '<tr><td>Ideal quantum lower bound</td><td>' +
          (Math.floor(context.ideal * 10000) / 10000).toFixed(4) +
          '</td></tr>' +
          '<tr><td>Noisy one-pair lower bound</td><td>' +
          (Math.floor(context.noisy * 10000) / 10000).toFixed(4) +
          '</td></tr>' +
          '</tbody></table></div><p>The last three rows are hindsight limits. Each pilot may choose when to use the pair based on its own type. At 92.23185% effective contrast, two offers per second and fees of 0.0002 per offer and per use, no net saving is possible over the local optimum for this observation model.</p></details>'
        : '') +
      '<p class="small">This is a separate 500 µs launch benchmark. It uses more history than the snapshot above. Its results do not share the snapshot’s hindsight floor.' +
      (r.late_update ? ' Another message could arrive during the launch allowance.' : '') +
      '</p>'
    );
  }
  function streamAction() {
    const bundled = trace === Records.trace ? 'azure' : trace === Records.llm ? 'llm' : null;
    const key = (patched) => bundled + '_' + (patched ? 'swapped' : 'fixed');
    const box = $('liveOutput');
    box.innerHTML = '<p role="status">Replaying settled announcements…</p>';
    const original = trace;
    const swapped = allow;
    setTimeout(() => {
      if (trace !== original || $('liveOutput') !== box) return;
      try {
        const value = bundled ? Records.controller[key(swapped)] : Mesh.live(trace, swapped);
        comparison = { live: value, history: bundled ? Records.history[key(swapped)] : undefined };
        box.innerHTML =
          liveDetails(comparison) +
          '<div class="actions">' +
          btn('downloadLive', 'Save delayed comparison', 'download') +
          '</div>';
      } catch (e) {
        box.textContent = e.message;
      }
    }, 40);
  }
  Object.assign(handlers, {
    streamAction,
    downloadLive: () => download('blackout-learning.json', comparison),
  });

  function dispatchView() {
    const d = device,
      r = meshReport,
      t = r.test,
      c = r.classical,
      h = r.hybrid;
    const benefit = r.net > 0,
      baseline = trace === Records.trace;
    const isLLM = trace === Records.llm;
    const action =
      btn('useAzure', 'Functions', null, baseline ? 'primary' : 'secondary') +
      btn('useLLM', 'Inference', null, isLLM ? 'primary' : 'secondary') +
      btn('importTrace', 'Import CSV', 'down') +
      btn('report', 'Save report', 'download');
    const rows = r.candidates
      .map(
        (a) =>
          '<tr><td>' +
          a.patch +
          '</td><td>' +
          num(a.validation) +
          '</td><td>' +
          num(a.test) +
          '</td><td>' +
          num(a.with_pair.misses, 2) +
          '</td><td>' +
          num(a.empirical_floor) +
          '</td></tr>',
      )
      .join('');
    const raw = r.candidates[0];
    const controls =
      input('supply', 'Available pairs / s', d.supply_hz, 0, 100000, 0.5) +
      input('price', 'Cost per used pair', d.price, 0, 100, 0.0001) +
      input('fees', 'Fee per offered pair', d.offer_price, 0, 100, 0.0001) +
      input('v0', 'Initial contrast', Math.round(d.visibility * 1e4) / 100, 0, 100, 1, '%') +
      input('readout', 'Bit error per pilot', Math.round(d.readout * 1e4) / 100, 0, 50, 0.1, '%') +
      input('hold', 'Storage', d.hold_us, 0, 1e10, 1, 'µs') +
      input('coherence', 'Coherence', d.coherence_us, 0.001, 1e10, 1, 'µs') +
      input('launch', 'Base launch', d.launch_us, 0, 1e10, 10, 'µs') +
      input('measure', 'Extra pair latency', d.measure_us, 0, 1e10, 10, 'µs');
    const data =
      '<label class="checkRow"><input id="patch" type="checkbox" ' +
      (allow ? 'checked' : '') +
      '> Allow one physical crossover swap</label>' +
      '<label class="checkRow"><input id="settle" type="checkbox" ' +
      (r.fit_guard_blocks ? 'checked' : '') +
      '> Drop one block for message settlement</label>' +
      controls +
      '<p class="small">Prices are in missed-launch equivalents. An active stream charges the offer fee even when a pair goes unused. Gated offers can be wasted on empty launches.</p>' +
      '<div id="replayError" role="alert"></div><div class="actions">' +
      btn('replay', 'Run replay', 'go', 'primary') +
      btn('defaultDevice', 'Reset', 'again', 'subtle') +
      '</div>';
    const headline = r.can_wait
      ? 'A message wins.'
      : r.late_update
        ? 'A stronger baseline is needed.'
        : r.available_fraction === 0
          ? 'Leave pairs off.'
          : !h.pairs
            ? c.patch === 'as built'
              ? 'Keep the local plan.'
              : 'Change the wiring.'
            : benefit
              ? 'Check the saving.'
              : 'Stay classical.';
    const text = r.can_wait
      ? 'The current message can arrive before the launch deadline. A central choice removes every collision.'
      : r.late_update
        ? 'An extra frame can arrive between the initial snapshot and the deadline. The comparison cannot settle whether a pair helps.'
        : 'Validation chose ' +
          (c.patch === 'as built' ? 'the original wiring' : 'the swap at ' + c.patch) +
          ' with the ' +
          c.policy +
          ' policy. ' +
          (h.pairs
            ? r.net_vs_floor > 0
              ? 'The hybrid clears even the local hindsight benchmark for this information model.'
              : 'The hybrid does not clear the stronger hindsight benchmark.'
            : 'The selected hybrid uses no entangled pairs.');
    const intro =
      '<div class="claim dispatchClaim"><div><span class="kicker">' +
      esc(loaded) +
      '</span><h2>' +
      headline +
      '</h2><p>' +
      text +
      '</p></div>' +
      '<div class="stat"><strong>' +
      num(t.bundles) +
      '</strong><span>Test launches</span></div><div class="stat"><strong>' +
      num(t.paired) +
      '</strong><span>Simultaneous</span></div></div>';
    const testRows = [
      ['Classical as built', r.can_wait ? 0 : raw.test],
      ['Selected classical', c.misses],
      ['Selected hybrid', h.misses],
      ['Local hindsight floor', c.empirical_floor],
    ];
    const scale = Math.max(1, ...testRows.map((x) => x[1]));
    const plots = testRows
      .map(
        ([k, y], i) =>
          '<div class="barRow"><div><span>' +
          k +
          '</span><b>' +
          num(y, 2) +
          '</b></div><div class="track"><i style="width:' +
          (100 * y) / scale +
          '%;background:' +
          (i === 2 ? '#ff955f' : '#8bdafa') +
          '"></i></div></div>',
      )
      .join('');
    const figures =
      plots +
      '<div class="verdict"><span>Net launches saved by hybrid</span><b>' +
      signed(r.net) +
      '</b></div>' +
      '<p>Offers <strong>' +
      num(h.offers, 1) +
      '</strong> · Used <strong>' +
      num(h.pairs, 1) +
      '</strong> · Both active <strong>' +
      num(h.paired_uses, 1) +
      '</strong> · Effective contrast <strong>' +
      pct(r.contrast, 1) +
      '</strong></p>' +
      '<p class="small">The hybrid may retain the local plan. The hindsight floor optimizes after seeing the test distribution and is unavailable at launch. Unrestricted rewiring can always avoid every conflict in this mesh.</p>' +
      (baseline && d.launch_us <= 4000 && !r.can_wait
        ? '<div class="callout">With original wiring and this observation model, even perfect quantum control misses at least <b>' +
          (Math.floor(Records.floors.original * 100) / 100).toFixed(2) +
          '</b> launches in expectation. A classical swap reaches <b>' +
          Records.dispatch.classical.misses +
          '</b>.</div>'
        : isLLM
          ? '<div class="callout">An ideal strategy fit in hindsight on the original wiring reaches 19.96 expected misses. The selected classical patch had ' +
            Records.llmReport.classical.misses +
            '. With the same hindsight, classical routing on that patch reaches 15.</div>'
          : '') +
      (!r.can_wait && !r.late_update
        ? '<div class="actions">' +
          btn('capacityBase', 'Original limits', 'lab') +
          (c.patch === 'as built' ? '' : btn('capacityEdit', 'Swap limits', 'lab')) +
          '</div>'
        : '') +
      '<details><summary>What was simulated?</summary><p>Each active ingress must launch one batch per window. Two requests can contend for the same lane at a crossing. A collision delays one batch past the deadline. The classes and topology are hypothetical. The counts use ' +
      (baseline
        ? 'real Azure arrivals with modified timestamps.'
        : isLLM
          ? 'the Azure inference code and conversation traces.'
          : 'your local arrival file.') +
      '</p><p>Each dispatcher knows the current class, whether its own previous frame was busy, and both classes from ' +
      trace.lag +
      ' frames ago. The policy can also wait if a current message arrives in time.</p></details>';
    out.innerHTML =
      header(
        'Dispatch replay',
        'Which matters more here, a pair, a message or one change to the network?',
        action,
      ) +
      intro +
      '<div class="runInfo"><span>' +
      num(trace.events) +
      ' arrivals</span><span>' +
      trace.frame_ms +
      ' ms frame</span><span>' +
      trace.deadline_ms +
      ' ms deadline</span><span>' +
      trace.delay_ms +
      ' ms message</span><span>' +
      r.split.join(' / ') +
      ' ' +
      (baseline ? 'days' : 'blocks') +
      ' train / validate / test</span><span>' +
      (r.fit_guard_blocks ? '1 block held back at both cuts' : 'Offline · no gap') +
      '</span></div>' +
      '<div class="workspace reverse">' +
      card('Missed launch deadlines', figures) +
      card('Hardware budget', data) +
      '</div>' +
      '<section class="module allCandidates"><div class="moduleTitle"><h2>What can an old message teach?</h2>' +
      btn('streamAction', 'Compare the learner', 'go', 'secondary') +
      '</div><div id="liveOutput"><p>The snapshot uses a fixed table. Challenge it with a controller that can learn from late messages. It never sees a current remote class. ' +
      (baseline || isLLM
        ? 'Open the independently checked benchmark for this dataset.'
        : 'Replay your local CSV in chronological order.') +
      '</p></div></section>' +
      '<section class="module allCandidates"><h2>Every allowed wiring change</h2><p>Each row shows what happens if that swap is the only one available. The pair column forces the trained pair gate where eligible. The selected hybrid above may turn it off on validation. These rows use the frame-start snapshot.</p>' +
      '<div class="tableScroll"><table class="metrics"><thead><tr><th>Swap</th><th>Validation</th><th>Test local</th><th>Test with gate</th><th>Hindsight floor</th></tr></thead><tbody>' +
      rows +
      '</tbody></table></div>' +
      '<p class="small">A launch miss is one late batch, independent of batch size. This is a modeled comparison. No live traffic is affected.</p></section>' +
      (baseline
        ? '<p class="credit">Derived from the Microsoft Azure Functions Invocation Trace 2021 · CC BY 4.0 · Zhang et al., Faster and Cheaper Serverless Computing on Harvested Resources, SOSP 2021. Timestamps were modified by Microsoft. Ingress and class assignments are synthetic.</p>'
        : isLLM
          ? '<p class="credit">Adapted from the Microsoft Azure LLM inference trace 2023 · CC BY 4.0 · Patel et al., Splitwise, ISCA 2024. Traffic classes use training-prefix prompt lengths. No generated text or output length enters the policies.</p>'
          : '');
  }
  function refresh() {
    try {
      const d = {
        supply_hz: inputNumber('supply'),
        price: inputNumber('price'),
        offer_price: inputNumber('fees'),
        visibility: inputNumber('v0') / 100,
        readout: inputNumber('readout') / 100,
        hold_us: inputNumber('hold'),
        coherence_us: inputNumber('coherence'),
        launch_us: inputNumber('launch'),
        measure_us: inputNumber('measure'),
      };
      const patch = $('patch').checked;
      const trial = Mesh.replay(trace, d, patch, Mesh.fabric, Number($('settle').checked));
      device = d;
      allow = patch;
      meshReport = trial;
      dispatchView();
      toast('Replay complete · ' + num(trial.test.windows) + ' test windows');
    } catch (e) {
      $('replayError').textContent = e.message;
    }
  }
  function importTrace() {
    modal(
      'Replay your own traffic',
      '<p>Use a UTF-8 file up to 12 MB. Each event has an arrival time in milliseconds, side A or B, and class 0, 1 or 2. Keep it local. The first arrival determines the batch class.</p>' +
        '<pre>time_ms,side,class\n7,A,1\n13,B,0\n113,B,2</pre>' +
        '<input id="traceFile" type="file" accept=".csv,text/csv">' +
        input('frame', 'Window', 100, 1, 1e7, 1, 'ms') +
        input('delay', 'Message time', 230, 1, 1e7, 1, 'ms') +
        input('deadline', 'Deadline', 4, 1, 1e7, 1, 'ms') +
        '<p class="small">We use seven consecutive blocks. Every split needs at least one simultaneous launch. The raw file stays in memory only.</p>' +
        '<p id="ioError" role="alert"></p><div class="actions">' +
        btn('applyTrace', 'Load and run', 'go', 'primary') +
        btn('exampleTrace', 'Save example', 'download') +
        '</div>',
    );
  }
  async function applyTrace() {
    try {
      const file = $('traceFile').files[0];
      if (!file || file.size > 12e6) throw Error('Choose a CSV file smaller than 12 MB.');
      const text = await file.text(),
        frame = inputNumber('frame'),
        delay = inputNumber('delay'),
        deadline = inputNumber('deadline');
      const candidate = Mesh.parseCSV(text, frame, delay, deadline);
      const d = Mesh.replay(candidate, device, allow);
      trace = candidate;
      meshReport = d;
      loaded = 'Local file · ' + file.name.slice(0, 54);
      $('dialog').close();
      dispatchView();
    } catch (e) {
      $('ioError').textContent = e.message;
    }
  }
  Object.assign(handlers, {
    report: () => download('blackout-replay.json', meshReport),
    replay: refresh,
    importTrace,
    applyTrace,
    exampleTrace: () =>
      download(
        'blackout-example.csv',
        'time_ms,side,class\n' +
          Array.from(
            { length: 126 },
            (_, i) =>
              Math.floor(i / 2) * 100 +
              (i % 2 ? 13 : 7) +
              ',' +
              (i % 2 ? 'B' : 'A') +
              ',' +
              (i % 2 ? Math.floor(i / 6) % 3 : Math.floor(i / 2) % 3),
          ).join('\n') +
          '\n',
      ),
    useLLM: () => {
      trace = Records.llm;
      loaded = 'Code + conversation · 2023';
      device = { ...Mesh.defaultDevice };
      allow = true;
      meshReport = Records.llmReport;
      dispatchView();
    },
    useAzure: () => {
      trace = Records.trace;
      loaded = 'Azure Functions · 2021';
      device = { ...Mesh.defaultDevice };
      allow = true;
      meshReport = Records.dispatch;
      dispatchView();
    },
    defaultDevice: () => {
      device = { ...Mesh.defaultDevice };
      allow = true;
      meshReport = Mesh.replay(trace, device, allow);
      dispatchView();
    },
  });
})();
