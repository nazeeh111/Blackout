/* A second, in-browser implementation of the launch-window experiment. */
(function (host) {
  'use strict';
  const F = typeof module === 'undefined' ? host.Flight : require('./core.js');
  const zero = (n = 6) => Array.from({ length: n }, () => Array(n).fill(0));
  const sum = (v) => v.reduce((a, b) => a + b, 0);
  const defaultDevice = {
    visibility: 0.97,
    readout: 0.01,
    hold_us: 10,
    coherence_us: 1000,
    supply_hz: 2,
    launch_us: 500,
    measure_us: 40,
    price: 0,
    offer_price: 0,
  };
  const fabric = [
    [-1, 1, 1],
    [1, -1, 1],
    [1, 1, -1],
  ];
  function parseCSV(raw, frame = 100, delay = 230, deadline = 4, blocks = 7) {
    if (
      ![frame, delay, deadline, blocks].every((v) => Number.isInteger(v) && v > 0 && v <= 1e8) ||
      deadline > frame ||
      blocks > 128 ||
      blocks < 3
    )
      throw Error('Enter positive integer times and a deadline within one frame.');
    const lines = raw.trim().split(/\r?\n/);
    if (lines.shift() !== 'time_ms,side,class') throw Error('Header must be time_ms,side,class');
    if (!lines.length) throw Error('No events found.');
    const windows = new Map();
    let start = Infinity,
      stop = 0;
    lines.forEach((line, i) => {
      if (!/^(?:0|[1-9]\d*)(?:\.\d{1,3})?,[AB],[012]$/.test(line))
        throw Error('Check CSV line ' + (i + 2) + '. Use milliseconds, A or B, then 0, 1 or 2.');
      const [t, s, c] = line.split(','),
        time = Math.round(Number(t) * 1000);
      if (!Number.isSafeInteger(time) || time > 1e15) throw Error('Timestamp out of range.');
      const k = Math.floor(time / (frame * 1000));
      start = Math.min(k, start);
      stop = Math.max(k + 1, stop);
      if (!windows.has(k)) windows.set(k, [null, null]);
      const w = windows.get(k),
        side = s === 'A' ? 0 : 1;
      if (!w[side] || w[side][0] > time) w[side] = [time, Number(c)];
    });
    const n = stop - start,
      lag = Math.ceil(delay / frame);
    if (n < blocks) throw Error('Use at least ' + blocks + ' frames.');
    const hist = Array.from(
      { length: blocks },
      (_, i) =>
        new Map([[15 * 49 + 48, Math.ceil((n * (i + 1)) / blocks) - Math.ceil((n * i) / blocks)]]),
    );
    const pairs = [];
    const ticks = new Set(windows.keys());
    for (const t of windows.keys()) if (t + lag < stop) ticks.add(t + lag);
    for (const t of ticks) {
      const h = hist[Math.floor(((t - start) * blocks) / n)];
      h.set(783, h.get(783) - 1);
      const delayed = windows.get(t - lag);
      const g = 4 * (delayed?.[0]?.[1] ?? 3) + (delayed?.[1]?.[1] ?? 3);
      const now = windows.get(t),
        prev = windows.get(t - 1);
      const code = (s) => (now?.[s] ? 2 * now[s][1] + Number(Boolean(prev?.[s])) : 6);
      if (code(0) < 6 && code(1) < 6) pairs.push([t - start, g, code(0), code(1)]);
      const k = g * 49 + 7 * code(0) + code(1);
      h.set(k, (h.get(k) || 0) + 1);
    }
    return {
      format: 'blackout.windows/1',
      frame_ms: frame,
      delay_ms: delay,
      deadline_ms: deadline,
      lag,
      pairs: pairs.sort((a, b) => a[0] - b[0]),
      events: lines.length,
      windows: n,
      bundles: sum([...windows.values()].map((v) => v.filter(Boolean).length)),
      blocks: hist.map((h) =>
        [...h]
          .filter((x) => x[1])
          .sort((a, b) => a[0] - b[0])
          .map(([k, n]) => [Math.floor(k / 49), Math.floor((k % 49) / 7), k % 7, n]),
      ),
    };
  }
  function group(blocks, mesh) {
    const ms = Array.from({ length: 16 }, () => zero()),
      count = Array(16).fill(0);
    let paired = 0,
      bundles = 0;
    for (const block of blocks)
      for (const [g, i, j, w] of block) {
        count[g] += w;
        bundles += w * ((i < 6) + (j < 6));
        if (Math.max(i, j) < 6) {
          ms[g][i][j] += w * mesh[i >> 1][j >> 1];
          paired += w;
        }
      }
    return { ms, count, paired, bundles, windows: sum(count) };
  }
  function fit(ms) {
    const pooled = zero(),
      short = zero(3);
    for (const m of ms)
      for (let i = 0; i < 6; i++)
        for (let j = 0; j < 6; j++) {
          pooled[i][j] += m[i][j];
          short[i >> 1][j >> 1] += m[i][j];
        }
    const simple = response(short),
      memory = response(pooled),
      size = Math.max(1, F.weight(pooled));
    const prior = {
      left: simple.left.flatMap((x) => [x, x]),
      right: simple.right.flatMap((x) => [x, x]),
    };
    return [
      ['class only', ms.map(() => prior)],
      ['local memory', ms.map(() => memory)],
      [
        'history + prior',
        ms.map((m) => response(m.map((r, i) => r.map((x, j) => x * size + 64 * pooled[i][j])))),
      ],
      ['shared history', ms.map((m) => (F.weight(m) ? response(m) : prior))],
    ];
  }
  function loss(m, p) {
    return F.weight(m) - F.score(m, p.left, p.right);
  }
  function cost(ms, p) {
    return sum(ms.map((m, i) => loss(m, p[i])));
  }
  function measured(group, policy, plan, d, ratio, v) {
    let pairs = 0,
      saved = 0,
      pairedUses = 0;
    group.ms.forEach((m, g) => {
      const p = plan[g];
      if (!p) return;
      let l = 0;
      for (let i = 0; i < 6; i++)
        for (let j = 0; j < 6; j++) {
          const w = m[i][j];
          l += (Math.abs(w) - v * w * Math.cos(p.left[i] - p.right[j])) / 2;
        }
      saved += ratio * (loss(m, policy[g]) - l);
      pairs += ratio * group.count[g];
      pairedUses += ratio * F.weight(m);
    });
    const offers = plan.some(Boolean) ? ratio * group.windows : 0;
    const fees = pairs * d.price + offers * d.offer_price;
    return {
      pairs,
      paired_uses: pairedUses,
      offers,
      misses: cost(group.ms, policy) - saved,
      delta: saved,
      net: saved - fees,
      cost: fees,
    };
  }
  function replay(t, input = {}, allowPatch = true, net = fabric, guard = 0) {
    const d = { ...defaultDevice, ...input };
    if (
      !Object.values(d).every((x) => Number.isFinite(x) && x >= 0) ||
      d.readout > 0.5 ||
      d.visibility > 1 ||
      d.coherence_us <= 0
    )
      throw Error('Check contrast, readout, time and cost values.');
    const n = t.blocks.length,
      u = Math.max(1, Math.floor(n / 2)),
      v = Math.max(u + 1, Math.min(n - 1, Math.floor((5 * n) / 7)));
    if (!Number.isInteger(guard) || guard < 0 || guard >= Math.min(u, v - u))
      throw Error('Gap too large.');
    const frames = Math.min(
      ...[u, v].map((j) =>
        sum(
          t.blocks
            .slice(j - guard, j)
            .flat()
            .map((row) => row[3]),
        ),
      ),
    );
    if (guard && frames < t.lag) throw Error('Gap is shorter than the message delay.');
    const blocks = [t.blocks.slice(0, u - guard), t.blocks.slice(u, v - guard), t.blocks.slice(v)];
    const deadline = t.deadline_ms * 1000,
      delay = t.delay_ms * 1000,
      frame = t.frame_ms * 1000;
    if (d.launch_us > deadline) throw Error('The launch alone exceeds the deadline.');
    const wait = delay + d.launch_us <= deadline;
    const late = delay - (t.lag - 1) * frame + d.launch_us <= deadline && !wait;
    const ok = !wait && d.measure_us + d.launch_us <= deadline;
    const fraction = ok ? Math.min(1, (d.supply_hz * frame) / 1e6) : 0;
    const contrast = d.visibility * (1 - 2 * d.readout) ** 2 * Math.exp(-d.hold_us / d.coherence_us);
    let C = null,
      Q = null,
      info = null;
    const candidates = [];
    for (let k = -1; k < (allowPatch ? 9 : 0); k++) {
      const mesh = net.map((r) => r.slice());
      const patch = k < 0 ? 'as built' : 1 + Math.floor(k / 3) + ',' + (1 + (k % 3));
      if (k >= 0) mesh[Math.floor(k / 3)][k % 3] *= -1;
      const [train, val, test] = blocks.map((b) => group(b, mesh));
      if (!train.paired || !test.paired || !val.paired)
        throw Error(
          'Need simultaneous launches on both sides in every split. Use a longer trace or wider frames.',
        );
      info = { paired: test.paired, bundles: test.bundles, windows: test.windows };
      const models = fit(train.ms).map(([name, p]) => ({
        name,
        p,
        val: cost(val.ms, p),
        test: cost(test.ms, p),
      }));
      const model = models.reduce((a, b) => (a.val <= b.val ? a : b));
      const plan = train.ms.map((m, g) => {
        const mass = F.weight(m);
        if (!mass || !fraction) return null;
        const opt = F.optimize(m, 4, 95, 43 + g);
        return mass * (0.5 - contrast * (opt.q - 0.5)) + train.count[g] * d.price <
          mass - F.classical(m).won - 1e-8
          ? opt
          : null;
      });
      const candidate = measured(val, model.p, plan, d, fraction, contrast);
      const pair = measured(test, model.p, plan, d, fraction, contrast);
      const floor = sum(test.ms.map((m) => F.weight(m) - F.classical(m).won));
      const item = {
        patch,
        selected_classical: model.name,
        validation: model.val,
        validation_net: candidate.net,
        test_by_class: Object.fromEntries(models.map((m) => [m.name, m.test])),
        test: model.test,
        empirical_floor: floor,
        with_pair: pair,
        uses_codes: plan.flatMap((p, i) => (p ? [i] : [])),
      };
      candidates.push(item);
      if (!C || model.val < C.val) C = { ...model, patch, mesh };
      if (!Q || model.val < Q.val) Q = { val: model.val, patch, mesh, p: model.p, plan: [] };
      if (model.val - candidate.net < Q.val)
        Q = { val: model.val - candidate.net, patch, mesh, p: model.p, plan };
    }
    const result = measured(group(blocks[2], Q.mesh), Q.p, Q.plan, d, fraction, contrast);
    const floor = wait ? 0 : Math.min(...candidates.map((x) => x.empirical_floor));
    const waitPlan = {
      protocol: 'current-message',
      left: 1,
      right_by_announced_row_and_column: C.mesh,
    };
    function fromMessage() {
      let misses = 0;
      for (const b of blocks[2])
        for (const [, i, j, w] of b)
          if (i < 6 && j < 6) {
            const reply = waitPlan.right_by_announced_row_and_column[i >> 1][j >> 1];
            if (waitPlan.left * reply * C.mesh[i >> 1][j >> 1] < 0) misses += w;
          }
      return misses;
    }
    const classical = wait ? fromMessage() : C.test;
    if (wait) result.misses = classical;
    const saved = classical - result.misses,
      netGain = saved - result.cost;
    const vsFloor = floor - result.misses - result.cost;
    const blockNet = blocks[2].map((b) => {
      const c = cost(group([b], C.mesh).ms, C.p),
        q = measured(group([b], Q.mesh), Q.p, Q.plan, d, fraction, contrast);
      return wait ? 0 : c - q.misses - q.cost;
    });
    const verdict = wait
      ? 'wait for current message'
      : late
        ? 'incomplete comparator, extra history available before deadline'
        : !ok
          ? 'measurement too slow'
          : !fraction
            ? 'no supply'
            : !result.offers
              ? 'validation kept pairs off'
              : netGain <= 0
                ? 'no net saving'
                : vsFloor <= 0
                  ? 'gain does not clear the empirical local envelope'
                  : 'model clears the restricted empirical envelope';
    const { blocks: skip, pairs: timeline, ...meta } = t;
    return {
      format: 'blackout.replay/1',
      trace: meta,
      device: d,
      contrast,
      split: [u, v - u, n - v],
      test: info,
      fit_guard_blocks: guard,
      fit_guard_frames: frames,
      selection: guard ? 'held-out gap before validation and test' : 'offline, no settlement gap',
      candidate_information: 'snapshot, no current message',
      policies: wait
        ? waitPlan
        : {
            protocol: 'snapshot',
            classical: C.p.map((x) => [x.left, x.right]),
            hybrid_fallback: Q.p.map((x) => [x.left, x.right]),
            pair_angles: Array.from({ length: 16 }, (_, i) =>
              Q.plan[i] ? [Q.plan[i].left, Q.plan[i].right] : null,
            ),
            classical_mesh: C.mesh,
            hybrid_mesh: Q.mesh,
          },
      available_fraction: fraction,
      can_wait: wait,
      late_update: late,
      patch_allowed: allowPatch,
      classical: {
        patch: C.patch,
        policy: wait ? 'current message' : C.name,
        misses: classical,
        empirical_floor: floor,
      },
      hybrid: { patch: Q.patch, ...result },
      saved,
      net: netGain,
      net_vs_floor: vsFloor,
      block_net: blockNet,
      verdict,
      candidates,
    };
  }
  function capacity(trace, report, patch = 'as built') {
    if (report.can_wait || report.late_update) return null;
    const mesh = fabric.map((r) => r.slice());
    if (patch !== 'as built') {
      const [i, j] = patch.split(',').map(Number);
      mesh[i - 1][j - 1] *= -1;
    }
    const test = group(trace.blocks.slice(-report.split[2]), mesh);
    let local = 0,
      minimum = 0,
      possible = 0,
      subtotal = 0;
    const contexts = [];
    for (let code = 0; code < 16; code++) {
      const m = test.ms[code],
        n = F.weight(m);
      if (!n) continue;
      const cert = F.certify(m, 1e9),
        a = n - cert.c.won,
        b = n * (1 - cert.upper),
        c = n * (1 - cert.lower);
      const estimate = n * (0.5 - report.contrast * (cert.lower - 0.5));
      const delta = a - estimate - report.device.price * test.count[code];
      local += a;
      minimum += b;
      possible += c;
      subtotal += Math.max(0, delta);
      contexts.push({
        code,
        windows: test.count[code],
        paired: n,
        local: a,
        floor: b,
        feasible: c,
        noisy: estimate,
        netBeforeOffer: delta,
        proof: cert.witness,
      });
    }
    return {
      patch,
      local,
      minimum,
      possible,
      contexts,
      net: report.available_fraction * Math.max(0, subtotal - test.windows * report.device.offer_price),
    };
  }
  // A fixed sign first cuts equivalent pairs of tables in half. The
  // remaining posterior has only 32 rows and conditionally independent
  // right signs. Never expose a private arrival during a weight update.
  const expWeights = (logs) => {
    const max = Math.max(...logs),
      w = logs.map((v) => Math.exp(v - max)),
      z = sum(w);
    return w.map((v) => v / z);
  };
  const logLoss = (v) => Math.log1p(Math.expm1(-0.5) * v);
  const wrong = Array.from({ length: 161 }, (_, j) => 1 / (1 + Math.exp((j - 80) / 2)));
  class Bank {
    constructor(k) {
      this.r = k === 3 ? 1 : 0;
      this.sign = Array.from({ length: 1 << (k - 1) }, (_, bits) =>
        Array.from({ length: k }, (_, i) => (((bits << 1) >> i) & 1 ? -1 : 1)),
      );
      this.count = this.sign.map(() => Array(k).fill(0));
      this.logs = this.sign.map(() => 0);
      this.prob = expWeights(this.logs);
      this.bits = 2 * k - 1;
      this.n = 0;
    }
    observe(i, j, s, commit) {
      const x = i >> this.r,
        y = j >> this.r;
      let v = 0;
      for (let r = 0; r < this.sign.length; r++) {
        const t = this.sign[r][x] * s;
        const p = wrong[Math.max(0, Math.min(160, 80 + t * this.count[r][y]))];
        v += p * this.prob[r];
        if (commit) {
          this.logs[r] += logLoss(p);
          this.count[r][y] += t;
        }
      }
      if (commit) {
        this.n++;
        this.prob = expWeights(this.logs);
      }
      return v;
    }
    best() {
      return (this.n - Math.max(...this.count.map((r) => sum(r.map(Math.abs))))) / 2;
    }
  }

  function live(t, allowPatch = true) {
    if (!Array.isArray(t.pairs)) throw Error('An ordered trace is required.');
    if (t.delay_ms * 1000 + 500 <= t.deadline_ms * 1000)
      return { protocol: 'current-message', misses: 0 };
    const base = replay(t, { supply_hz: 0 }, allowPatch, fabric, 1);
    const first = Math.ceil(((t.blocks.length - base.split[2]) * t.windows) / t.blocks.length);
    const mesh = base.policies.classical_mesh;
    const manual = base.policies.classical;
    const family = ['frozen', 'class', 'private', 'delayed', 'last_pair', 'second_phase', 'epoch'];
    const bank = new Map(),
      pending = [],
      logs = family.map((k, j) => Math.log(j ? 1 / 12 : 0.5)),
      loss = family.map(() => 0);
    const blocks = {};
    let seen = 0,
      misses = 0,
      start = 0,
      debt = 0,
      last = 9;
    const settle = (time) => {
      while (start < pending.length && pending[start].tick + t.lag <= time) {
        const { tables, i, j, s, constant } = pending[start++];
        for (let k = 0; k < tables.length; k++)
          logs[k + 1] += logLoss(tables[k].observe(i, j, s, true));
        logs[0] -= constant / 2;
        last = 3 * (i >> 1) + (j >> 1);
      }
      if (start >= 128) {
        pending.splice(0, start);
        start = 0;
      }
    };
    for (const [tick, key, i, j] of t.pairs) {
      if (tick < first) continue;
      settle(tick);
      const ms = tick * t.frame_ms;
      const features = [0, 0, key, last, Math.floor((ms % 1000) / 100), Math.floor(ms / 3600000)];
      const tables = features.map((k, f) => {
        const id = f + 1 + ':' + k;
        if (!bank.has(id)) bank.set(id, new Bank(f === 0 ? 3 : 6));
        return bank.get(id);
      });
      const w = expWeights(logs);
      const [a, b] = manual[key],
        s = mesh[i >> 1][j >> 1];
      const constant = Number(a[i] * b[j] !== s);
      const costs = [constant, ...tables.map((t) => t.observe(i, j, s, false))];
      let value = 0;
      for (let k = 0; k < w.length; k++) {
        loss[k] += costs[k];
        value += w[k] * costs[k];
      }
      seen++;
      misses += value;
      const block = Math.floor((tick * t.blocks.length) / t.windows);
      blocks[block] = (blocks[block] ?? 0) + value;
      debt += pending.length - start;
      pending.push({ tables, i, j, s, constant, tick });
    }
    settle(Infinity);
    if (!seen || seen !== base.test.paired)
      throw Error('The chronological rows disagree with the aggregate.');
    const arms = {},
      final = expWeights(logs);
    for (let k = 0; k < family.length; k++) {
      const visited = Array.from(bank)
        .filter(([id]) => id.startsWith(k + ':'))
        .map((a) => a[1]);
      const best = k ? sum(visited.map((x) => x.best())) : loss[0],
        bits = sum(visited.map((x) => x.bits));
      const cost = bits * Math.log(2) + Math.log(k ? 12 : 2);
      const guarantee = Math.min(
        seen,
        Math.min(best + 2 * cost + seen / 16, (best / 2 + cost) / -Math.expm1(-0.5)) + debt / 8,
      );
      arms[family[k]] = { best, loss: loss[k], bits, contexts: visited.length || 1, guarantee };
    }
    return {
      protocol: 'delayed exponential weights',
      test_from: first,
      lag: t.lag,
      late_update: base.late_update,
      patch: base.classical.patch,
      policy: base.classical.policy,
      paired: seen,
      eta: 0.5,
      pairs_used: 0,
      unsettled_pairs: debt,
      frozen: loss[0],
      misses,
      saved: loss[0] - misses,
      guarantee: Math.min(...Object.values(arms).map((a) => a.guarantee)),
      arms,
      final_weights: Object.fromEntries(family.map((k, i) => [k, final[i]])),
      blocks,
    };
  }

  // Each tie is resolved in the same order as the independent Python planner.
  function response(m) {
    let best = null;
    const n = m.length;
    for (let bits = 0; bits < 1 << (n - 1); bits++) {
      const g = (bits ^ (bits >> 1)) << 1;
      const left = Array.from({ length: n }, (_, i) => ((g >> i) & 1 ? -1 : 1));
      const signs = m[0].map((_, j) => sum(m.map((r, i) => r[j] * left[i])));
      const right = signs.map((t) => (t >= 0 ? 1 : -1)),
        bias = sum(signs.map(Math.abs));
      if (!best || bias > best.bias) best = { left, right, bias };
    }
    return best;
  }

  const api = { parseCSV, replay, capacity, fabric, defaultDevice, live };
  if (typeof module !== 'undefined') module.exports = api;
  else host.Mesh = api;
})(this);
