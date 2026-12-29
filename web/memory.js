/* Timing experiment. An independent in-browser fit from eight counts per slot.
   Nova gets one early table. Only Sol can condition on his local deadline. */
(function (host) {
  'use strict';
  const { sqrt, sin, cos, atan2, PI, hypot, abs } = Math;
  const delta = (Math.SQRT2 - 1) / 4;
  function integer(v, lo, hi) {
    if (!Number.isSafeInteger(v) || v < lo || v > hi)
      throw Error('Check the integer timing parameters and paired probe totals.');
    return v;
  }
  function parse(d) {
    if (
      !d ||
      d.format !== 'blackout.calibration/1' ||
      !['cpu-simulation', 'external-unverified'].includes(d.source) ||
      typeof d.run !== 'string' ||
      !d.run.trim() ||
      d.run.trim().length > 128 ||
      !Array.isArray(d.slots) ||
      d.slots.length < 1 ||
      d.slots.length > 128 ||
      Object.keys(d).sort().join() !== 'deadline_ns,format,isolation_ns,run,slots,source,step_ns'
    )
      throw Error('Use a Blackout calibration file with 1–128 candidate slots.');
    const step = integer(d.step_ns, 2, 1e12),
      response = integer(d.deadline_ns, 1, step - 1),
      end = integer(d.isolation_ns, 1, 1e15);
    const seen = new Set();
    const rows = d.slots
      .map((record) => {
        const j = integer(record.slot, 1, 1e6);
        if (
          seen.has(j) ||
          Object.keys(record).sort().join() !== 'probes,slot' ||
          !Array.isArray(record.probes) ||
          record.probes.length !== 4
        )
          throw Error('Each slot needs four probe rows and a unique index.');
        seen.add(j);
        let g = 0;
        const values = record.probes.map((row) => {
          if (!Array.isArray(row) || row.length !== 4)
            throw Error('Every probe needs two match counts and two totals.');
          const [a, b, c, d] = row;
          const p = integer(a, 0, integer(b, 1, 1e9)) / b;
          const m = integer(c, 0, integer(d, 1, 1e9)) / d;
          g += (p + m - 1) / 4;
          return p - m;
        });
        const [a, b, c, e] = values;
        const op = sqrt(
          (a * a + b * b + c * c + e * e + hypot(a * a + b * b - c * c - e * e, 2 * (a * c + b * e))) /
            2,
        );
        return { j, ns: j * step, ok: j * step + response < end, g, values, op };
      })
      .sort((a, b) => a.j - b.j);
    if (!rows.some((r) => r.ok)) throw Error('No measurement can finish within the isolation horizon.');
    const common = Math.max(...rows.filter((v) => v.ok).map((v) => abs(v.g)));
    return rows.map(({ j, ns, ok, g, values, op }) => {
      const scale = op ? Math.min(1, (1 - (ok ? common : abs(g))) / op) : 1;
      const f = values.map((t) => t * scale);
      return { j, ns, ok, g, f, peak: 0.5 + (g + hypot(...f)) / 4 };
    });
  }
  function project(row, angle) {
    const [a, b, c, d] = row.f;
    const i = cos(angle),
      j = sin(angle);
    const ux = a * i + c * j,
      uy = b * i + d * j,
      vx = c * i - a * j,
      vy = d * i - b * j;
    return { row, first: hypot(ux, uy), second: hypot(vx, vy), axes: [atan2(uy, ux), atan2(vy, vx)] };
  }
  function optimize(rows, manual = null) {
    const data = rows.filter((r) => r.ok && (!manual || manual.includes(r.j)));
    if (!data.length || (manual && data.length !== manual.length))
      throw Error('Keep at least one distinct usable deadline.');
    let best = null;
    for (let angle = 0; angle < 64; angle++) {
      const phi = (angle * PI) / 128;
      const v = data.map((r) => project(r, phi));
      for (let k = 0; k <= (manual ? 0 : 64); k++) {
        const u = cos((k * PI) / 128),
          t = sin((k * PI) / 128);
        const order = manual
          ? v
          : v
              .slice()
              .sort(
                (a, b) => b.row.g + u * b.first + t * b.second - (a.row.g + u * a.first + t * a.second),
              );
        let a = 0,
          b = 0,
          c = 0;
        for (let n = 1; n <= order.length; n++) {
          const item = order[n - 1];
          a += item.first;
          b += item.second;
          c += item.row.g;
          if (manual && n < order.length) continue;
          const score = 0.5 + (c + hypot(a, b)) / (4 * n),
            margin = score - 0.75 - delta / n;
          if (!best || margin > best.margin + 1e-14) {
            const theta = atan2(b, a);
            const take = order.slice(0, n).sort((x, y) => x.row.j - y.row.j);
            best = {
              margin,
              score,
              early: [phi + theta, phi - theta],
              slots: take.map((x) => x.row.j),
              late: Object.fromEntries(take.map((x) => [x.row.j, x.axes])),
            };
          }
        }
      }
    }
    const sorted = data.map((r) => r.peak).sort((a, b) => b - a);
    let sum = 0,
      upper = -Infinity;
    for (let i = 0; i < sorted.length; i++) {
      sum += sorted[i];
      if (!manual || i === sorted.length - 1) upper = Math.max(upper, (sum - delta) / (i + 1) - 0.75);
    }
    best.upper = upper;
    return best;
  }
  function cap(n, leak = 0) {
    if (!Number.isInteger(n) || n < 1 || !Number.isFinite(leak) || leak < 0 || leak > 1)
      throw Error('Check the timing distribution.');
    return 0.75 + delta * (leak + (1 - leak) / n);
  }
  const dawnSignals = [0, 0, 0, 0, 1, 2, 3, 4];
  function clockChallenge(wiring) {
    // The board has only five times. Check every assignment so the person
    // playing does not have to trust an optimization heuristic.
    if (
      !Array.isArray(wiring) ||
      wiring.length !== 8 ||
      new Set(wiring).size !== 8 ||
      wiring.some((x) => !Number.isInteger(x) || x < 0 || x >= 8)
    )
      throw Error('Invalid deadline permutation.');
    const mass = Array.from({ length: 5 }, () => [0, 0, 0, 0, 0]);
    wiring.forEach((sol, nova) => mass[dawnSignals[nova]][dawnSignals[sol]]++);
    let best = -1,
      matching = [];
    const tryPair = (i, used, score, pairs) => {
      if (i === 5) {
        if (score > best) {
          best = score;
          matching = pairs.slice();
        }
        return;
      }
      for (let j = 0; j < 5; j++)
        if (!(used & (1 << j))) {
          pairs[i] = j;
          tryPair(i + 1, used | (1 << j), score + mass[i][j], pairs);
        }
    };
    tryPair(0, 0, 0, []);
    const fresh = 0.75 + (delta * best) / 8,
      stored = 0.5 + (0.8 * Math.SQRT2) / 4;
    return {
      mass,
      matching,
      best,
      fresh,
      stored,
      won: fresh < stored,
      aligned: best === 8,
      crossed: mass[0][0] === 0,
      labels: dawnSignals.slice(),
    };
  }

  function overlap(windows) {
    if (
      !Array.isArray(windows) ||
      !windows.length ||
      windows.length > 128 ||
      windows.some(
        (v) =>
          !Array.isArray(v) || v.length !== 2 || v.some((x) => !Number.isSafeInteger(x)) || v[0] > v[1],
      )
    )
      throw Error('Supply 1–128 intervals with integer endpoints.');
    let time = Infinity,
      count = 0;
    for (const [x] of windows) {
      const n = windows.filter(([l, r]) => l <= x && x <= r).length;
      if (n > count || (n === count && x < time)) {
        count = n;
        time = x;
      }
    }
    return { time, count, bound: 0.75 + (delta * count) / windows.length };
  }
  const api = { parse, optimize, cap, clockChallenge, overlap };
  if (typeof module !== 'undefined') module.exports = api;
  else host.Receiver = api;
})(this);
