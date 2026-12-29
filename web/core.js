/* Blackout | trusted referee and small witness exporter. No network, no dynamic code. */
(function (host) {
  'use strict';
  const { PI, abs, sin, cos, atan2 } = Math;
  function seed(s) {
    return () => {
      s = (Math.imul(1664525, s) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }
  function validate(m, maximum = 99) {
    if (
      !Array.isArray(m) ||
      !m.length ||
      m.length > 6 ||
      !Array.isArray(m[0]) ||
      !m[0].length ||
      m[0].length > 6 ||
      !m.every(
        (row) =>
          Array.isArray(row) &&
          row.length === m[0].length &&
          row.every((v) => Number.isInteger(v) && abs(v) <= maximum),
      ) ||
      !m.some((row) => row.some(Boolean))
    )
      throw Error(
        'Use 1–6 rows and columns with integer weights from −99 to 99 and at least one bridge.',
      );
    return m.map((row) => row.slice());
  }
  const edges = (m) => m.flatMap((r, i) => r.flatMap((w, j) => (w ? [[i, j, w]] : [])));
  const weight = (m) => m.flat().reduce((a, w) => a + abs(w), 0);
  const transpose = (m) => m[0].map((_, j) => m.map((r) => r[j]));
  const bits = (k, n) => Array.from({ length: n }, (_, i) => ((k >> i) & 1 ? -1 : 1));
  function score(m, l, r) {
    let won = 0;
    for (let i = 0; i < m.length; i++)
      for (let j = 0; j < m[0].length; j++) if (m[i][j] * l[i] * r[j] > 0) won += abs(m[i][j]);
    return won;
  }
  function classical(m) {
    const n = m.length,
      k = m[0].length,
      total = weight(m);
    let left,
      right,
      won = -1;
    for (let a = 0; a < 1 << n; a++) {
      const l = bits(a, n),
        c = new Array(k).fill(0);
      for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) c[j] += m[i][j] * l[i];
      const best = (total + c.reduce((s, t) => s + abs(t), 0)) / 2;
      if (best > won) {
        left = l;
        right = c.map((v) => (v < 0 ? -1 : 1));
        won = best;
      }
    }
    return { left, right, won, total, strategies: 2 ** (n + k) };
  }
  function expected(m, a, b, v = 1) {
    let bias = 0;
    for (let i = 0; i < a.length; i++)
      for (let j = 0; j < b.length; j++) bias += m[i][j] * cos(a[i] - b[j]);
    return 0.5 + (0.5 * v * bias) / weight(m);
  }
  function align(m, b, old) {
    const x = b.map(cos),
      y = b.map(sin);
    return m.map((row, i) => {
      let vx = 0,
        vy = 0;
      for (let j = 0; j < row.length; j++) {
        vx += row[j] * x[j];
        vy += row[j] * y[j];
      }
      return vx || vy ? atan2(vy, vx) : old[i];
    });
  }
  function optimize(m, trials = 9, steps = 340, initial = 117) {
    const rng = seed(initial),
      t = transpose(m),
      c = classical(m);
    const base = c.won / c.total;
    let best = {
      left: c.left.map((x) => (x === 1 ? 0 : PI)),
      right: c.right.map((x) => (x === 1 ? 0 : PI)),
      q: base,
      curve: [base],
    };
    if (base === 1) return best;
    for (let j = 0; j < trials; j++) {
      let a = m.map(() => 2 * PI * rng()),
        b = t.map(() => 2 * PI * rng());
      const curve = [expected(m, a, b)];
      for (let i = 0; i < steps; i++) {
        a = align(m, b, a);
        b = align(t, a, b);
        const f = expected(m, a, b);
        curve.push(f);
        if (abs(f - curve[curve.length - 2]) < 1e-14) break;
      }
      if (curve.at(-1) > best.q + 1e-13) best = { left: a, right: b, q: curve.at(-1), curve };
    }
    return best;
  }
  // Exact semidefinite test with symmetric fraction-free elimination.
  function psd(a) {
    let prev = 1n;
    for (let k = 0; k < a.length; k++) {
      const d = a[k][k];
      if (d < 0n) return false;
      if (!d) {
        for (let i = k + 1; i < a.length; i++) if (a[k][i]) return false;
        continue;
      }
      for (let i = k + 1; i < a.length; i++)
        for (let j = i; j < a.length; j++) a[i][j] = (a[i][j] * d - a[k][i] * a[k][j]) / prev;
      prev = d;
    }
    return true;
  }
  function diagonalTest(m, d, scale) {
    const a = d.map((x, i) => d.map((y, j) => (i === j ? BigInt(x) : 0n)));
    m.forEach((row, i) => row.forEach((w, j) => (a[i][m.length + j] = -BigInt(scale) * BigInt(w))));
    return psd(a);
  }

  // Never let a failed numerical search turn a strict improvement into a
  // tie. Integer negative directions are only needed near a boundary.
  const magnitude = (x) => (x < 0n ? -x : x);
  function gcd(a, b) {
    a = magnitude(a);
    b = magnitude(b);
    while (b) [a, b] = [b, a % b];
    return a;
  }
  function descent(m, c, lap) {
    const s = c.left.concat(c.right);
    const N = s.length;
    const matrix = lap.map((t, i) => s.map((_, j) => (i === j ? BigInt(t) : 0n)));
    for (const [i, j, w] of edges(m)) matrix[i][m.length + j] = -BigInt(w * c.left[i] * c.right[j]);
    // Symmetric Bareiss elimination. Keep all pivot rows for back substitution.
    let prev = 1n;
    const x = s.map(() => 0n);
    for (let k = 0; k < N; k++) {
      const pivot = matrix[k][k];
      if (pivot <= 0n) {
        if (pivot < 0n) x[k] = 1n;
        else {
          const col = matrix[k].findIndex((a, j) => j > k && a !== 0n);
          if (col < 0) continue;
          x[k] = -magnitude(matrix[col][col]) - 1n;
          x[col] = 2n * matrix[k][col];
        }
        for (let i = k - 1; i >= 0; i--) {
          const d = matrix[i][i];
          if (d === 0n) continue;
          let sum = 0n;
          for (let j = i + 1; j < N; j++) {
            sum += matrix[i][j] * x[j];
            x[j] *= d;
          }
          x[i] = -sum;
          const div = x.reduce(gcd, 0n);
          for (let j = i; j < N; j++) x[j] /= div;
        }
        return x;
      }
      for (let i = k + 1; i < N; i++)
        for (let j = i; j < N; j++)
          matrix[i][j] = (matrix[i][j] * pivot - matrix[k][i] * matrix[k][j]) / prev;
      prev = pivot;
    }
    throw Error('Unable to reproduce a negative direction.');
  }
  function exactImprovement(m, c, axes) {
    const v = axes.map((a) => a.map(BigInt));
    const denominator = v.reduce((d, a) => d * a[2], 1n);
    let net = BigInt(c.total - 2 * c.won) * denominator;
    for (const [i, j, w] of edges(m)) {
      const [a, b, d] = v[i],
        [x, y, z] = v[m.length + j];
      net += BigInt(w) * (a * x + b * y) * (denominator / (d * z));
    }
    return [net, 2n * BigInt(c.total) * denominator];
  }
  function exactEscape(m, c, lap) {
    const x = descent(m, c, lap);
    const norm = x.reduce((a, b) => (magnitude(b) > a ? magnitude(b) : a), 0n);
    const signs = c.left.concat(c.right).map(BigInt);
    // An integer direction has energy at most -1. The error to the
    // quadratic limit is <= 8 W max(x)^4 / q^2 after rescaling.
    const boundary = 8n * BigInt(c.total) * norm ** 4n;
    for (let q = norm; q * q <= 4n * boundary; q *= 2n) {
      const axes = x.map((u, i) => {
        const d = gcd(q, u),
          p = u / d,
          t = q / d;
        return [signs[i] * (t * t - p * p), signs[i] * 2n * p * t, t * t + p * p];
      });
      const ratio = exactImprovement(m, c, axes);
      if (ratio[0] > 0n) {
        return {
          ratio,
          axes: axes.map((row) => row.map((v) => (magnitude(v) <= 9007199254740991n ? Number(v) : v))),
        };
      }
    }
    throw Error('The algebraic witness failed its sign check.');
  }
  function approximate(n, d) {
    const shift = BigInt(Math.max(0, d.toString(2).length - 52));
    const top = BigInt(Math.max(0, magnitude(n).toString(2).length - 52));
    return (
      (((n < 0n ? -1 : 1) * Number(magnitude(n) >> top)) / Number(d >> shift)) *
      2 ** Number(top - shift)
    );
  }
  // Preserve JSON integers larger than the JS safe-integer limit when
  // transporting rare boundary proofs to the independent verifier.
  function serialize(value) {
    if (typeof value === 'bigint') return value.toString();
    if (typeof value === 'undefined') return 'null';
    if (typeof value === 'number' && !Number.isFinite(value))
      throw Error('Cannot export a non-finite number.');
    if (value === null || typeof value !== 'object') return JSON.stringify(value);
    if (Array.isArray(value)) return '[' + value.map(serialize).join(',') + ']';
    return (
      '{' +
      Object.keys(value)
        .filter((k) => value[k] !== undefined)
        .map((k) => JSON.stringify(k) + ':' + serialize(value[k]))
        .join(',') +
      '}'
    );
  }
  function certify(input, maximum = 99) {
    const m = validate(input, maximum),
      c = classical(m),
      n = m.length;
    const optim = optimize(m),
      angles = optim.left.concat(optim.right);
    const D = 1e6,
      scale = Math.max(1, Math.min(1e8, Math.floor(1e14 / c.total)));
    function axis(theta) {
      const g = cos(theta),
        p = Math.round((D * sin(theta)) / (1 + abs(g)));
      return [(g < 0 ? -1 : 1) * (D * D - p * p), 2 * p * D, D * D + p * p];
    }
    let axes = angles.map(axis);
    const base = angles.map(() => 0),
      lap = angles.map(() => 0);
    for (const [i, j, w] of edges(m)) {
      const [u, v, d] = axes[i],
        [x, y, z] = axes[n + j];
      const e = (w * (u * x + v * y)) / (d * z);
      base[i] += e;
      base[n + j] += e;
      lap[i] += w * c.left[i] * c.right[j];
      lap[n + j] += w * c.left[i] * c.right[j];
    }
    const advantage = !diagonalTest(m, lap, 1);
    let gain = 0;
    if (advantage) {
      let [num, den] = exactImprovement(m, c, axes);
      if (num <= 0n) {
        const exact = exactEscape(m, c, lap);
        axes = exact.axes;
        [num, den] = exact.ratio;
        const polished = axes.map(([a, b, d]) =>
          atan2(approximate(BigInt(b), BigInt(d)), approximate(BigInt(a), BigInt(d))),
        );
        optim.left = polished.slice(0, n);
        optim.right = polished.slice(n);
        optim.q = c.won / c.total + approximate(num, den);
        optim.curve = [c.won / c.total, optim.q];
      }
      gain = approximate(num, den);
    }
    const lower = c.won / c.total + gain;
    let diagonal,
      pad = 0;
    do {
      diagonal = base.map((x) => Math.ceil(x * scale) + pad);
      pad = pad ? pad * 2 : 1;
    } while (!diagonalTest(m, diagonal, scale));
    const upper = advantage
      ? Math.min(1, 0.5 + diagonal.reduce((x, y) => x + y, 0) / (4 * scale * c.total))
      : c.won / c.total;
    const witness = {
      format: 'blackout.witness/1',
      matrix: m,
      classical: c,
      axes: advantage ? axes : c.left.concat(c.right).map((x) => [x, 0, 1]),
      dual: { scale, diagonal },
      advantage,
    };
    return { m, c, optim, lower, upper, advantage, gain, witness };
  }
  function choose(m, rng) {
    let t = rng() * weight(m);
    for (const e of edges(m)) if ((t -= abs(e[2])) < 0) return e;
    return edges(m).at(-1);
  }
  // Inference has no access to the other input. The referee joins the requests.
  const local = (plan, cue) => plan[cue];
  function pair(a, b, v, rng) {
    const s = rng() < 0.5 ? 1 : -1;
    return [s, rng() < (1 + v * cos(a - b)) / 2 ? s : -s];
  }
  function simulate(m, policy, trials = 2048, v = 1, run = 1) {
    const rng = seed(run),
      samples = [],
      bins = {};
    let wins = 0;
    for (let t = 0; t < trials; t++) {
      const [i, j, w] = choose(m, rng);
      const [x, y] = pair(local(policy.left, i), local(policy.right, j), v, rng);
      const ok = x * y * w > 0;
      if (ok) wins++;
      const d = (bins[i + ',' + j] ??= [0, 0, 0, 0]);
      d[(x < 0 ? 2 : 0) + (y < 0 ? 1 : 0)]++;
      if (t < 10) samples.push({ i, j, x, y, ok });
    }
    return { trials, wins, run, visibility: v, bins, samples };
  }
  function evolve(s, rounds = 20, size = 3) {
    const rng = seed(s),
      pick = (a) => a[Math.floor(a.length * rng())];
    const start = [
      [6, 2, 8],
      [-2, 2, 0],
      [8, 0, 2],
    ];
    let leaders = [{ m: start, gain: 0 }],
      tested = 0,
      kept = 0;
    const seen = new Set(),
      curve = [];
    for (let r = 0; r < rounds; r++) {
      const pool = leaders.slice();
      for (let t = 0; t < 36; t++) {
        const m = pick(leaders).m.map((row) => row.slice());
        if (r || t)
          for (let u = 0; u < 1 + Math.floor(rng() * 3); u++) {
            const i = Math.floor(rng() * size),
              j = Math.floor(rng() * size);
            const x = m[i][j] + pick([-2, -1, 1, 2]);
            m[i][j] = Math.min(30, Math.max(i === 0 && j === 0 ? 1 : -30, x));
          }
        const key = m.join();
        if (seen.has(key)) continue;
        seen.add(key);
        tested++;
        const alt = m.map((row) => row.slice());
        alt[0][0] *= -1;
        const a = classical(m),
          b = classical(alt);
        if (a.won !== b.won) continue;
        const closed = (h, c) => {
          const diag = new Array(2 * size).fill(0);
          for (const [i, j, w] of edges(h)) {
            const x = w * c.left[i] * c.right[j];
            diag[i] += x;
            diag[size + j] += x;
          }
          return diagonalTest(h, diag, 1);
        };
        if (!closed(alt, b) || closed(m, a)) continue;
        const gain = optimize(m, 1, 40).q - a.won / a.total;
        pool.push({ m, gain });
        kept++;
      }
      leaders = pool.sort((a, b) => b.gain - a.gain).slice(0, 6);
      curve.push(leaders[0].gain);
    }
    const hot = certify(leaders[0].m),
      off = hot.m.map((r) => r.slice());
    off[0][0] *= -1;
    return { hot, cold: certify(off), tested, kept, curve };
  }
  function timingScore(m, left, right) {
    // Unread slots use optimized constants. Read slots use one spin each.
    const divide = (times) =>
      Array.from({ length: 9 }, (_, i) => i).reduce(
        (s, x) => {
          s[Number(x % 3 > 0 === Boolean(times[Math.floor(x / 3)]))].push(x);
          return s;
        },
        [[], []],
      );
    const [fixedA, readA] = divide(left),
      [fixedB, readB] = divide(right);
    const restrict = (xs, ys) => xs.map((i) => ys.map((j) => m[i][j]));
    const local = restrict(fixedA, fixedB),
      quantum = restrict(readA, readB);
    const d = classical(local),
      q = weight(quantum) ? optimize(quantum, 4, 120) : { q: 0.5 };
    return 0.5 + (d.won - 0.5 * d.total + weight(quantum) * (q.q - 0.5)) / weight(m);
  }
  // Deterministic wirings of a twirled two-setting instrument. The negative
  // setting denotes a constant. Equal shot counts keep all scores integer
  // until the final normalization, including ties among programs.
  function tableTerms(data) {
    const n = data?.total?.[0];
    if (
      data?.format !== 'blackout.instrument/1' ||
      typeof data.invert !== 'boolean' ||
      !Number.isSafeInteger(n) ||
      n < 1 ||
      n > 1e9 ||
      !Array.isArray(data.total) ||
      !Array.isArray(data.same) ||
      data.total.length !== 4 ||
      data.same.length !== 4 ||
      data.total.some((t) => t !== n) ||
      data.same.some((t) => !Number.isInteger(t) || t < 0 || t > n)
    )
      throw Error('Use four setting pairs with balanced shot counts from 1 to one billion.');
    return { n, e: data.same.map((s) => (2 * s - n) * (data.invert ? -1 : 1)) };
  }
  function playProgram(world, data, controls) {
    const m = validate(world),
      { n, e } = tableTerms(data);
    const [a, b] = controls;
    if (
      a.length !== m.length ||
      b.length !== m[0].length ||
      a.concat(b).some(([k, s]) => ![-1, 0, 1].includes(k) || Math.abs(s) !== 1)
    )
      throw Error('Invalid detector tables.');
    let num = 0;
    for (const [i, j, w] of edges(m)) {
      const [x, p] = a[i],
        [y, q] = b[j];
      const term = x === -1 && y === -1 ? n : x < 0 || y < 0 ? 0 : e[2 * x + y];
      num += w * p * q * term;
    }
    return (1 + num / (weight(m) * n)) / 2;
  }
  function wire(world, data) {
    const m = validate(world),
      { n, e } = tableTerms(data);
    const choices = [
      [-1, 1],
      [-1, -1],
      [0, 1],
      [0, -1],
      [1, 1],
      [1, -1],
    ];
    const rows = m.length,
      cols = m[0].length;
    let best = -Infinity,
      policy;
    const a = Array(rows),
      b = Array(cols),
      z = Array(3);
    for (let t = 0; t < 6 ** rows; t++) {
      let cursor = t,
        cost = 0;
      for (let i = rows - 1; i >= 0; i--) {
        a[i] = choices[cursor % 6];
        cursor = Math.floor(cursor / 6);
      }
      for (let j = 0; j < cols; j++) {
        z.fill(0);
        for (let i = 0; i < rows; i++) z[a[i][0] + 1] += a[i][1] * m[i][j];
        let winning = z[0] * n,
          setting = -1;
        for (let u = 0; u < 2; u++) {
          const trial = z[1] * e[u] + z[2] * e[u + 2];
          if (abs(trial) > abs(winning)) {
            winning = trial;
            setting = u;
          }
        }
        b[j] = choices[2 * (setting + 1) + Number(winning < 0)];
        cost += abs(winning);
      }
      if (cost > best) {
        best = cost;
        policy = [a.slice(), b.slice()];
      }
    }
    return { controllers: policy, training: playProgram(m, data, policy), tried: 6 ** (rows + cols) };
  }

  const api = {
    wire,
    playProgram,
    timingScore,
    serialize,
    seed,
    weight,
    edges,
    validate,
    classical,
    score,
    align,
    optimize,
    certify,
    expected,
    local,
    pair,
    choose,
    simulate,
    evolve,
  };
  if (typeof module !== 'undefined') module.exports = api;
  else host.Flight = api;
})(this);
