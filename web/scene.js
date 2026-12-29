/* The painting stays fixed. Characters, particles, pylons, tethers and flight use scene coordinates. */
(function (host) {
  'use strict';
  const canvas = document.getElementById('scene'),
    box = canvas.parentElement;
  const ctx = canvas.getContext('2d', { alpha: false });
  let image = new Image();
  const planets = { umbra: image };
  for (const id of ['cirrus', 'halo']) {
    const plate = new Image();
    plate.onload = () => {
      if (plate === image) size();
    };
    plate.src = id === 'cirrus' ? 'art/cirrus.png' : 'art/halo.png';
    planets[id] = plate;
  }
  image.src = 'art/umbra.png';
  const rng = Flight.seed(8101);
  const stars = Array.from({ length: 130 }, () => [rng(), rng() * 0.66, rng() * 3, rng()]);
  const motes = Array.from({ length: 62 }, () => [rng(), rng(), rng() * 7, rng() * 0.5 + 0.5]);
  const tau = Math.PI * 2;
  const state = {
    linked: false,
    progress: 0,
    drag: false,
    hover: false,
    flight: null,
    phase: 'link',
    motion: true,
    hue: 0,
  };
  const theme = ['#8fe7ff', '#ff995d'];
  let w = 0,
    h = 0,
    x = 0,
    y = 0,
    d = 1,
    artW = 0,
    artH = 0,
    base = 0,
    unit = 1,
    gap = 0,
    left = 0,
    right = 0;
  let last = 0;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  function size() {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    w = rect.width;
    h = rect.height;
    d = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * d);
    canvas.height = Math.round(h * d);
    ctx.setTransform(d, 0, 0, d, 0, 0);
    ctx.imageSmoothingEnabled = true;
    artW = Math.max(w, Math.min(h * 2.25, w * (w < 700 ? 1.42 : 1.22)));
    artH = artW / 2.25;
    x = (w - artW) * 0.5;
    base = clamp(h * 0.714, Math.min(h * 0.76, artH * 0.68), h * 0.82);
    y = base - artH * (state.hue === 'cirrus' ? 0.681 : state.hue === 'halo' ? 0.687 : 0.692);
    if (y < 0 && y + artH * 0.21 < Math.min(52, h * 0.1)) {
      // Preserve a circular eclipse on shallow windows.
      artH = Math.min(artH, h * 1.34);
      artW = artH * 2.25;
      x = (w - artW) / 2;
      y = base - artH * (state.hue === 'cirrus' ? 0.681 : state.hue === 'halo' ? 0.687 : 0.692);
    }
    left = x + artW * 0.277;
    right = x + artW * 0.719;
    gap = right - left;
    unit = clamp(artW / 510, 1.65, 3.8);
    for (const [k, v] of Object.entries({
      left,
      right,
      base,
      unit,
      actorA: left - 17 * unit,
      actorB: right + 17 * unit,
    }))
      box.style.setProperty('--' + k, v + 'px');
    draw(performance.now());
  }
  function rect(x, y, width, height, color) {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, width, height);
  }
  function glow(x, y, r, color, alpha = 1) {
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, color);
    g.addColorStop(1, 'transparent');
    ctx.save();
    ctx.globalAlpha *= alpha;
    rect(x - r, y - r, 2 * r, 2 * r, g);
    ctx.restore();
  }
  function line(x0, y0, x1, y1, color, width = 1) {
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  function ring(x0, y0, r, color, width = 1, start = 0, finish = tau) {
    ctx.beginPath();
    ctx.arc(x0, y0, r, start, finish);
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  function drawSky(t) {
    rect(0, 0, w, h, '#030919');
    if (image.naturalWidth) {
      ctx.save();
      ctx.drawImage(image, x, y, artW, artH);
      if (state.hue && !planets[state.hue]) {
        ctx.globalCompositeOperation = 'color';
        rect(0, 0, w, h, state.hue);
      }
      ctx.restore();
      if (x > 0) {
        // Mirror a narrow terrain margin and let it fall into the same ink as the HUD.
        ctx.save();
        ctx.translate(x, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(image, -1, y, artW, artH);
        ctx.restore();
        ctx.save();
        ctx.translate(w - x, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(image, -artW + 1, y, artW, artH);
        ctx.restore();
        const shade = ctx.createLinearGradient(0, 0, w, 0);
        shade.addColorStop(0, '#030919');
        shade.addColorStop(Math.min(0.49, x / w + 0.035), '#03091900');
        shade.addColorStop(Math.max(0.51, 1 - x / w - 0.035), '#03091900');
        shade.addColorStop(1, '#030919');
        rect(0, 0, w, h, shade);
      }
      if (y > 0) {
        const seam = ctx.createLinearGradient(0, y, 0, y + 40);
        seam.addColorStop(0, '#030919');
        seam.addColorStop(1, '#03091900');
        rect(0, y - 1, w, 41, seam);
      }
    }
    for (const [sx, sy, o, z] of stars) {
      ctx.globalAlpha = 0.15 + z * 0.34 + 0.12 * Math.sin(t + o * 3);
      const X = sx * w,
        Y = sy * h;
      if (Math.hypot(X - 0.5 * w, Y - y - artH * 0.393) < 0.087 * artW) continue;
      rect(X, Y, z * 1.8 + 0.4, z * 1.8 + 0.4, '#d7e4ff');
      if (z > 0.94) {
        rect(X - 2, Y + 0.4, 6, 0.8, '#a8c2ff');
        rect(X + 0.4, Y - 2, 0.8, 6, '#ffe9d4');
      }
    }
    ctx.globalAlpha = 1;
    const st = (t * 0.078) % 1;
    if (st < 0.12) {
      const sx = (0.92 - st * 2.2) * w,
        sy = (0.05 + st * 1.9) * h;
      const trail = ctx.createLinearGradient(sx, sy, sx + w * 0.079, sy - h * 0.067);
      trail.addColorStop(0, '#fff6cc');
      trail.addColorStop(1, '#f9c38200');
      ctx.globalAlpha = Math.sin((st / 0.12) * Math.PI) * 0.78;
      line(sx, sy, sx + w * 0.079, sy - h * 0.067, trail, 1.4);
      ctx.globalAlpha = 1;
    }
    for (const [sx, sy, o, s] of motes) {
      const u = (sy + t * 0.044 * s) % 1;
      ctx.globalAlpha = Math.sin(u * Math.PI) * 0.7;
      const X = sx * w + Math.sin(t * s + o) * 11 + u * 15,
        Y = base + (0.23 - u * 0.38) * h;
      rect(X, Y, 1.8 * s, 2.3 * s, o < 2 ? '#ffd391' : '#ff9778');
    }
    ctx.globalAlpha = 1;
    const shade = ctx.createLinearGradient(0, Math.max(base + 2, h * 0.75), 0, h);
    shade.addColorStop(0, '#03091900');
    shade.addColorStop(0.97, '#050b1c');
    rect(0, Math.max(base + 2, h * 0.75), w, h, shade);
  }
  // Original pixel characters, drawn back to front in their own coordinate frames.
  function pilot(side, t, flight) {
    const dir = side ? -1 : 1,
      col = theme[side];
    let px = side ? right + 17 * unit : left - 17 * unit,
      py = base;
    let thrust = 0,
      throttle = 0;
    if (flight) {
      const f = flight.u,
        up = side ? flight.b : flight.a;
      const alpha = Math.sin(Math.PI * f);
      const lift = up === 1 ? 1 : 0.4;
      px += dir * gap * 0.33 * alpha;
      py -= alpha * (flight.ok ? lift : lift * 0.78) * Math.min(120, h * 0.24);
      if (!flight.ok) py += Math.pow(Math.sin(Math.PI * f), 3) * 33;
      thrust = alpha;
      throttle = up === 1 ? 1 : 0.5;
    }
    ctx.save();
    ctx.translate(Math.round(px * d) / d, Math.round(py * d) / d);
    ctx.scale(unit * dir, unit);
    const dark = '#10132c',
      edge = '#171d36',
      rim = side ? '#ffdba2' : '#d2fcff',
      white = '#ffefe1';
    const shadow = side ? '#cd6757' : '#507daa',
      mid = side ? '#ff8b48' : '#78cbea';
    const p = rect;
    if (thrust > 0.05) {
      ctx.save();
      ctx.globalAlpha = thrust;
      for (const b of [-4, 2]) {
        const len = (4 + Math.sin(t * 23 + b) * 1.3) * (1 + throttle) * thrust;
        p(b, -0.5, 3, len, col);
        p(b + 1, 0, 1, len * 0.72, 'white');
      }
      glow(0, 2, 15, col, 0.74);
      ctx.restore();
    }
    p(-5, -7, 4, 7, dark);
    p(1, -7, 4, 7, dark);
    p(-4, -6, 2, 4, shadow);
    p(2, -6, 2, 4, mid);
    p(-5, -2, 5, 2, edge);
    p(1, -2, 6, 2, edge);
    p(-5, -2, 5, 0.6, '#967b83');
    p(2, -2, 5, 0.6, rim);
    const bob = Math.round(Math.cos(t * 1.7 + side) * 0.52) * 0.45;
    ctx.translate(0, bob);
    // radio, tanks, seams, collar
    p(-8, -15, 5, 10, dark);
    p(-9, -13, 1, 6, dark);
    p(-8, -14, 3, 8, shadow);
    p(-8, -12, 2, 4, '#37405c');
    p(-8, -14, 3, 1, mid);
    p(-7, -21, 0.7, 6, edge);
    p(-7.25, -21, 1.2, 1.2, rim);
    p(-5, -14, 10, 9, edge);
    p(-4, -13, 8, 6, shadow);
    p(-2, -13, 6, 5, white);
    p(2, -10, 2, 2, edge);
    p(3, -10, 1, 1, col);
    p(-4, -7, 8, 1, dark);
    p(-2, -7, 3, 1, mid);
    p(4, -13, 2, 6, edge);
    p(4, -12, 1.4, 4, mid);
    p(4, -9, 2.5, 1.5, white);
    // fluttering scarf
    for (let i = 0; i < 13; i++) {
      const oy = Math.round(Math.sin(i * 0.49 - t * 3.1 + side) * i * 0.13 - i * 0.13);
      p(-3 - i, -14 + oy, 1.1, i < 9 ? 2 : 1.2, mid);
      if (i < 8) p(-3 - i, -14 + oy, 1.1, 0.6, rim);
    }
    p(-5, -13, 4, 7, edge);
    p(-5, -13, 3, 4, mid);
    p(-5, -13, 3, 1, white);
    p(-5, -9, 3, 1, rim);
    p(-4.5, -8, 2.5, 1.8, '#465071');
    // shaded helmet with specular inset visor
    p(-4, -24, 8, 1, dark);
    p(-6, -23, 12, 2, dark);
    p(-7, -21, 14, 6, dark);
    p(-5, -15, 10, 2, dark);
    p(-4, -23, 8, 1, rim);
    p(-5, -22, 11, 7, white);
    p(-6, -21, 4, 6, shadow);
    p(-4, -21, 3, 6, mid);
    p(-2, -22, 3, 7, rim);
    p(-4, -15, 8, 1, shadow);
    p(-1, -21, 7, 6, dark);
    p(6, -20, 1, 4, dark);
    p(0, -20, 6, 4, '#222843');
    p(1, -20, 5, 1, '#a36b71');
    p(2, -19, 4, 1, '#4b445a');
    p(4, -20, 2, 1, '#ffe6b6');
    p(5, -17, 1, 1, mid);
    p(-7, -19, 3, 3, edge);
    p(-6.5, -18.5, 2, 2, mid);
    p(-4, -14, 9, 1.5, mid);
    p(1, -14, 3, 0.7, rim);
    ctx.restore();
  }
  function beacon(xx, c, dir, t) {
    ctx.save();
    ctx.translate(xx, base);
    const u = unit;
    rect(-3 * u, -1.8 * u, 6 * u, 2 * u, '#121836');
    rect(-2.3 * u, -2.4 * u, 4.6 * u, 1.2 * u, '#42445a');
    rect(-1 * u, -6 * u, 2 * u, 4 * u, '#141229');
    rect(-0.5 * u, -6 * u, 1 * u, 3.5 * u, c);
    const top = -7 * u;
    glow(0, top, 10 * u, c, 0.62);
    ring(0, top, u * 2.25, '#140f29', u * 1.25);
    ring(0, top, u * 2.05, c, u);
    rect(-0.75 * u, top - 0.75 * u, 1.5 * u, 1.5 * u, 'white');
    if (!state.linked) {
      const q = (t * 0.51 + dir * 0.2) % 1;
      ctx.globalAlpha = 0.75 * (1 - q);
      ring(0, top, 3.2 * u + q * 4 * u, c, 1.4);
    }
    ctx.restore();
  }
  function bridge(t) {
    const y0 = base - 7 * unit;
    const linked = state.linked;
    const f = linked ? clamp((performance.now() - state.linkTime) / 620, 0, 1) : state.progress;
    const cross = state.phase === 'quantum' || state.phase === 'stream';
    const count = Math.max(14, Math.floor(gap / 14));
    const height = (v) =>
      y0 + Math.sin(v * Math.PI) * (Math.min(28, gap * 0.058) + (state.bend || 0) * w);
    const col = ctx.createLinearGradient(left, 0, right, 0);
    col.addColorStop(0, theme[0]);
    col.addColorStop(0.5, '#fff5d4');
    col.addColorStop(1, theme[1]);
    ctx.save();
    if (!linked) {
      ctx.setLineDash([5, 7]);
      ctx.lineDashOffset = -t * 7;
      ctx.beginPath();
      ctx.moveTo(left, y0);
      for (let i = 1; i <= count; i++) ctx.lineTo(left + (gap * i) / count, height(i / count));
      ctx.strokeStyle = '#ffefd9';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (f > 0) {
      for (let i = 0; i < count; i++) {
        const q = i / count,
          r = (i + 1) / count;
        if (q > f) break;
        const px = left + gap * q,
          next = left + gap * Math.min(f, r),
          y1 = height(q),
          y2 = height(r);
        ctx.globalAlpha = clamp((f - q) * count, 0, 1);
        line(px, y1 + 4, next, y2 + 4, '#1b172d', 5);
        line(px, y1, next, y2, col, 2.4);
        line(px, y1 + 7, next, y2 + 7, col, 1);
        if (i % 2 === 0) line(px, y1, px + 5, y1 + 7, col, 1.2);
      }
      ctx.globalAlpha = 1;
      if (linked && state.twisted) {
        for (let j = 0; j < 2; j++) {
          let prev;
          for (let i = 0; i <= 80; i++) {
            const q = i / 80,
              xx = left + gap * q,
              yy = height(q) + 3 + (j ? 1 : -1) * Math.tanh(10 * (q - 0.5)) * 5;
            if (prev) line(prev[0], prev[1], xx, yy, theme[j], 1.9);
            prev = [xx, yy];
          }
        }
      }
      if (cross) {
        for (let i = 0; i < 2; i++) {
          const u = (t * 0.48 + i * 0.5) % 1;
          const q = i ? u : 1 - u;
          glow(left + gap * q, height(q), 24, theme[i], 0.85);
          ring(left + gap * q, height(q), 4, '#fff', 3);
        }
      }
      if (f < 1) glow(left + gap * f, height(f), 25, '#fffac9');
    }
    ctx.restore();
    beacon(left, theme[0], 0, t);
    beacon(right, theme[1], 1, t);
  }
  function draw(ms) {
    if (!w || box.closest('[hidden]')) return;
    const t = state.motion ? ms * 0.001 : 1.8;
    drawSky(t);
    bridge(t);
    let f = state.flight;
    if (f) {
      f.u = clamp((ms - f.start) / f.duration, 0, 1);
      if (f.u >= 1) state.flight = null;
    }
    pilot(0, t, f);
    pilot(1, t, f);
  }
  function frame(ms) {
    if (!box.closest('[hidden]') && ms - last >= 30 && (state.motion || state.drag)) {
      draw(ms);
      last = ms;
    }
    requestAnimationFrame(frame);
  }
  function fly(a, b, ok, duration = 840) {
    if (state.motion) state.flight = { a, b, ok, duration, start: performance.now(), u: 0 };
  }
  function reset(phase, hue, motion) {
    state.phase = phase;
    if (phase !== 'link' && !state.linked) state.linkTime = performance.now() - (motion ? 0 : 1000);
    state.linked = phase !== 'link';
    state.motion = motion;
    if (phase === 'link') state.progress = 0;
    state.hue = hue;
    image = planets[hue] || planets.umbra;
    size();
  }
  function progress(sx) {
    return clamp((sx - canvas.getBoundingClientRect().left - left) / gap, 0, 1);
  }
  new ResizeObserver(size).observe(box);
  image.onload = size;
  size();
  requestAnimationFrame(frame);
  host.Stage = { state, reset, fly, progress, size };
})(this);
