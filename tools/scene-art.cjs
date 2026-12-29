/* Render the actual stage without a browser. The saved art omits HTML controls.
   Optional, for the artwork in the documentation. Requires @napi-rs/canvas. */
const path = require('node:path'),
  fs = require('node:fs'),
  vm = require('node:vm');
const { createCanvas, loadImage, GlobalFonts } = require('@napi-rs/canvas');
const F = require('../web/core');
const root = path.resolve(__dirname, '..'),
  dir = path.join(root, 'web');
const run = (w, h, img, phase) => {
  const canvas = createCanvas(w, h),
    coords = {};
  const box = {
    style: { setProperty: (k, x) => (coords[k.slice(2)] = parseFloat(x)) },
    closest: () => null,
  };
  canvas.getBoundingClientRect = () => ({ width: w, height: h, left: 0 });
  canvas.parentElement = box;
  let draw;
  let first = true;
  const imageProxy = function () {
    if (first) {
      first = false;
      return img;
    }
    return {};
  };
  const context = {
    Flight: F,
    window: { devicePixelRatio: 1 },
    Image: imageProxy,
    performance: { now: () => 1700 },
    document: { getElementById: () => canvas },
    ResizeObserver: class {
      observe() {}
    },
    requestAnimationFrame: (f) => {
      draw = f;
      return 1;
    },
  };
  vm.runInNewContext(
    fs
      .readFileSync(path.join(dir, 'scene.js'), 'utf8')
      .replace(/image\.src\s*=\s*['"]art\/umbra\.png['"];?/, ''),
    context,
  );
  context.Stage.reset(phase, '', false);
  draw(2300);
  return { canvas, coords };
};
async function render() {
  GlobalFonts.registerFromPath(path.join(dir, 'fonts/space.ttf'), 'Space');
  const img = await loadImage(path.join(dir, 'art/umbra.png'));
  const out = process.argv[2] || 'docs';
  fs.mkdirSync(out, { recursive: true });
  for (const [w, h, p, k] of [
    [1440, 597, 'link', 'crossing'],
    [390, 450, 'link', 'small'],
    [1280, 500, 'quantum', 'pair'],
    [1780, 477, 'link', 'wide'],
  ]) {
    const { canvas, coords } = run(w, h, img, p);
    console.log(k, coords);
    fs.writeFileSync(path.join(out, k + '.png'), canvas.toBuffer('image/png'));
  }
}
if (require.main === module) render();
