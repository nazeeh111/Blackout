/* Produce browser proofs with the real serializer. Python checks every byte
   that a separate consumer would receive, including large integer axes. */
const Flight = require('../web/core.js');
const Mesh = require('../web/mesh.js');
const read = (p) => require('../' + p + '.json');
const trials = [];
function add(proof) {
  if (!proof) throw Error('Missing witness');
  trials.push(proof);
}
for (const trace of ['azure', 'llm']) {
  const t = read('data/' + trace + '-windows');
  const report = trace === 'azure' ? read('results/dispatch') : read('results/inference').default;
  for (const patch of ['as built', report.classical.patch]) {
    for (const row of Mesh.capacity(t, report, patch).contexts) add(row.proof);
  }
}
const contexts = trials.length;
const uniform = Flight.seed(17707);
for (let i = 0; i < 96; i++) {
  const rows = (i % 6) + 1,
    cols = ((i * 7 + Math.floor(i / 6)) % 6) + 1;
  const m = Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => Math.floor(199 * uniform()) - 99),
  );
  if (!Flight.weight(m)) m[0][0] = 1;
  add(Flight.certify(m).witness);
}
const small = trials.length;
for (let a = 1; a <= 99; a++)
  for (let b = a; b <= 99; b++)
    for (let c = b; c <= 99; c++) {
      const conductance = (a * b * c) / (a * b + a * c + b * c),
        w = Math.ceil(conductance);
      if (w > a || w === conductance || w - conductance >= 0.0005) continue;
      add(
        Flight.certify([
          [a, b],
          [c, -w],
        ]).witness,
      );
    }
for (const scale of [10000, 1000000, 100000000]) {
  add(
    Flight.certify(
      [
        [3 * scale, 3 * scale],
        [3 * scale, -scale - 1],
      ],
      1e9,
    ).witness,
  );
}
process.stdout.write(Flight.serialize({ contexts, small, proofs: trials }));
