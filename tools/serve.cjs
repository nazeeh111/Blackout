/* An optional static preview. No uploads, shell, directory listing or file serving outside the manifest. */
const http = require('node:http');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const types = {
  css: 'text/css',
  js: 'text/javascript',
  html: 'text/html',
  ttf: 'font/ttf',
  png: 'image/png',
  svg: 'image/svg+xml',
};
const urls = [
  'index.html',
  'art/badge.svg',
  'art/umbra.png',
  'art/cirrus.png',
  'art/halo.png',
  'fonts/space.ttf',
  'fonts/plex.ttf',
  'records.js',
  'style.css',
  'app.js',
  'research.js',
  'mesh.js',
  'memory.js',
  'scene.js',
  'core.js',
];
const server = http.createServer((req, res) => {
  const key = req.url === '/' ? 'index.html' : req.url.slice(1);
  if (
    !['GET', 'HEAD'].includes(req.method) ||
    !urls.includes(key) ||
    req.headers.host !== '127.0.0.1:' + server.address().port
  ) {
    res.writeHead(404);
    return res.end();
  }
  res.setHeader('Content-Type', types[key.split('.').at(-1)]);
  res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Cache-Control', 'no-store');
  try {
    res.end(readFileSync(path.join(__dirname, '..', 'web', key)));
  } catch {
    res.writeHead(404);
    res.end();
  }
});
server.listen(0, '127.0.0.1', () =>
  console.log('Preview http://127.0.0.1:' + server.address().port + '/'),
);
