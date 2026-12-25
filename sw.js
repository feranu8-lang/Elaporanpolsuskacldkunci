const V = 'polsuska-2.22.0';
const FILES = ['./', 'index.html', 'manifest.webmanifest', 'icon-192.png', 'icon-512.png', 'icon-maskable-512.png', 'apple-touch-icon.png', 'baca.js', 'baca.bin'];
self.addEventListener('install', e => { e.waitUntil(caches.open(V).then(c => c.addAll(FILES.map(f => new Request(f, { cache: 'reload' })))).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(k => Promise.all(k.filter(x => x !== V).map(x => caches.delete(x)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const r = e.request;
  if (r.method !== 'GET' || new URL(r.url).pathname.endsWith('/versi.json')) return;
  if (r.mode === 'navigate') {
    let simpan;
    const jaring = fetch(r).then(res => { if (res.ok) { const cp = res.clone(); simpan = caches.open(V).then(c => c.put('index.html', cp)); } return res; });
    e.waitUntil(jaring.then(() => simpan).catch(() => {}));
    const simpanan = () => caches.match('index.html');
    e.respondWith(Promise.race([
      jaring.catch(() => simpanan().then(h => h || Response.error())),
      new Promise(ok => setTimeout(() => simpanan().then(h => { if (h) ok(h); }), 2500))
    ]));
    return;
  }
  e.respondWith(caches.match(r).then(hit => hit || fetch(r)));
});
