/* Pembaca LKDR di HP. Model huruf: Tesseract tessdata_fast (Apache License 2.0). */
/* Mesin baca huruf: menjalankan model LSTM Tesseract (tessdata_fast "ind", lisensi Apache 2.0) langsung di HP */
function Mesin(bin, huruf) { // bin: ArrayBuffer komponen lstm; huruf: [kode] -> karakter
  var dv = new DataView(bin), p = 0;
  function i8() { return dv.getInt8(p++); } function i32() { p += 4; return dv.getInt32(p - 4, true); }
  function str() { var n = i32(), s = ''; while (n--) s += String.fromCharCode(dv.getUint8(p++)); return s; }
  function bobot() { var m = dv.getUint8(p++), a = i32(), b = i32(), w, r, c; p++; var q = new Int8Array(bin, p, a * b); p += a * b; var k = i32(), sk = []; while (k--) { sk.push(dv.getFloat64(p, true)); p += 8; }
    w = new Float32Array(a * b); for (r = 0; r < a; r++) for (c = 0; c < b; c++) w[r * b + c] = q[r * b + c] * sk[r]; return { a: a, b: b, w: w }; }
  function jaring() {
    var t = i8(); if (t === 0) t = str(); p += 2; var fl = i32(), ni = i32(), no = i32(); i32(); str(); var o = { t: t, ni: ni, no: no }, k;
    if (t === 'Input') p += 20; else if (t === 'Convolve' || t === 'Maxpool') { o.x = i32(); o.y = i32(); }
    else if (t === 'Series' || t === 'RTLReversed' || t === 'XYTranspose') { k = i32(); o.s = []; while (k--) o.s.push(jaring()); if (fl & 64) { k = i32(); p += 4 * k; } }
    else if (t === 'LSTM' || t === 'SummLSTM') { i32(); o.g = [bobot(), bobot(), bobot(), bobot()]; } else o.g = bobot();
    return o;
  }
  /* tabel tanh dan sigmoid supaya cepat di HP */
  var TN = new Float32Array(4098), SG = new Float32Array(4098), z; for (z = 0; z < 4098; z++) { TN[z] = Math.tanh((z - 2048) / 256); SG[z] = 1 / (1 + Math.exp(-(z - 2048) / 256)); }
  function tab(T, x) { var u = x * 256 + 2048; if (u <= 0) return T[0]; if (u >= 4096) return T[4096]; var i = u | 0; return T[i] + (T[i + 1] - T[i]) * (u - i); }
  var akar = jaring(); str(); i32(); i32(); i32(); var kosong = i32();
  function kali(m, x, n, out) { var w = m.w, b = m.b, a = m.a, r, c, s, o = 0, n4 = n - n % 8; for (r = 0; r < a; r++) { s = w[o + n]; for (c = 0; c < n4; c += 8) s += w[o + c] * x[c] + w[o + c + 1] * x[c + 1] + w[o + c + 2] * x[c + 2] + w[o + c + 3] * x[c + 3] + (w[o + c + 4] * x[c + 4] + w[o + c + 5] * x[c + 5] + w[o + c + 6] * x[c + 6] + w[o + c + 7] * x[c + 7]); for (; c < n; c++) s += w[o + c] * x[c]; out[r] = s; o += b; } }
  // peta: {h,w,d,v} urutan baris-mayor
  function lstm(o, a, ringkas) {
    var ns = o.no, ni = a.d, h = a.h, w = a.w, x = new Float32Array(ni + ns), st = new Float32Array(ns), g = [0, 1, 2, 3].map(function () { return new Float32Array(ns); }), out = new Float32Array(h * (ringkas ? 1 : w) * ns), y, t, j, s, c;
    for (y = 0; y < h; y++) { st.fill(0); x.fill(0);
      for (t = 0; t < w; t++) { x.set(a.v.subarray((y * w + t) * ni, (y * w + t + 1) * ni)); for (j = 0; j < 4; j++) kali(o.g[j], x, ni + ns, g[j]);
        for (j = 0; j < ns; j++) { s = st[j] * tab(SG, g[2][j]) + tab(TN, g[0][j]) * tab(SG, g[1][j]); s = s > 100 ? 100 : s < -100 ? -100 : s; st[j] = s; c = tab(TN, s) * tab(SG, g[3][j]); x[ni + j] = c; }
        if (!ringkas) out.set(x.subarray(ni), (y * w + t) * ns); }
      if (ringkas) out.set(x.subarray(ni), y * ns); }
    return { h: h, w: ringkas ? 1 : w, d: ns, v: out };
  }
  function jalan(o, a) {
    var i, j, k, d, y, x, v, r;
    switch (o.t) {
      case 'Input': return a;
      case 'Series': o.s.forEach(function (n) { a = jalan(n, a); }); return a;
      case 'Convolve': d = a.d; v = new Float32Array(a.h * a.w * o.no); k = 0;
        for (y = 0; y < a.h; y++) for (x = 0; x < a.w; x++) for (i = -o.x; i <= o.x; i++) for (j = -o.y; j <= o.y; j++) { var yy = y + j, xx = x + i, ok = yy >= 0 && yy < a.h && xx >= 0 && xx < a.w; for (r = 0; r < d; r++) v[k++] = ok ? a.v[(yy * a.w + xx) * d + r] : 0; } return { h: a.h, w: a.w, d: o.no, v: v };
      case 'Tanh': case 'Softmax': v = new Float32Array(a.h * a.w * o.no); r = new Float32Array(o.no); for (i = 0; i < a.h * a.w; i++) { kali(o.g, a.v.subarray(i * a.d, (i + 1) * a.d), a.d, r); if (o.t === 'Tanh') for (j = 0; j < o.no; j++) r[j] = Math.tanh(r[j]); else { var mx = -1e9, sm = 0; for (j = 0; j < o.no; j++) if (r[j] > mx) mx = r[j]; for (j = 0; j < o.no; j++) sm += r[j] = Math.exp(r[j] - mx); for (j = 0; j < o.no; j++) r[j] /= sm; } v.set(r, i * o.no); } return { h: a.h, w: a.w, d: o.no, v: v };
      case 'Maxpool': d = a.d; var H = Math.floor(a.h / o.y), W = Math.floor(a.w / o.x); v = new Float32Array(H * W * d).fill(-9); for (y = 0; y < H * o.y; y++) for (x = 0; x < W * o.x; x++) for (r = 0; r < d; r++) { k = (Math.floor(y / o.y) * W + Math.floor(x / o.x)) * d + r; j = a.v[(y * a.w + x) * d + r]; if (j > v[k]) v[k] = j; } return { h: H, w: W, d: d, v: v };
      case 'XYTranspose': return putar(jalan(o.s[0], putar(a)));
      case 'RTLReversed': return balik(jalan(o.s[0], balik(a)));
      case 'LSTM': return lstm(o, a, false); case 'SummLSTM': return lstm(o, a, true);
    } throw new Error(o.t);
  }
  function putar(a) { var v = new Float32Array(a.v.length), d = a.d; for (var y = 0; y < a.h; y++) for (var x = 0; x < a.w; x++) v.set(a.v.subarray((y * a.w + x) * d, (y * a.w + x + 1) * d), (x * a.h + y) * d); return { h: a.w, w: a.h, d: d, v: v }; }
  function balik(a) { var v = new Float32Array(a.v.length), d = a.d; for (var y = 0; y < a.h; y++) for (var x = 0; x < a.w; x++) v.set(a.v.subarray((y * a.w + x) * d, (y * a.w + x + 1) * d), (y * a.w + a.w - 1 - x) * d); return { h: a.h, w: a.w, d: d, v: v }; }
  /* baris: abu-abu 0..1, tinggi 36. Hasil: {teks, yakin (rata-rata)} */
  this.baca = function (g, w) {
    var mn = [], mx = [], y = 18 * w, x, v = new Float32Array(36 * w);
    for (x = 1; x < w - 1; x++) { var q = g[y + x], a = g[y + x - 1], b = g[y + x + 1]; if ((q < a && q <= b) || (q <= a && q < b)) mn.push(q); if ((q > a && q >= b) || (q >= a && q > b)) mx.push(q); }
    if (!mn.length) mn = [0]; if (!mx.length) mx = [1]; mn.sort(function (a, b) { return a - b; }); mx.sort(function (a, b) { return a - b; });
    var hit = mn[Math.floor(mn.length * .25)], pt = mx[Math.floor(mx.length * .75)], k = Math.max((pt - hit) / 2, .004); for (x = 0; x < v.length; x++) v[x] = Math.max(-1, Math.min(1, (g[x] - hit) / k - 1));
    var o = jalan(akar, { h: 36, w: w, d: 1, v: v }), t = '', yk = [], pr = -1, jm = 0, n = 0, i, j;
    for (i = 0; i < o.w; i++) { var bi = 0, bv = -1; for (j = 0; j < o.d; j++) if (o.v[i * o.d + j] > bv) { bv = o.v[i * o.d + j]; bi = j; } if (bi !== kosong) { if (bi !== pr) { t += huruf[bi]; for (j = 0; j < huruf[bi].length; j++) yk.push(bv); n++; jm += bv; } else if (bv > yk[yk.length - 1]) yk[yk.length - 1] = bv; } pr = bi; }
    return { teks: t.trim(), yakin: n ? jm / n : 0, per: yk.slice(t.length - t.trimStart().length) };
  };
}
/* ===== Baca LKDR langsung di HP: cari baris -> baca huruf -> susun data ===== */
/* abu: Uint8 (0..255) w*h. Hasil: [{x,y,g(Float32 36*w),w}] urut dari atas */
function cariBaris(abu, W, H, ulang, pendek) {
  var K = 4, w = Math.floor(W / K), h = Math.floor(H / K), s = new Float32Array(w * h), i, j, x, y, a, b, c;
  for (y = 0; y < h; y++) for (x = 0; x < w; x++) { a = 0; for (j = 0; j < K; j++) for (i = 0; i < K; i++) { b = abu[(y * K + j) * W + x * K + i]; if (b > a) a = b; } s[y * w + x] = a; }
  function lewat(f, r) { var o = new Float32Array(w * h), t = new Float32Array(w * h), k, v, n; for (y = 0; y < h; y++) for (x = 0; x < w; x++) { v = 0; n = 0; for (k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) { v = f ? Math.max(v, s[y * w + k]) : v + s[y * w + k]; n++; } t[y * w + x] = f ? v : v / n; } for (y = 0; y < h; y++) for (x = 0; x < w; x++) { v = 0; n = 0; for (k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) { v = f ? Math.max(v, t[k * w + x]) : v + t[k * w + x]; n++; } o[y * w + x] = f ? v : v / n; } s = o; }
  /* terang kertas: maksimum lalu minimum (penutupan), supaya tepi lipatan dan bayangan tajam tidak jadi noda hitam */
  function maks(p, r) { var t = new Float32Array(w * h), o = new Float32Array(w * h), k, v; for (y = 0; y < h; y++) for (x = 0; x < w; x++) { v = -1e9; for (k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) if (p[y * w + k] > v) v = p[y * w + k]; t[y * w + x] = v; } for (y = 0; y < h; y++) for (x = 0; x < w; x++) { v = -1e9; for (k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) if (t[k * w + x] > v) v = t[k * w + x]; o[y * w + x] = v; } return o; }
  function balikS() { for (var k = 0; k < s.length; k++) s[k] = -s[k]; }
  lewat(true, 4); balikS(); s = maks(s, 4); balikS(); lewat(false, 2);
  // tingkat gelap tinta: supaya foto pudar pun terbaca
  var hg = new Int32Array(101), hn = 0, cari = 0, dk = 0; for (y = Math.floor(H * .15); y < H * .7; y += 3) for (x = Math.floor(W * .2); x < W * .8; x += 3) { a = s[Math.min(h - 1, Math.floor(y / K)) * w + Math.min(w - 1, Math.floor(x / K))]; hg[Math.min(100, Math.round(abu[y * W + x] / Math.max(a, 1) * 100))]++; hn++; } while (dk < 60 && (cari += hg[dk]) < hn * .012) dk++; dk = Math.max(.1, Math.min(.6, dk / 100)); var lo = dk + (1 - dk) * .28, rt = (1 - dk) * .5;
  var n = new Float32Array(W * H), bin = new Uint8Array(W * H);
  for (y = 0; y < H; y++) { var fy = Math.min(h - 1.001, Math.max(0, (y - K / 2) / K)), y0 = Math.floor(fy), ty = fy - y0; for (x = 0; x < W; x++) { var fx = Math.min(w - 1.001, Math.max(0, (x - K / 2) / K)), x0 = Math.floor(fx), tx = fx - x0, q = y0 * w + x0, bg = (s[q] * (1 - tx) + s[q + 1] * tx) * (1 - ty) + (s[q + w] * (1 - tx) + s[q + w + 1] * tx) * ty; a = (abu[y * W + x] / Math.max(bg, 1) - lo) / rt; a = a < 0 ? 0 : a > 1 ? 1 : a; n[y * W + x] = a; bin[y * W + x] = a < .55 ? 1 : 0; } }
  // garis bawah dan garis tabel dihapus dari peta huruf supaya huruf tidak menempel jadi satu
  for (y = 0; y < H; y++) for (x = 0, a = 0; x <= W; x++) if (x < W && bin[y * W + x]) a++; else { if (a >= 32) for (i = x - a; i < x; i++) bin[y * W + i] = 0; a = 0; }
  // komponen terhubung
  var komp = [], tum = new Int32Array(W * H);
  for (i = 0; i < W * H; i++) if (bin[i] === 1) { var top = 0, x1 = W, x2 = 0, y1 = H, y2 = 0, nn = 0; tum[top++] = i; bin[i] = 2; while (top) { c = tum[--top]; x = c % W; y = (c - x) / W; nn++; if (x < x1) x1 = x; if (x > x2) x2 = x; if (y < y1) y1 = y; if (y > y2) y2 = y; for (j = -1; j <= 1; j++) for (a = -1; a <= 1; a++) { var xx = x + a, yy = y + j; if (xx >= 0 && xx < W && yy >= 0 && yy < H) { b = yy * W + xx; if (bin[b] === 1) { bin[b] = 2; tum[top++] = b; } } } } komp.push({ x1: x1, x2: x2, y1: y1, y2: y2, n: nn, h: y2 - y1 + 1, w: x2 - x1 + 1 }); }
  // huruf: tinggi wajar. Tinggi huruf besar ditaksir dari sebaran
  var kd = komp.filter(function (k) { return k.h >= 9 && k.h <= 90 && k.w >= 3 && k.w < k.h * 2.2 && k.n > 20; }), hs = kd.map(function (k) { return k.h; }).sort(function (a, b) { return a - b; }); if (hs.length < 40) return [];
  var T = hs[Math.floor(hs.length * .7)];
  var hu = komp.filter(function (k) { return k.h >= T * .45 && k.h <= T * 2.1 && k.w >= T * .1 && k.w <= T * 26 && k.n > T * T * .05; }).sort(function (a, b) { return a.x1 - b.x1; });
  var baris = [];
  hu.forEach(function (k) { var pilih = null, sk = 1e9, bawah = k.y2; baris.forEach(function (l) { var u = l.k.slice(-6), gap = k.x1 - l.x2; if (gap > T * 2.6 || gap < -T * 1.2) return; var ys = u.map(function (z) { return z.y2; }).sort(function (a, b) { return a - b; }), dy = Math.abs(bawah - ys[ys.length >> 1]), te = Math.abs((k.y1 + k.y2) / 2 - (l.k[l.k.length - 1].y1 + l.k[l.k.length - 1].y2) / 2); var d = Math.min(dy, te) + Math.max(0, gap) * .05; if (Math.min(dy, te) < T * .5 && d < sk) { sk = d; pilih = l; } }); if (!pilih) baris.push({ k: [k], x2: k.x2 }); else { pilih.k.push(k); pilih.x2 = Math.max(pilih.x2, k.x2); } });
  if (!ulang) { // kemiringan foto: median dari baris panjang
    var mr = []; baris.forEach(function (l) { if (l.k.length < 14) return; var a = l.k.slice(0, 5), b = l.k.slice(-5), md = function (u, f) { return u.map(f).sort(function (p, q) { return p - q; })[u.length >> 1]; }; mr.push((md(b, function (z) { return z.y2; }) - md(a, function (z) { return z.y2; })) / (b[2].x1 - a[2].x1)); });
    mr.sort(function (a, b) { return a - b; }); var m0 = mr.length > 4 ? mr[mr.length >> 1] : 0;
    if (Math.abs(m0) > .012 && Math.abs(m0) < .45) { var sd = Math.atan(m0), cs = Math.cos(sd), sn = Math.sin(sd), R2 = new Uint8Array(W * H), cx = W / 2, cy = H / 2; for (y = 0; y < H; y++) for (x = 0; x < W; x++) { var u0 = cx + (x - cx) * cs - (y - cy) * sn, v0 = cy + (x - cx) * sn + (y - cy) * cs, ui = Math.floor(u0), vi = Math.floor(v0); if (ui < 0 || vi < 0 || ui >= W - 1 || vi >= H - 1) { R2[y * W + x] = 128; continue; } var fu = u0 - ui, fv = v0 - vi, qq = vi * W + ui; R2[y * W + x] = (abu[qq] * (1 - fu) + abu[qq + 1] * fu) * (1 - fv) + (abu[qq + W] * (1 - fu) + abu[qq + W + 1] * fu) * fv; } return cariBaris(R2, W, H, true, pendek); }
  }
  var out = [];
  baris.forEach(function (l) {
    if (l.k.length < (pendek ? 2 : 4) && l.x2 - l.k[0].x1 < T * (pendek ? 1 : 4)) return; var x1 = l.k[0].x1, x2 = l.x2, h1 = l.k.map(function (k) { return k.h; }).sort(function (a, b) { return a - b; }), t = Math.min(T * 1.25, Math.max(T * .8, h1[Math.floor(h1.length * .75)]));
    // garis dasar: median bergerak dari sisi bawah huruf
    var tx = [], ty = []; l.k.forEach(function (k, i) { var u = l.k.slice(Math.max(0, i - 6), i + 7), c0 = (k.x1 + k.x2) / 2, md = function (q) { q.sort(function (a, b) { return a - b; }); return q[q.length >> 1]; }, sl = [], p, q; for (p = 0; p < u.length; p++) for (q = p + 1; q < u.length; q++) { var dx = u[q].x1 + u[q].x2 - u[p].x1 - u[p].x2; if (dx > T * 3) sl.push((u[q].y2 - u[p].y2) * 2 / dx); } var mi = sl.length > 5 ? Math.max(-.25, Math.min(.25, md(sl))) : 0; tx.push(c0); ty.push(md(u.map(function (z) { return z.y2 - mi * ((z.x1 + z.x2) / 2 - c0); }))); });
    var sy = ty.map(function (_, i) { var r = Math.min(3, i, ty.length - 1 - i), u = ty.slice(i - r, i + r + 1); return u.reduce(function (a, b) { return a + b; }) / u.length; });
    function potong(kl, gs) { var x, y, q, sk = t * kl / 36, pj = Math.round((x2 - x1 + t * .7) / sk); if (pj < 40 || pj > 4000) return null; var g = new Float32Array(36 * pj), z = 0;
    for (x = 0; x < pj; x++) { var X = x1 - t * .35 + x * sk; while (z < tx.length - 2 && X > tx[z + 1]) z++; var f = tx.length > 1 ? Math.max(0, Math.min(1, (X - tx[z]) / Math.max(1, tx[z + 1] - tx[z]))) : 0, dasar = sy[z] * (1 - f) + (sy[z + 1] === undefined ? sy[z] : sy[z + 1]) * f;
      for (y = 0; y < 36; y++) { var Y = dasar - t * (1.36 + (kl - 1.8) * .6 + gs) + (y + .5) * sk, xi = Math.floor(X), yi = Math.floor(Y), ax = X - xi, ay = Y - yi, v = 1; if (xi >= 0 && xi < W - 1 && yi >= 0 && yi < H - 1) { q = yi * W + xi; v = (n[q] * (1 - ax) + n[q + 1] * ax) * (1 - ay) + (n[q + W] * (1 - ax) + n[q + W + 1] * ax) * ay; } g[y * pj + x] = v; } }
    return { g: g, w: pj }; }
    out.push({ x: x1, x2: x2, y: sy[0], t: t, potong: potong });
  });
  return out.sort(function (a, b) { return a.y - b.y; });
}
var BLN = { januari: 1, februari: 2, maret: 3, april: 4, mei: 5, juni: 6, juli: 7, agustus: 8, september: 9, oktober: 10, november: 11, desember: 12 };
function jarak(a, b) { var d = [], i, j, p, t; for (j = 0; j <= b.length; j++) d[j] = j; for (i = 1; i <= a.length; i++) { p = d[0]; d[0] = i; for (j = 1; j <= b.length; j++) { t = d[j]; d[j] = Math.min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] === b[j - 1] ? 0 : 1)); p = t; } } return d[b.length]; }
function angka(s) { return s.replace(/[OQDo]/g, '0').replace(/[Il|!]/g, '1').replace(/[S$s]/g, '5').replace(/B/g, '8').replace(/Z/g, '2').replace(/[^0-9]/g, ''); }
/* kode stasiun: huruf yang mirip dibetulkan; kode tak dikenal dicocokkan ke satu-satunya kode terdekat dan ditandai */
var STA = 'GMR PSE JAKK MRI JNG BKS CKR CKP BD KAC TSM BJR CN CNP TG TGL PK BTG SMT SMC NBO WLR KGT ABA GD SLO SK PWS YK LPN KTA KYA PWT CP SBI SGU SDA ML BL KD KTS MN CU BJ LMG JR PB BWI KTG CLP GB PSR WDU BLA DPL MER RK SG BMG KRO PRK SRJ KA'.split(' ');
function stasiun(k) { k = k.replace(/[!|1]/g, 'I').replace(/8/g, 'B').replace(/0/g, 'O').replace(/5/g, 'S').replace(/[0-9]/g, ''); if (STA.indexOf(k) >= 0) return { k: k }; var a = STA.filter(function (z) { return z.length === k.length && z.length > 2 && jarak(z, k) === 1; }); return { k: a.length === 1 ? a[0] : k, r: 1 }; }
/* nama KA yang terpotong atau salah satu-dua huruf dilengkapi dari daftar, lalu ditandai supaya diperiksa */
/* mesin baca tidak mengenal huruf Q dan selalu membacanya O. Nama ber-Q yang lazim dikembalikan ejaannya; bentuk O-nya bukan nama yang wajar */
var NQ = {}; 'ABDULHAQ ABDULKHOLIQ ABDULQODIR AFIQ AFIQAH AINULYAQIN ANIQ ANIQOH AQIL AQILA AQILAH AQSA AQSHA AQSHO AQSO ARRAZAQ ASHIDDIQI ASHIDIQI ASHSHIDDIQ ASHSHIDDIQI ASSHIDDIQ ASSHIDIQ ASSIDDIQ ASSIDDIQI ASSIDIQ ASSIDIQI ATIQ ATIQAH ATIQOH BAEHAQI BAIHAQI BAIHAQY BARIQ CHALIQ CHOLIQ DHIYAULHAQ DIAULHAQ DLIYAULHAQ DZULFIQAR DZULFIQOR DZULFIQRI FAIQ FAIQOH FAIQUL FAQIH FAQIHUDDIN FAQIHUDIN FAROUQ FARUQ FARUQI FIQI FIQIH FIQRI FIQRY FURQAN FURQON FURQONI HAQ HAQI HAQIQI HAQQI IQBAL ISCHAQ ISHAQ ISKHAQ ISROQ ISTIQFAR ISTIQFARIN ISTIQLAL ISTIQOMAH ISYROQ KHALIQ KHOLIQ LUQMAN LUQMANUL MAQBUL MAQRUS MAQSUDI MAQSUM MARZUQ MARZUQI MARZUQIN MASRUQ MASRUQI MASRUQIN MISBAKHULHAQ MUFARRIQ MUQBIL MUQODDAS MUQODDIM MUQOFFA MUQOROBIN MUQORROBIN MUQSITH MUQTADIR MUSHADDIQ MUSHODIQ MUSODIQ MUSTAQFIRIN MUSTAQIIM MUSTAQIM MUSYAFIQ MUTAQIN MUTTAQIEN MUTTAQIIN MUTTAQIN NAQIB NAQIBUL NURULHAQ QADRI QADRY QALBI QALBY QISTHI QISTI QODIR QODIRIN QODRI QOIRUL QOLBI QOLBY QOMAR QOMARI QOMARIAH QOMARIYAH QOMARUDDIN QOMARUDIN QORI QORIB QOSIM QOSIMIN QOSIMUDIN QOYUM QOYYUM QUDSI QUDUS QURAISH QURAISY QURROTA QURROTUL RAFIQ RAFIQI RAQIB RAZAQ RAZZAQ RIZQI RIZQIA RIZQIE RIZQIYAH RIZQON RIZQULLAH RIZQULLOH RIZQY ROFIQ ROFIQI ROFIQOH ROFIQUL ROQIB ROZAQ ROZIQ ROZIQIN ROZZAQ SADIQ SAQIB SAUQI SHIDDIQ SHIDIQ SHIDQI SHODIQ SHODIQIN SIDDIQ SIDIQ SIDIQI SIDQI SODIQ SODIQIN SYAFAQ SYAFIQ SYAFIQUL SYAQIL SYARQOWI SYAUQI SYAUQY TAQI TAQIUDDIN TAQIYA TAQIYUDDIN TAQIYUDIN TAQWA TAQWIM TARIQ TAUFIQ TAUFIQUL TAUFIQUR TAUFIQURAHMAN TAUFIQUROHMAN TAUFIQURRAHMAN TAUFIQURROCHMAN TAUFIQURROHMAN TAUFIQURROKHMAN THARIQ THORIQ THORIQI THORIQUL TOFIQ TORIQ TORIQUL TSAQIB TSAQIF WAFIQ WASIQ YAQIN YAQUB ZAQI ZAQY ZIAULHAQ ZULFIQAR ZULFIQOR ZULFIQRI ZULFIQRY'.split(' ').forEach(function (w) { NQ[w.replace(/Q/g, 'O')] = w; });
function benahiQ(nm) { return nm.replace(/[A-Z]+/g, function (w) { return NQ[w] || w; }).replace(/FIO\b/g, 'FIQ'); }
var NKA = 'BLAMBANGAN EKSPRES,ANGGREK,ARGO BROMO ANGGREK,ARGO ANJASMORO,ARGO MURIA,ARGO SINDORO,ARGO MERBABU,ARGO LAWU,ARGO DWIPANGGA,ARGO WILIS,ARGO CHEREMAI,ARGO PARAHYANGAN,ARGO SEMERU,SEMBRANI,PANDALUNGAN,BRAWIJAYA,GUMARANG,HARINA,TAWANG JAYA,TAWANG JAYA PREMIUM,MENOREH,MAJAPAHIT,JAYABAYA,MATARMAJA,BRANTAS,KERTAJAYA,DHARMAWANGSA,AIRLANGGA,AMBARAWA EKSPRES,BLORA JAYA,KEDUNG SEPUR,KALIGUNG,KAMANDAKA,JOGLOSEMARKERTO,BANYUBIRU,PANDAWA,GAJAYANA,TAKSAKA'.split(',');
function namaKA(k) {
  if (NKA.some(function (z) { return k === z || k.indexOf(z + ' ') === 0; })) return { k: k };
  var a = k.length < 7 ? [] : NKA.filter(function (z) { return jarak(z, k) <= 2; }); if (a.length === 1) return { k: a[0], r: 1 };
  a = NKA.filter(function (z) { var n = 0; while (n < k.length && z[n] === k[n]) n++; return n >= 8 && Math.abs(z.length - k.length) <= 4; }); return a.length === 1 ? { k: a[0], r: 1 } : { k: k };
}
/* teks: array baris atau satu teks (mis. hasil salin dari Google Lens) */
function susunLKDR(teks) {
  var L = (Array.isArray(teks) ? teks : String(teks).split(/\n+/)).map(function (s) { return s.replace(/[—–]/g, '-').replace(/\s+/g, ' ').trim()
    /* coretan di tepi kertas yang terbaca sebelum nomor urut, mis. "34 1. MAS" */
    .replace(/^(?!(?:\S{1,3}\s+)?KA\s?[0-9OIlS])(?:\S{1,4}\s+){1,2}(?=[0-9BIlSGZT]\s?[.,]\s?[A-Z]{3})/, '').replace(/^(?:[^A-Za-z\s]{1,4}|[A-Za-z])\s+(?=(?:ASMAS|MAS|KDR|TKA|PENGAWALAN|PAMKA|WALKA|LOK|RANGKAIAN)\s)/, ''); }).filter(Boolean);
  var R = { noka: '', namaka: '', tanggal: '', relasi: '', lok: '', rangkaian: [], mas: [], asmas: [], kdr: [], tka: [], pamka: [], otc: [], prama: [], lain: [], ragu: [], kotor: {} };
  var LBL = [['ASMAS', 'asmas'], ['MAS', 'mas'], ['KDR', 'kdr'], ['TKA', 'tka'], ['PENGAWALAN', 'pamka'], ['PAMKA', 'pamka'], ['WALKA', 'pamka'], ['LOK', 'lok'], ['RANGKAIAN', 'rk'], ['TASPAT', 'x'], ['BERAT', 'x'], ['CATATAN', 'x'], ['PETUGAS', 'x']], bag = {}, kini = '';
  L.forEach(function (s) {
    var m = /^[^A-Za-z0-9]*(?:([0-9BIlSGZT]{1,2})\s?[.,:]\s?)?\s*([A-Za-z]+)/.exec(s), k = '', sisa = s, urut = m && m[1] ? +angka(m[1].replace('G', '6').replace('T', '7')) : 0;
    if (m) { var kata = m[2].toUpperCase(); LBL.some(function (l) { var pas = kata === l[0] || (l[0].length > 5 && jarak(kata, l[0]) <= 2) || (l[0].length === 5 && jarak(kata, l[0]) <= 1 && !/^(MAS)$/.test(kata)); if (!pas && urut && ['', 'mas', 'asmas', 'kdr', 'tka', 'pamka', 'lok', 'rk', 'x'][urut] === l[1] && kata.length <= 11 && jarak(kata, l[0]) <= (l[0].length > 5 ? 3 : l[0].length === 3 && l[0] !== 'MAS' ? 2 : 1)) pas = true; if (!pas && l[0].length <= 5 && kata.indexOf(l[0]) === 0 && l[0] !== 'MAS' && /^(LOK[A-Z]{2}|TKA|KDR|ASMAS)/.test(kata)) { pas = true; m[0] = m[0].slice(0, m[0].length - kata.length + l[0].length); } if (pas) { k = l[1]; return true; } }); if (k) sisa = s.slice(m[0].length); }
    var pl = /^(.{0,14}?)LAIN[A-Z]{0,4}\s*[({\[]\s*([A-Z]{3,10})\s*[)}\]]\s*/i.exec(s); if (pl) { var jb = pl[2].toUpperCase(); k = 'lain'; [['ASMAS', 'asmas'], ['MAS', 'mas'], ['KDR', 'kdr'], ['TKA', 'tka'], ['PENGAWALAN', 'pamka'], ['PAMKA', 'pamka'], ['OTC', 'otc'], ['PRAMA', 'prama'], ['PRAMUGARA', 'prama'], ['PRAMUGARI', 'prama']].forEach(function (l) { if (jb === l[0] || (k === 'lain' && jarak(jb, l[0]) <= 1)) k = l[1]; }); sisa = s.slice(pl[0].length); }
    if (k) kini = k; if (k || kini) (bag[kini] = bag[kini] || []).push((k ? '\n' : '') + sisa);
    if (!k && /KA\s*PNP|Relasi|LKDR/i.test(s)) return;
  });
  function orang(k) { var t = (bag[k] || []).join(' ').replace(/([)}\]])[^(\n]{0,40}?\b[a-z]{3,6}\W{0,3}[A-Z]{2,4}\s*-\s*[A-Z]{2,4}/g, '$1\n'), re = /([A-Z][A-Z0-9 .,'’`-]{2,}?)[\s.]*[({\[]\s*([0-9OIlSB$|]{5,7})\s*[)}\]]?/g, m, o = []; while ((m = re.exec(t))) { var np = angka(m[2]); if (np.length === 6 && /^[$S5]/.test(m[2])) np = np.slice(1); var nm = m[1].replace(/\b(SMT|SLO|WIB)\b/g, '').replace(/,/g, ' ').replace(/^[\s.\-]+|[\s.\-]+$/g, '').replace(/\s+/g, ' '); var kt = /[0-9]/.test(nm); nm = nm.replace(/0/g, 'O').replace(/1/g, 'I').replace(/5/g, 'S').replace(/[0-9]/g, '').replace(/II/g, 'I').replace(/\.(?=\s[A-Z]{2})/g, '').replace(/\s+/g, ' ').trim(); nm = benahiQ(nm); if (nm.length > 2 && !o.some(function (z) { return z.nipp === np.slice(0, 5); })) { if (kt) R.kotor[k] = 1; o.push({ nama: nm, nipp: np.slice(0, 5) }); } } return o; }
  ['mas', 'asmas', 'kdr', 'tka', 'pamka', 'otc', 'prama', 'lain'].forEach(function (k) { R[k] = orang(k); if (!R[k].length && !/otc|prama|lain/.test(k)) R.ragu.push(k.toUpperCase()); });
  // label jabatan yang ikut terbaca sebagai nama: pindahkan ke jabatannya
  ['mas', 'asmas', 'kdr', 'tka', 'pamka'].forEach(function (k) { R[k] = R[k].filter(function (o) { var q = /^(?:[A-Z]{1,2}\s+){0,3}(ASMAS|MAS|KDR|TKA|PENGAWALAN)\s+(.{3,})$/.exec(o.nama), t = q && { ASMAS: 'asmas', MAS: 'mas', KDR: 'kdr', TKA: 'tka', PENGAWALAN: 'pamka' }[q[1]]; if (!q || (q[1] === 'MAS' && R.mas.length)) return true; o.nama = q[2]; if (t === k) return true; R[t].push(o); R.ragu = R.ragu.filter(function (z) { return z !== t.toUpperCase(); }); return false; }); });
  ['mas', 'asmas', 'kdr', 'tka', 'pamka'].forEach(function (k) { R[k] = R[k].filter(function (o, i, a) { return !a.slice(0, i).some(function (z) { return z.nipp === o.nipp; }); }); });
  var lk = (bag.lok || []).join(' ').toUpperCase(), re = /([A-Z]{2})\s?([0-9OIlSB]{3})\s?([0-9OIlSB]{2})\s?([0-9OIlSB]{2})/g, m, a = []; while ((m = re.exec(lk))) a.push(m[1].replace('0', 'O') + ' ' + angka(m[2]) + ' ' + angka(m[3]) + ' ' + angka(m[4])); R.lok = a.join(' + '); if (!R.lok) R.ragu.push('LOK');
  var rk = (bag.rk || []).join(' ').toUpperCase(), no = []; re = /(?:[({\[]?\s*([0-9]{1,2})\s*[)}\]]\s*)?\b(KMP|KM|MP|K|P|M|B|T|G)\s?([0-9OQDILSB|]{5,7})(?![0-9A-Z])/g; while ((m = re.exec(rk))) { R.rangkaian.push(m[2] + angka(m[3])); no.push(+m[1] || 0); }
  var mx = Math.max.apply(null, [0].concat((rk.match(/[({\[]\s*[0-9]{1,2}\s*[)}\]]/g) || []).map(function (x) { return +x.replace(/\D/g, ''); }))); R.utuh = R.rangkaian.length > 0 && R.rangkaian.length === mx && no.every(function (q, i) { return !q || q === i + 1; }); if (!R.utuh) R.ragu.push('RANGKAIAN');
  var semua = L.join(' \n '), h;
  h = /\bKA\s*([0-9OIlS]{1,5}[A-Z]?)\s*[.,]\s*([A-Z][A-Z0-9 ]+?)\s*[.,]\s*T[a-z]{1,3}\b(?:\s*([0-9OIl]{1,2})\s*([A-Za-z]+)(?:\s*\n?\s*([0-9]{4}))?)?/.exec(semua);
  if (!h) h = /\bKA\s*([0-9OIlS]{1,5}[A-Z]?)\s*[.,]\s*([A-Z]{3,}(?: [A-Z0-9]{2,}){0,3})(?=\s*[^A-Za-z0-9\s]|\s*\n)/.exec(semua);
  if (h) { R.noka = angka(h[1].replace(/[A-Z]$/, '')) + ((/[A-HJ-NP-RT-Z]$/.exec(h[1]) || [''])[0]); var nk = namaKA(h[2].trim()); R.namaka = nk.k; if (nk.r) R.kotor.namaka = 1; }
  var tg = {}; (semua.match(/([0-9OIl]{1,2})\s+([A-Z][a-z]{2,8})\s+(20[0-9]{2})/g) || []).concat(h && h[5] ? [h[3] + ' ' + h[4] + ' ' + h[5]] : []).forEach(function (x) { var y = x.split(/\s+/), b = y[1].toLowerCase(), v = BLN[b]; if (!v) Object.keys(BLN).forEach(function (q) { if (jarak(q, b) <= 1) v = BLN[q]; }); var hr = +angka(y[0]); if (v && hr > 0 && hr < 32) { var z = y[2] + '-' + ('0' + v).slice(-2) + '-' + ('0' + hr).slice(-2); tg[z] = (tg[z] || 0) + 1; } });
  R.tanggal = Object.keys(tg).sort(function (a, b) { return tg[b] - tg[a]; })[0] || '';
  h = /Re[a-z]{1,2}si\s+([A-Z0-9!|]{2,4})\s*-\s*([A-Z0-9!|]{2,4})/.exec(semua); if (h) { var s1 = stasiun(h[1]), s2 = stasiun(h[2]); R.relasi = s1.k + ' - ' + s2.k; if (s1.r || s2.r) R.kotor.relasi = 1; } else { var f = {}; (semua.match(/dinas\s*([A-Z]{2,4})\s*-\s*([A-Z]{2,4})/g) || []).forEach(function (x) { x = x.replace(/dinas\s*/, '').replace(/\s*-\s*/, ' - '); f[x] = (f[x] || 0) + 1; }); R.relasi = Object.keys(f).sort(function (a, b) { return f[b] - f[a]; })[0] || ''; }
  if (!R.noka) R.ragu.unshift('NO/NAMA KA'); if (!R.tanggal) R.ragu.push('TANGGAL'); if (!R.relasi) R.ragu.push('RELASI');
  return R;
}
/* Baca tiap baris dua kali dengan potongan berbeda. Kalau hasilnya beda, baca sekali lagi dan ambil suara terbanyak; yang tetap beda ditandai ragu. */
function bacaLKDR(mesin, baris, kabar) {
  /* angka penting (nomor kereta dan NIPP) dianggap pasti kalau minimal dua bacaan sama dan tiap angkanya jelas */
  var pasti = {}; function catat(o) { var t = o.teks.toUpperCase(), re = /\b(KMP|KM|MP|K|P|M|B|T|G)\s?([0-9OQDILSB|]{5,7})(?![0-9A-Z])|[({\[]\s*([0-9OIlSB$|]{5})\s*[)}\]]/g, m, d = {}; if (!o.per || t.length !== o.teks.length) return; while ((m = re.exec(t))) { var mn = 1; for (var z = m.index; z < m.index + m[0].length; z++) if (/[2-9A-HJ-NPR-Z]/.test(t[z]) && o.per[z] < mn) mn = o.per[z]; var kc = m[3] ? angka(m[3]) : m[1] + angka(m[2]); if (mn >= .8 && !d[kc]) { d[kc] = 1; pasti[kc] = (pasti[kc] || 0) + 1; } } }
  var A = [], B = [], pakai = [], i, o, p, kena = 0;
  for (i = 0; i < baris.length; i++) { p = baris[i].potong(1.8, 0); if (!p) continue; o = baris[i].b || mesin.baca(p.g, p.w); if (kabar) kabar(Math.min(.6, i / 45)); if (o.yakin < .55 || o.teks.length < 4) continue; if (/antara\s+sta/i.test(o.teks)) { kena = 1; break; } A.push(o.teks); catat(o); pakai.push(baris[i]); if (/T[A4]SP[A4]T/i.test(o.teks)) { kena = 1; break; } if (A.length > 34) break; }
  function ulang(kl, gs, a, b) { return pakai.map(function (l, i) { var q = l.potong(kl, gs), r = ''; if (q) { r = mesin.baca(q.g, q.w); catat(r); r = r.teks; } if (kabar) kabar(a + (b - a) * i / pakai.length); return r; }); }
  var h1 = susunLKDR(A); if (!h1.mas.length && !h1.kdr.length && !h1.pamka.length && !h1.rangkaian.length) return { hasil: h1, teks: A, bukan: true };
  B = ulang(1.95, .02, .6, .8); var h2 = susunLKDR(B), h3 = null, K = ['noka', 'namaka', 'tanggal', 'relasi', 'lok', 'rangkaian', 'mas', 'asmas', 'kdr', 'tka', 'pamka', 'otc', 'prama', 'lain'], S = JSON.stringify;
  var NM = { noka: 'NO KA', namaka: 'NAMA KA', pamka: 'PAMKA' }, H = { ragu: [] };
  h3 = susunLKDR(ulang(1.7, -.02, .8, 1));
  function isi(v) { return v && v.length; }
  K.forEach(function (k) {
    var c = [h1[k], h2[k]].concat(h3 ? [h3[k]] : []), a = c.map(S), v = null, r = false;
    a.forEach(function (x, i) { if (v === null && isi(c[i]) && a.indexOf(x) !== i) v = c[i]; });
    if (v === null && c.some(isi)) { r = true; var penuh = c.filter(isi).sort(function (x, y) { return y.length - x.length; }); v = (Array.isArray(c[0]) ? penuh[0] : c.filter(isi)[0]) || c[0]; } if (v === null) v = c[0];
    if (k === 'noka' && c.filter(isi).some(function (x) { return x !== v; })) r = true;
    if (Array.isArray(v) && v.some(function (o) { return o.nipp && [h1, h2, h3].some(function (h) { return isi(h[k]) && h[k].length === v.length && !h[k].some(function (z) { return z.nipp === o.nipp; }); }); })) r = true;
    if (!isi(v)) r = !/otc|prama|lain/.test(k); if (c.length === 3 && [h1, h2, h3].every(function (h) { return h.kotor[k]; })) r = true; if ((k === 'relasi' || k === 'namaka') && isi(v) && [h1, h2, h3].some(function (h) { return h[k] === v && !h.kotor[k]; }) === false) r = true; if (k === 'rangkaian' && ![h1, h2, h3].some(function (h) { return h && h.utuh && S(h.rangkaian) === S(v); })) r = true;
    if (/mas|kdr|tka|pamka/.test(k) && k !== 'namaka' && v.some && v.some(function (o) { return o.nipp.length !== 5; })) r = true;
    /* koma atau noda lipatan yang ikut terbaca sebagai angka ke-7: nomor urut 200 ke atas tidak wajar. Dipotong dan tetap ditandai */
    if (k === 'rangkaian' && isi(v)) v = v.map(function (x) { return /^K\d{4}[2-9]\d\d$/.test(x) ? x.slice(0, -1) : x; });
    var lm = []; if (k === 'rangkaian' && isi(v)) v.forEach(function (x, i) { if (!(pasti[x] > 1)) lm.push('no. ' + (i + 1) + ' (' + x + ')'); });
    if (/^(mas|asmas|kdr|tka|pamka)$/.test(k) && v.length && v.some(function (o) { return !(pasti[o.nipp] > 1); })) r = true;
    H[k] = v; if (lm.length && lm.length < 5) H.ragu.push('RANGKAIAN ' + lm.join(', ')); else if (r || lm.length) H.ragu.push(NM[k] || k.toUpperCase());
  });
  return { hasil: H, teks: A };
}
/* arah foto: baca beberapa baris terpanjang; kalau bukan tulisan LKDR, foto diputar (terbalik atau rebah) */
function putarAbu(a, W, H, d) { var o = new Uint8Array(W * H), x, y, i = 0; if (d === 180) { for (i = 0; i < o.length; i++) o[i] = a[o.length - 1 - i]; return { a: o, w: W, h: H }; } for (y = 0; y < W; y++) for (x = 0; x < H; x++) o[i++] = d === 90 ? a[(H - 1 - x) * W + y] : a[x * W + W - 1 - y]; return { a: o, w: H, h: W }; }
function bacaPutar(mesin, abu, W, H, kabar, pola, pembaca) {
  var arah = [0, 180, 90, 270], baik = null, i;
  for (i = 0; i < 4; i++) {
    var q = arah[i] ? putarAbu(abu, W, H, arah[i]) : { a: abu, w: W, h: H }, b = cariBaris(q.a, q.w, q.h), n = 0;
    b.slice().sort(function (u, v) { return (v.x2 - v.x) / v.t - (u.x2 - u.x) / u.t; }).slice(0, 8).some(function (l) { var p = l.potong(1.8, 0); if (!p) return false; l.b = mesin.baca(p.g, p.w); if ((pola || /dinas|antara|kecepatan|LAPORAN|RANGKAIAN|PENGAWALAN|ASMAS|Relasi|LKDR|Desember|Agustus/i).test(l.b.teks)) n++; return n > 1; });
    if (b.length && (!baik || n > baik.n)) baik = { n: n, b: b, arah: arah[i] }; if (n > 1) break;
  }
  if (!baik) return { bukan: true }; var o = (pembaca || bacaLKDR)(mesin, baik.b, kabar); o.arah = baik.arah; return o;
}
/* warna -> abu, tinta cap biru disamarkan setingkat kertas di sekitarnya supaya angka hitam di bawahnya terbaca */
function abuTanpaCap(p, W, H) {
  var n = W * H, o = new Uint8Array(n), K = 24, w = Math.ceil(W / K), h = Math.ceil(H / K), x, y, i, k, br = new Uint8Array(w * h), hs = [];
  for (i = 0, k = 0; i < n; i += 7, k = i * 4) { var a0 = (p[k] * 77 + p[k + 1] * 150 + p[k + 2] * 29) >> 8; if (a0 > 110) hs.push(p[k + 2] - p[k]); }
  hs.sort(function (a, b) { return a - b; }); var dasar = hs.length ? hs[hs.length >> 1] : 0; // warna kertas sendiri (foto kebiruan atau kekuningan)
  for (i = 0, k = 0; i < n; i++, k += 4) o[i] = (p[k] * 77 + p[k + 1] * 150 + p[k + 2] * 29) >> 8;
  for (y = 0; y < h; y++) for (x = 0; x < w; x++) { var c = [], yy, xx; for (yy = y * K; yy < Math.min(H, y * K + K); yy += 3) for (xx = x * K; xx < Math.min(W, x * K + K); xx += 3) { i = yy * W + xx; if (p[i * 4 + 2] - p[i * 4] < dasar + 14) c.push(o[i]); } c.sort(function (a, b) { return a - b; }); br[y * w + x] = c.length > 12 ? c[Math.floor(c.length * .7)] : 0; }
  for (y = 0; y < H; y++) for (x = 0; x < W; x++) { i = y * W + x; var v = p[i * 4 + 2] - p[i * 4] - dasar - 8; if (v <= 0) continue; var bx = Math.floor(x / K), by = Math.floor(y / K), t = 0, dy, dx; for (dy = -1; dy <= 1; dy++) for (dx = -1; dx <= 1; dx++) { var q = by + dy >= 0 && by + dy < h && bx + dx >= 0 && bx + dx < w ? br[(by + dy) * w + bx + dx] : 0; if (q > t) t = q; } if (t > o[i]) o[i] = Math.min(t, o[i] + v * 2.6); }
  return o;
}
/* ===== SPPD (Perintah Perjalanan Dinas, G43): KA, tanggal, dan rincian premi =====
   Total sering tertutup cap. Karena itu total dihitung ulang dari rinciannya (dibulatkan ke atas ke Rp100) dan dicocokkan dengan total yang tercetak. */
function susunSPPD(L) { // L: [{t: teks, y, x}]
  var R = { ka: [], tgl: [], uang: [], km: [], awal: [], akhir: [], satu: [], lama: 0 }, bts = 1e9;
  /* KA dan jam hanya diambil dari atas rincian premi; bagian 'Dinasan Selanjutnya' di bawahnya bukan dinasan ini */
  L.forEach(function (l) { if (l.y < bts && (/Premi\s*D|Dasar|Selanjut/i.test(l.t) || /^\W*\d{2,3}\s?\.\s?\d{3}\s?,\s?\d\d\W*$/.test(l.t))) bts = l.y; });
  L.forEach(function (l) {
    var s = l.t.replace(/[\u2014\u2013]/g, '-').replace(/\s+/g, ' ').trim(), m, re, jm = [];
    if (l.y < bts) {
      if ((m = /[({\[]\s*([0-9OIlS]{1,5})([A-Z]?)\s*[)}\]]\s*([A-Z][A-Za-z ]{3,})/.exec(s)) && !/Langsir|km|Dinas|Rangk/i.test(s)) { var n = namaKA(m[3].trim().toUpperCase()); R.ka.push({ no: angka(m[1]) + m[2], nama: n.k, r: n.r, y: l.y }); }
      /* garis miring tanggal sering terbaca 1 atau ! */
      re = /([0-3OIl][0-9OIl])\s?[\/1!|Il]\s?([01OIl][0-9OIl])\s?[\/1!|Il]\s?(20[0-9OIl]{2})\s*([0-2OIl][0-9OIlSB])\s?[:.\-]\s?([0-5OIlS][0-9OIlSB])/g;
      while ((m = re.exec(s))) { var d = +angka(m[1]), b = +angka(m[2]), t = angka(m[3]); if (d > 0 && d < 32 && b > 0 && b < 13) { var hr = t + '-' + ('0' + b).slice(-2) + '-' + ('0' + d).slice(-2); R.tgl.push(hr); if (+angka(m[4]) < 24 && +angka(m[5]) < 60) jm.push(hr + 'T' + angka(m[4]) + ':' + angka(m[5])); } }
      if (jm.length === 2) { R.awal.push(jm[0]); R.akhir.push(jm[1]); } else if (jm.length === 1) R.satu.push(jm[0]);
      if ((m = /([0-9OIlSB]{1,2})\s?j?am\s?([0-9OIlSB]{1,2})\s?men/i.exec(s)) && +angka(m[2]) < 60) R.lama = +angka(m[1]) * 60 + +angka(m[2]);
    }
    if ((m = /([0-9OIlSB]{1,4})\s?[.,]?\s?([0-9OIlSB]{3})\s?KM\W*$/.exec(s))) R.km.push(angka(m[1]) + '.' + angka(m[2]));
    if ((m = /(?:^|[^0-9.,])((?:[0-9OIlSB]{1,3})(?:\s?[.,]\s?[0-9OIlSB]{3})?|[0-9OIlSB]{4,6})\s?,\s?([0-9OIlSB]{2})\W*$/.exec(s))) R.uang.push({ v: +(angka(m[1]) + '.' + angka(m[2])), y: l.y });
    else if ((m = /^\W*([0-9][0-9.\s]{2,9}),\s?([0-9]{1,2})\W*$/.exec(s))) R.uang.push({ v: +(angka(m[1]) + '.' + m[2]), y: l.y }); // titiknya salah tempat: tetap dicatat, nanti dicek ke tarif
    else if (l.y >= bts && /^\W*[0-9][0-9.,\s]{5,11}\W*$/.test(s) && (m = s.replace(/\D/g, '')).length > 6 && m.length < 10) R.uang.push({ v: +m / 100, y: l.y }); // titik dan koma hilang semua
  });
  R.ka.sort(function (a, b) { return a.y - b.y; }); R.uang.sort(function (a, b) { return a.y - b.y; });
  return R;
}
function bulat100(v) { return Math.ceil(Math.round(v) / 100 - 1e-9) * 100; }
function bacaSPPD(mesin, baris, kabar) {
  var pakai = [], cara = [[1.8, 0], [1.95, .02], [1.7, -.02]], H = [], teks = [], i, S = JSON.stringify;
  cara.forEach(function (c, n) {
    var L = []; baris.forEach(function (l, j) { if (n && !pakai[j]) return; var o = !n && l.b, p; if (!o) { p = l.potong(c[0], c[1]); if (!p) return; o = mesin.baca(p.g, p.w); } if (!n) pakai[j] = o.yakin >= .3 && o.teks.length > 3; if (kabar) kabar((n + j / baris.length) / 3); if (pakai[j]) L.push({ t: o.teks, y: l.y, x2: l.x2 }); });
    H.push(susunSPPD(L)); if (!n) teks = L.map(function (z) { return z.t; });
  });
  if (!H.some(function (h) { return h.uang.length > 1; }) || !/Premi|Dinasan|PERINTAH|PERJALANAN/i.test(teks.join(' '))) return { bukan: true, teks: teks };
  function suara(a) { var n = {}, u = null; a.forEach(function (v) { var k = S(v); n[k] = (n[k] || 0) + 1; if (u === null || n[k] > n[S(u)]) u = v; }); return { v: u, n: u === null ? 0 : n[S(u)] }; }
  var R = { ragu: [] };
  var ka = suara(H.map(function (h) { return h.ka.map(function (k) { return [k.no, k.nama]; }); }).filter(function (a) { return a.length; })); R.ka = ka.v || []; if (ka.n < 2) R.ragu.push('nama dan No KA');
  /* rincian: angka tiap baris dipilih dari suara terbanyak, lalu dicari total yang sama dengan jumlah baris di atasnya */
  var kol = []; H.forEach(function (h) { h.uang.forEach(function (u) { var k = kol.find(function (z) { return Math.abs(z.y - u.y) < 12; }); if (!k) kol.push(k = { y: u.y, a: [] }); k.a.push(u.v); }); }); kol.sort(function (a, b) { return a.y - b.y; });
  /* tarif PERDIR Premi 2023: dasar per KA, tambahan 11.088 per satuan, kilometer 132,83 per km */
  var DASAR = [47011, 50012, 42851, 28644, 35690, 35689, 21483, 14332, 9587], kms = []; H.forEach(function (h) { h.km.forEach(function (k) { kms.push(k, k.replace(/^\d(?=\d{3}\.)/, '')); }); });
  var ATUR = [function (v) { return DASAR.some(function (d) { return (v >= d && Math.abs(v / d - Math.round(v / d)) < 1e-6 && v / d < 9) || DASAR.some(function (e) { return d + e === v; }); }); }, function (v) { return v >= 11088 && v % 11088 === 0 && v / 11088 < 30; }, function (v) { return kms.some(function (k) { return Math.abs(k * 132.83 - v) < 1; }); }];
  var lama = suara(H.map(function (h) { return h.lama; }).filter(Boolean)).v || 0;
  /* baris 0,00 terlalu pendek untuk terbaca. Kalau Premi Tambahan 0,00 (dinas di bawah 6 jam), baris kedua yang terbaca adalah Premi Kilometer.
     Jadi kedua susunan dicoba, dan dipilih yang paling cocok dengan tarif, durasi, dan total */
  function pilih(k, n) { var sah = n < 3 ? k.a.filter(ATUR[n]) : []; return sah.length ? { v: sah[0], sah: true } : { v: suara(k.a).v }; }
  function dekat(k, z, a) { if (z.sah || !k) return; var dk = a.filter(function (d) { return k.a.some(function (v) { return jarak(String(Math.floor(v)), String(d)) <= 1; }); }); if (dk.length === 1) z.v = dk[0]; }
  function coba(nol) {
    if (kol.length < (nol ? 2 : 3)) return null;
    var kk = nol ? [kol[0], null, kol[1]] : kol.slice(0, 3), sisa = kol.slice(nol ? 2 : 3), z = kk.map(function (k, n) { return k ? pilih(k, n) : { v: 0, sah: lama > 0 && lama < 360 }; }), t = { z: z, cocok: 0 }, i, jum;
    /* meleset satu angka: ambil tarif satu-satunya yang terdekat, tetapi tetap minta diperiksa kalau totalnya tidak terbaca */
    if (z[2].sah) { var kd = []; DASAR.forEach(function (d) { kd.push(d, d * 2); }); dekat(kk[0], z[0], kd.filter(function (d, i) { return kd.indexOf(d) === i; })); var kt = []; for (i = 1; i < 30; i++) kt.push(i * 11088); dekat(kk[1], z[1], kt); }
    /* Hari Besar Nasional: Bonus = jumlah rincian (atau setengahnya kalau di bawah 8 jam), jadi total 2x atau 1,5x */
    var pokok = jum = z[0].v + z[1].v + z[2].v;
    for (i = 0; i < sisa.length && !t.cocok; i++) {
      [1, 1.5, 2].forEach(function (f) { var tj = bulat100(pokok * f); if (!t.cocok && pokok > 0 && (f === 1 || i > 0) && sisa[i].a.indexOf(tj) >= 0) { t.cocok = tj; t.libur = f > 1; } });
      if (!t.cocok && i > 0 && sisa[i].a.indexOf(bulat100(jum)) >= 0) t.cocok = bulat100(jum);
      jum += suara(sisa[i].a).v;
    }
    if (!t.cocok && pokok > 0) [.5, 1].forEach(function (f) { if (!t.cocok && sisa.some(function (k) { return k.a.some(function (v) { return Math.abs(v - pokok * f) < .02 && v % 100; }); })) { t.cocok = bulat100(pokok * (1 + f)); t.libur = true; } });
    var j1 = kol[1].y - kol[0].y, j2 = nol ? 0 : kol[2].y - kol[1].y; t.rapi = nol ? z[1].sah : j1 > 0 && Math.abs(j1 - j2) < Math.max(j1, j2) * .42;
    t.hitung = bulat100(z[0].v + z[1].v + z[2].v); /* langsir dan bonus ada 1-2 baris di bawah kilometer; lebih jauh dari itu baris Total */ var jr = nol ? j1 / 2 : j1; t.sisa = sisa.filter(function (k) { return k.y - kk[2].y < jr * 2.5; });
    t.nilai = z.filter(function (x) { return x.sah; }).length * 2 + (t.cocok ? 3 : 0) + (t.rapi ? 1 : 0) - (nol && lama >= 360 ? 5 : 0); return t;
  }
  var ca = [coba(false), coba(true)].filter(Boolean).sort(function (a, b) { return b.nilai - a.nilai; })[0] || { z: [], sisa: [], hitung: 0 }, isi = ca.z, rapi = !!ca.rapi || !!ca.cocok, pasti = true;
  if (ca.cocok) { R.premi = ca.cocok; R.libur = ca.libur; }
  else { R.premi = rapi ? ca.hitung : 0; pasti = rapi && isi.every(function (z) { return z.sah; }) && !ca.sisa.some(function (k) { var v = suara(k.a).v; return v > 0; }); if (!pasti) R.ragu.push('premi'); }
  /* nama kena noda: KA pulang pergi biasanya sama, jadi samakan dengan nama lain di SPPD ini yang dikenal */
  function raguKa() { if (R.ragu.indexOf('nama dan No KA') < 0) R.ragu.push('nama dan No KA'); }
  R.ka = R.ka.map(function (k) { if (/^0|[^A-F0-9]/.test(k[0])) raguKa(); if (NKA.indexOf(k[1]) >= 0) return k;
    var p = k[1].length >= 4 ? NKA.filter(function (z) { return z.indexOf(k[1]) === 0; }) : []; if (p.length === 1) { if (k[1].length < 8) raguKa(); return [k[0], p[0]]; } // nama terpotong
    var z = R.ka.filter(function (y) { return NKA.indexOf(y[1]) >= 0 && y[1].slice(0, 5) === k[1].slice(0, 5); })[0]; raguKa(); if (!z) return k; return [k[0], z[1]]; });
  /* jam berangkat paling awal dan tiba paling akhir. Durasi Dinasan = dari 30 menit sebelum berangkat sampai 15 menit setelah tiba,
     jadi pasangan jam (dan tanggalnya) yang benar harus pas dengan durasi yang tercetak */
  var gab = function (k) { return [].concat.apply([], H.map(function (h) { return h[k]; })); }, hari = gab('tgl'), aw = gab('awal'), ak = gab('akhir'), lm = H.map(function (h) { return h.lama; }).filter(Boolean), st = gab('satu'), pas = null;
  var men = function (t) { return Date.parse(t + ':00Z') / 6e4; }, jamm = function (m) { return new Date(m * 6e4).toISOString().slice(0, 16); }, kali = function (a, v) { return a.filter(function (x) { return x === v; }).length; };
  /* durasi tidak terbaca: selisih Jam Awal dan Jam Akhir Dinasan sama artinya */
  st.forEach(function (x) { st.forEach(function (y) { var z = men(y) - men(x); if (z > 45 && z < 2880) lm.push(z); }); });
  lm = lm.filter(function (v, i) { return lm.indexOf(v) === i; });
  lm.forEach(function (lv) { hari.filter(function (v, i) { return hari.indexOf(v) === i; }).forEach(function (h) { aw.forEach(function (x) { var b = h + x.slice(10), e = jamm(men(b) + lv - 45), nl = kali(hari, h) + kali(hari, e.slice(0, 10)) + 2 * kali(aw, b) + 2 * kali(ak, e); if (kali(hari, e.slice(0, 10)) && ak.some(function (y) { return y.slice(10) === e.slice(10); }) && (!pas || nl > pas.n)) pas = { b: b, e: e, n: nl }; }); }); });
  /* presensi kurang dari 30 menit sebelum berangkat: Jam Awal Dinasan ikut mundur, jadi selisihnya boleh 0-29 menit */
  if (!pas) H.forEach(function (o) { if (o.lama) hari.filter(function (v, i) { return hari.indexOf(v) === i; }).forEach(function (h) { aw.forEach(function (x) { ak.forEach(function (y) { var b = h + x.slice(10), sl = ((men(h + y.slice(10)) - men(b)) % 1440 + 1440) % 1440; while (o.lama - 15 - sl > 29) sl += 1440; var d = o.lama - 15 - sl; if (d < 0 || sl < 1) return; var e = jamm(men(b) + sl), dk = kali(hari, e.slice(0, 10)), nl = kali(hari, h) + dk + 2 * kali(aw, b) + 2 * kali(ak, e); if (!pas || nl > pas.n) pas = { b: b, e: e, n: nl, m: d, r: !dk }; }); }); }); });
  if (pas) { R.brkt = pas.b; R.tiba = pas.e; if (pas.r) R.ragu.push('tanggal'); } else { aw.sort(); ak.sort(); R.brkt = aw[0] || ''; R.tiba = ak.length && ak[ak.length - 1] > R.brkt ? ak[ak.length - 1] : ''; if (R.brkt) R.ragu.push('jam'); }
  hari.sort(); R.tgl = pas ? jamm(men(pas.b) - (pas.m === undefined ? 30 : pas.m)).slice(0, 10) : hari[0] || ''; R.tgl2 = pas ? jamm(men(pas.e) + 15).slice(0, 10) : hari[hari.length - 1] || ''; if (R.tgl2 === R.tgl) R.tgl2 = ''; if (R.tgl && !pas) R.ragu.push('tanggal');
  var kc = kms.filter(function (k) { return isi[2] && isi[2].sah && Math.abs(k * 132.83 - isi[2].v) < 1; }), ks = suara(kms.filter(function (k, i) { return i % 2 === 0; })); /* jarak yang tercetak harus sejalan dengan premi kilometer; kalau tidak, dihitung balik dari premi kilometer dan minta diperiksa */
  var kb2 = isi[2] && rapi && isi[2].v > 1000 ? (isi[2].v / 132.83).toFixed(3) : ''; R.km = kc[0] || kb2 || ks.v || ''; if (R.km && !kc.length) R.ragu.push('jarak');
  R.rinci = isi.slice(0, 3).map(function (z) { return z.v; }); R.cocok = pasti;
  return { hasil: R, teks: teks };
}
var POLA_SPPD = /Premi|Dinasan|PERINTAH|PERJALANAN|DINAS|Penyelia|Menjalankan|\d\/12\/20|\d\d\/\d\d\/20\d\d/;
/* ===== Tabel perjalanan (lembar belakang LKDR): hapus garis tabel, lalu baca stasiun dan jam ===== */
function hapusGaris(abu, W, H, TH) {
  var n = W * H, x, y, i, k, I = new Float64Array((W + 1) * (H + 1)), R = 18, d = new Uint8Array(n);
  for (y = 0; y < H; y++) { var s = 0; for (x = 0; x < W; x++) { s += abu[y * W + x]; I[(y + 1) * (W + 1) + x + 1] = I[y * (W + 1) + x + 1] + s; } }
  for (y = 0; y < H; y++) for (x = 0; x < W; x++) { var a = Math.max(0, x - R), b = Math.min(W, x + R + 1), c = Math.max(0, y - R), e = Math.min(H, y + R + 1), m = (I[e * (W + 1) + b] - I[c * (W + 1) + b] - I[e * (W + 1) + a] + I[c * (W + 1) + a]) / ((b - a) * (e - c)); if (abu[y * W + x] < m * .9) d[y * W + x] = 1; }
  var mk = new Uint8Array(n);
  /* panjang garis tipis yang boleh bergeser satu titik tiap langkah; tebalnya dibatasi supaya huruf tebal tidak ikut */
  function telusur(datar, min, tebal) {
    var A = datar ? W : H, B = datar ? H : W, id = datar ? function (p, q) { return q * W + p; } : function (p, q) { return p * W + q; }, tp = new Uint8Array(n), f = new Int16Array(n), g = new Int16Array(n), p, q, j;
    for (p = 0; p < A; p++) for (q = 0, k = 0; q <= B; q++) if (q < B && d[id(p, q)]) k++; else { if (k && k <= tebal) for (j = q - k; j < q; j++) tp[id(p, j)] = 1; k = 0; }
    function jalan(o, dr, st) { for (p = dr; p >= 0 && p < A; p += st) for (q = 0; q < B; q++) { i = id(p, q); if (!tp[i]) continue; var v = 0, z = p - st; if (z >= 0 && z < A) { for (j = -1; j <= 1; j++) if (q + j >= 0 && q + j < B && o[id(z, q + j)] > v) v = o[id(z, q + j)]; if (!v && z - st >= 0 && z - st < A) for (j = -1; j <= 1; j++) if (q + j >= 0 && q + j < B && o[id(z - st, q + j)] > v) v = o[id(z - st, q + j)]; } o[i] = v + 1; } }
    jalan(f, 0, 1); jalan(g, A - 1, -1); for (i = 0; i < n; i++) if (tp[i] && f[i] + g[i] - 1 >= min) mk[i] = 1;
  }
  telusur(true, TH * 1.5, 7);
  /* kemiringan tabel: sudut yang membuat garis mendatarnya paling rapat */
  var ti = [], sm, sb = 0, sv = -1; for (y = 0; y < H; y += 1) for (x = y % 5; x < W; x += 5) if (mk[y * W + x]) ti.push(x, y);
  for (sm = -50; sm <= 50; sm++) { var hg = new Int32Array(H * 2), sl = sm / 200, jm = 0; for (i = 0; i < ti.length; i += 2) hg[Math.round(ti[i + 1] - sl * ti[i] + H / 2)]++; for (i = 0; i < hg.length; i++) jm += hg[i] * hg[i]; if (jm > sv) { sv = jm; sb = sl; } }
  telusur(false, TH * 1.35, 7);
  /* garis diganti warna kertas di dekatnya */
  var o = new Uint8Array(abu), P = 2;
  for (y = 0; y < H; y++) for (x = 0; x < W; x++) { if (!mk[y * W + x]) continue; for (var yy = Math.max(0, y - P); yy <= Math.min(H - 1, y + P); yy++) for (var xx = Math.max(0, x - P); xx <= Math.min(W - 1, x + P); xx++) { i = yy * W + xx; if (mk[i] || (!d[i])) { a = Math.max(0, xx - R); b = Math.min(W, xx + R + 1); c = Math.max(0, yy - R); e = Math.min(H, yy + R + 1); m = (I[e * (W + 1) + b] - I[c * (W + 1) + b] - I[e * (W + 1) + a] + I[c * (W + 1) + a]) / ((b - a) * (e - c)); if (mk[i] || abu[i] < m) o[i] = Math.min(255, m * 1.04); } } }
  if (Math.abs(sb) < .008) sb = 0; var qs = Math.atan(sb), cs = Math.cos(qs), sn = Math.sin(qs), tt = []; for (i = 0; i < ti.length; i += 2) { var ux = ti[i] - W / 2, uy = ti[i + 1] - H / 2; tt.push(W / 2 + ux * cs + uy * sn, H / 2 - ux * sn + uy * cs); }
  return { g: o, miring: sb, titik: tt };
}
/* urutan stasiun per lintas, untuk membetulkan ejaan dan mengisi nama yang tidak terbaca */
var LINTAS = ['Jakarta Kota,Gambir,Pasar Senen,Jatinegara,Bekasi,Tambun,Cikarang,Lemahabang,Kedunggedeh,Karawang,Klari,Kosambi,Dawuan,Cikampek,Tanjungrasa,Pabuaran,Pringkasap,Pasirbungur,Cikaum,Pegaden Baru,Cipunegara,Haurgeulis,Cilegeh,Kadokangabus,Terisi,Telagasari,Jatibarang,Kertasemaya,Arjawinangun,Bangoduwa,Cangkring,Cirebon,Cirebon Prujakan,Waruduwur,Babakan,Losari,Tanjung,Brebes,Tegal,Larangan,Suradadi,Pemalang,Petarukan,Comal,Sragi,Pekalongan,Batang,Ujungnegoro,Kuripan,Plabuan,Krengseng,Weleri,Kalibodri,Kaliwungu,Mangkang,Jerakah,Semarang Poncol,Semarang Tawang,Alastua,Brumbung,Tegowanu,Gubug,Karangjati,Sedadi,Ngrombo,Gambringan,Jambon,Panunggalan,Kradenan,Sulur,Doplang,Randublatung,Wadu,Kapuan,Cepu,Tobo,Kalitidu,Bojonegoro,Kapas,Sumberrejo,Bowerno,Babat,Gembong,Pucuk,Surabayan,Lamongan,Duduk,Cerme,Benowo,Kandangan,Tandes,Surabaya Pasarturi',
  'Semarang Tawang,Alastua,Brumbung,Tanggung,Kedungjati,Padas,Telawa,Karangsono,Gundih,Sumberlawang,Goprak,Salem,Kalioso,Kadipiro,Solo Balapan,Solo Jebres,Palur,Kemiri,Masaran,Sragen,Kebonromo,Kedungbanteng,Walikukun,Kedunggalar,Ngawi,Geneng,Magetan,Madiun', 'Solo Balapan,Purwosari,Gawok,Delanggu,Ceper,Klaten,Srowot,Brambanan,Maguwo,Lempuyangan,Yogyakarta', 'Brebes,Songgom,Larangan,Ketanggungan,Prupuk,Linggapura,Bumiayu,Kretek,Patuguran,Legok,Karangsari,Purwokerto', 'Bekasi,Jatinegara,Manggarai,Gambir'].map(function (l) { return l.split(','); });
var STATABEL = {}; LINTAS.forEach(function (l) { l.forEach(function (n) { STATABEL[n.toLowerCase().replace(/ /g, '')] = n; }); });
function namaSta(t) {
  t = t.replace(/^[^A-Za-z]*(?:[iIlo0(]{2,4}[o0]*\b)?[^A-Za-z]*/, '').replace(/\s*\d.*$/, '').replace(/[|(){}\[\]_~\u2014-]/g, ' ').replace(/\s+/g, ' ').trim();
  var k = t.toLowerCase().replace(/[^a-z]/g, ''), b = null, d = 9, dua = false; if (k.length < 3) return null;
  Object.keys(STATABEL).forEach(function (s) { var j = Math.min(jarak(k, s), jarak(k.slice(1), s) + .1, jarak(k.slice(0, -1), s) + .1); if (j < d) { d = j; b = s; dua = false; } else if (j === d) dua = true; });
  if (!b) return { n: t.replace(/[^A-Za-z .]/g, '').trim(), y: false };
  return d <= Math.max(1.2, b.length * .3) && !dua ? { n: STATABEL[b], y: d < 2.2 } : { n: t.replace(/[^A-Za-z .]/g, '').trim(), y: false };
}
var reJam = /([0-9A-Za-z|]{1,2})\s?[:;.]\s?([0-5OoSl][0-9OoSBl])\s?[:;.]\s?[0-9OoZzS]{1,2}/;
/* angka murni didahulukan ("Poncol. 17:52:00" jangan jadi l:17); titik dua yang hilang masih diterima asal berakhir nol */
var reJamPas = /(\d\d)\s?[:;.]\s?([0-5]\d)\s?[:;.]\s?0/, reJamSatu = /([01]\d|2[0-3])[:;.1]([0-5]\d)[:;.1]00$/, reJamRapat = /^\W*([01]\d|2[0-3])[:;.]?([0-5]\d)[:;.]?0{1,2}\W*$/;
function bacaJam(t) { var m = reJamPas.exec(t) || reJam.exec(t) || (/[:;.]/.test(t) ? reJamRapat.exec(t) : null) || (/^[\d:;. ]+$/.test(t.trim()) ? reJamSatu.exec(t.trim()) : null); if (!m) return null; var j = angka(m[1]), n = +angka(m[2]); return { j: j.length === 2 && +j < 24 && !/[A-Za-z]/.test(m[1]) ? +j : -1, m: n, awal: m.index < 3 }; }
function med(a) { a = a.slice().sort(function (x, y) { return x - y; }); return a[a.length >> 1]; }
/* kemiringan garis tabel di sekitar ketinggian y (kertas melengkung: atas dan bawah bisa beda) */
function miringDi(tt, x1, x2, y, r) { var c = [], i, s, b = 0, bv = -1; for (i = 0; i < tt.length; i += 2) if (tt[i] > x1 && tt[i] < x2 && Math.abs(tt[i + 1] - y) < r) c.push(tt[i] - x1, tt[i + 1] - y + r * 2); if (c.length < 60) return null; for (s = -50; s <= 50; s++) { var h = new Int32Array(Math.ceil(r * 6)), k = s / 400, j = 0; for (i = 0; i < c.length; i += 2) { var q = Math.round((c[i + 1] - k * c[i] + r) / 1.5); if (q >= 0 && q < h.length) h[q]++; } for (i = 1; i < h.length; i++) j += (h[i] + h[i - 1]) * (h[i] + h[i - 1]); if (j > bv) { bv = j; b = k; } } return b; }
function susunTabel(L, tt) { // L: [{x,x2,y,t,teks:[bacaan...]}]
  var sta = [], jam = [], ls = [];
  L.forEach(function (l) {
    var js = l.teks.map(bacaJam).filter(Boolean), t0 = l.teks[0];
    if (js.length) { var su = {}, pl = js[0]; js.forEach(function (j) { var k = j.j * 100 + j.m; su[k] = (su[k] || 0) + (j.j < 0 ? .5 : 1); if (su[k] > su[pl.j * 100 + pl.m]) pl = j; }); jam.push({ x: js[0].awal ? l.x + l.t * 1.9 : l.x2 - l.t * 1.9, y: l.y, j: pl.j, m: pl.m, rag: js.some(function (j) { return j.m !== pl.m; }) }); }
    if (/[A-Za-z]{3}/.test(t0.replace(reJam, ''))) sta.push({ x: l.x, y: l.y, t: l.teks }); else if (/^\W*[LIl1]\s?[sS5]\W*$/.test(t0)) ls.push({ x: (l.x + l.x2) / 2, y: l.y });
  });
  if (jam.length < 5) return null;
  /* dua kolom jam: datang (kiri) dan berangkat (kanan) */
  var xs = jam.map(function (j) { return j.x; }).sort(function (a, b) { return a - b; }), gm = 0, bt = 0, i; for (i = 1; i < xs.length; i++) if (xs[i] - xs[i - 1] > gm) { gm = xs[i] - xs[i - 1]; bt = (xs[i] + xs[i - 1]) / 2; }
  var urut = function (a, b) { return a.y - b.y; }, D = jam.filter(function (j) { return j.x < bt; }).sort(urut), B = jam.filter(function (j) { return j.x > bt; }).sort(urut); if (B.length < 4 || !D.length) return null;
  var xD = med(D.map(function (j) { return j.x; })), xB = med(B.map(function (j) { return j.x; })), p = med(B.slice(1).map(function (b, i) { return b.y - B[i].y; })), y0 = B[0].y - p * 1.6, y1 = B[B.length - 1].y + p * 2.2;
  sta = sta.filter(function (s) { return s.x < xD - (xB - xD) * .35 && s.y > y0 && s.y < y1; }).map(function (s) { var a = s.t.map(namaSta).filter(Boolean), y = a.filter(function (n) { return n.y; })[0] || a[0]; return y && { x: s.x, y: s.y, n: y.n, ok: y.y }; }).filter(Boolean).sort(urut);
  if (sta.length < 3) return null;
  /* kertas bisa miring atau melengkung: pasangkan stasiun dan jam berangkat berurutan, dengan selisih tinggi yang berubah sedikit demi sedikit */
  var gb = []; sta.forEach(function (s) { var u = gb[gb.length - 1]; if (u && s.y - u.y < p * .45) { if (!u.ok && (s.ok || s.x < u.x)) gb[gb.length - 1] = s; } else gb.push(s); }); sta = gb; // satu baris satu nama
  var xS = med(sta.map(function (s) { return s.x; })), ml = [], yy; for (yy = B[0].y; yy <= B[B.length - 1].y + p; yy += p * 2) { var mm = tt && miringDi(tt, xS, xB, yy, p * 2.6); if (mm !== null && mm !== undefined) ml.push([yy, mm]); }
  function harap(y) { if (!ml.length) return 0; var a = ml.slice().sort(function (u, v) { return Math.abs(u[0] - y) - Math.abs(v[0] - y); }).slice(0, 3); return med(a.map(function (z) { return z[1]; })) * (xB - xS); }
  var hp = sta.map(function (s) { return harap(s.y); }), nS = sta.length, nB = B.length, C = [], i2, j2, g1, g2, ak = null; for (i = 0; i < nS; i++) { C.push([]); for (i2 = 0; i2 < nB; i2++) {
    var dy = B[i2].y - sta[i].y, o = { c: .9 * (i + i2) + Math.abs(dy - hp[i]) / p * 1.6, a: -1, b: -1, dy: dy }; for (g1 = 0; g1 < 3; g1++) for (g2 = 0; g2 < 3; g2++) { if (i - 1 - g1 < 0 || i2 - 1 - g2 < 0) continue; var z0 = C[i - 1 - g1][i2 - 1 - g2], c = z0.c + Math.abs(dy - z0.dy) / p * 1.5 + .9 * (g1 + g2) + Math.abs(dy - hp[i]) / p * .8; if (c < o.c) { o.c = c; o.a = i - 1 - g1; o.b = i2 - 1 - g2; } } C[i].push(o);
    var ek = o.c + .9 * (nS - 1 - i + nB - 1 - i2) - (nS - 1 - i > 0 ? .7 : 0); if (!ak || ek < ak.c) ak = { c: ek, i: i, j: i2 }; } }
  var jodoh = []; i = ak.i; j2 = ak.j; while (i >= 0) { jodoh.unshift([sta[i].y, C[i][j2].dy]); var z1 = C[i][j2]; i = z1.a; j2 = z1.b; }
  function beda(y, kolom) { var q = 0; while (q < jodoh.length - 1 && jodoh[q + 1][0] + (kolom ? jodoh[q + 1][1] * kolom : 0) < y) q++; var u = jodoh[q], v = jodoh[Math.min(q + 1, jodoh.length - 1)], yu = u[0] + (kolom ? u[1] * kolom : 0), yv = v[0] + (kolom ? v[1] * kolom : 0), k = yv > yu ? Math.max(0, Math.min(1, (y - yu) / (yv - yu))) : 0; return u[1] * (1 - k) + v[1] * k; }
  var baris = sta.map(function (s) { return { y: s.y + beda(s.y, 0), n: s.n, ok: s.ok, b: null, d: null, ls: false }; });
  function pasang(z, k, y) { var q = null, e = .5 * p; baris.forEach(function (r) { var u = Math.abs(r.y - y); if (u < e) { e = u; q = r; } }); if (q && !q[k]) { q[k] = z; return; } if (!q && k !== 'ls') { q = { y: y, n: '', ok: false, b: null, d: null, ls: false }; q[k] = z; baris.push(q); baris.sort(urut); } }
  B.forEach(function (z) { pasang(z, 'b', z.y); });
  var f = (xB - xD) / Math.max(1, xB - med(sta.map(function (s) { return s.x; }))), kebalik = function (y) { return y + beda(y, 1 - f) * f; };
  D.forEach(function (z) { pasang(z, 'd', kebalik(z.y)); }); ls.filter(function (z) { return Math.abs(z.x - xD) < (xB - xD) * .3; }).forEach(function (z) { pasang(true, 'ls', kebalik(z.y)); });
  baris = baris.filter(function (r) { return r.b || r.d; });
  /* nama yang tidak terbaca atau ragu: isi dari urutan lintas kalau hanya satu yang mungkin */
  LINTAS.forEach(function (l) { baris.forEach(function (r, i) { var E = baris.length - 1, u, v; if (!i || i === E) { /* ujung tabel: tebakan dari dua baris tetangganya, tetap diminta diperiksa */ if (r.ok || E < 3) return; u = l.indexOf(baris[i ? E - 1 : 1].n); v = l.indexOf(baris[i ? E - 2 : 2].n); if (u >= 0 && v >= 0 && Math.abs(u - v) === 1 && l[u + u - v]) r.n = l[u + u - v]; return; }
    u = l.indexOf(baris[i - 1].n); v = l.indexOf(baris[i + 1].n); if (u >= 0 && v >= 0 && Math.abs(u - v) === 2 && r.n !== l[(u + v) / 2]) { r.n = l[(u + v) / 2]; r.ok = true; } }); });
  /* jam harus terus maju; angka jam yang rusak ditentukan dari baris sebelum dan sesudahnya */
  var ur = []; baris.forEach(function (r) { if (r.d) ur.push(r.d); if (r.b) ur.push(r.b); });
  /* jam dipilih untuk seluruh tabel sekaligus: urutan maju, jarak wajar, dan paling banyak cocok dengan angka yang terbaca. Satu angka jam yang salah baca tidak menyeret baris lain */
  var tb = []; ur.forEach(function (z, i) {
    var r = []; for (var h = 0; h < 48; h++) {
      var v = h * 60 + z.m, c = z.j < 0 ? .4 : z.j === h % 24 ? 0 : 1, b = { c: h < 24 ? 0 : 99, a: -1 };
      if (i) { b.c = 1e9; for (var g = 0; g < 48; g++) { var y = v - (g * 60 + ur[i - 1].m), e = tb[i - 1][g].c + (y < 0 ? 4 - y / 1440 : y > 150 ? 2 + y / 1440 : y / 400); if (e < b.c) { b.c = e; b.a = g; } } }
      r.push({ c: b.c + c, a: b.a }); } tb.push(r); });
  if (ur.length) { var hh = 0, salah = 0; tb[ur.length - 1].forEach(function (r, h) { if (r.c < tb[ur.length - 1][hh].c) hh = h; }); for (i = ur.length - 1; i >= 0; i--) { ur[i].v = hh * 60 + ur[i].m; if (ur[i].j >= 0 && ur[i].j !== hh % 24) salah++; hh = tb[i][hh].a; }
    ur.forEach(function (z, i) { if ((i && (z.v < ur[i - 1].v || z.v - ur[i - 1].v > 150)) || salah > ur.length * .3) z.rag = true; }); }
  /* loncat satu stasiun di lintas yang dikenal berarti ada baris yang tidak terbaca */
  LINTAS.forEach(function (l) { for (var q = 1; q < baris.length; q++) { var u = l.indexOf(baris[q - 1].n), v = l.indexOf(baris[q].n); if (u >= 0 && v >= 0 && Math.abs(u - v) > 1 && !LINTAS.some(function (k) { var c = k.indexOf(baris[q - 1].n), d = k.indexOf(baris[q].n); return c >= 0 && d >= 0 && Math.abs(c - d) === 1; })) baris[q].ok = false; } });
  var N = baris.length, ragu = 0, hs = baris.map(function (r, i) { var o = { n: r.n || '', d: r.d ? r.d.v : -1, b: r.b ? r.b.v : -1, r: 0 }; if (!r.n || !r.ok || (r.d && r.d.rag) || (r.b && r.b.rag) || (!r.d && !r.ls && i) || (!r.b && i < N - 1) || (o.d >= 0 && o.b >= 0 && o.b - o.d > 60)) { o.r = 1; ragu++; } return o; });
  return { st: hs, ragu: ragu };
}
function luruskan(a, W, H, m) { if (Math.abs(m) < .008) return a; var s = Math.atan(m), cs = Math.cos(s), sn = Math.sin(s), o = new Uint8Array(W * H), cx = W / 2, cy = H / 2, x, y; for (y = 0; y < H; y++) for (x = 0; x < W; x++) { var u = cx + (x - cx) * cs - (y - cy) * sn, v = cy + (x - cx) * sn + (y - cy) * cs, i = Math.floor(u), j = Math.floor(v); if (i < 0 || j < 0 || i >= W - 1 || j >= H - 1) { o[y * W + x] = 128; continue; } var f = u - i, k = v - j, q = j * W + i; o[y * W + x] = (a[q] * (1 - f) + a[q + 1] * f) * (1 - k) + (a[q + W] * (1 - f) + a[q + W + 1] * f) * k; } return o; }
function bacaTabel(mesin, abu, W, H, kabar) {
  var arah = [0, 180, 90, 270], baik = null, i;
  for (i = 0; i < 4; i++) { var q = arah[i] ? putarAbu(abu, W, H, arah[i]) : { a: abu, w: W, h: H }, hs = hapusGaris(q.a, q.w, q.h, 27), b = cariBaris(luruskan(hs.g, q.w, q.h, hs.miring), q.w, q.h, true, true), n = 0, lihat = 0; b.forEach(function (l, z) { if (n > 3 || lihat > 26 || z % 2 || l.x2 - l.x < l.t * 3 || l.x2 - l.x > l.t * 6) return; lihat++; var p = l.potong(1.8, 0); if (!p) return; var o = mesin.baca(p.g, p.w); /* tulisan terbalik juga bisa mirip jam; yang asli selalu berakhir :00 */ if (o.yakin > .6 && /\d\d?:[0-5]\d:00/.test(o.teks)) n++; }); if (!baik || n > baik.n) baik = { n: n, b: b, tt: hs.titik }; if (n > 3) break; }
  if (!baik || baik.n < 2) return { bukan: true };
  var L = []; baik.b.forEach(function (l, z) { if (kabar) kabar(z / baik.b.length); if (l.x2 - l.x < l.t * .8) return; var ts = [], p = l.potong(1.8, 0); if (!p) { if (l.x2 - l.x < l.t * 2) L.push({ x: l.x, x2: l.x2, y: l.y, t: l.t, teks: ['Ls'] }); return; } var o = mesin.baca(p.g, p.w); ts.push(o.teks); if (o.yakin < .3) return; if (bacaJam(o.teks) || /[A-Za-z]{3}/.test(o.teks)) [[1.95, .02], [1.7, -.02]].forEach(function (c) { var q = l.potong(c[0], c[1]); if (q) ts.push(mesin.baca(q.g, q.w).teks); }); L.push({ x: l.x, x2: l.x2, y: l.y, t: l.t, teks: ts }); });
  var R = susunTabel(L, baik.tt), ka = '';
  /* judul tabel: LAPORAN KA 273 - Ambarawa - KA EKSEKUTIF EKONOMI */
  L.forEach(function (l) { l.teks.forEach(function (t) { var m = !ka && /APORAN\s*KA\s*(\d{1,5}[A-Z]?(?:\/\d{1,5}[A-Z]?)?)\s*[-\u2014]\s*([A-Za-z][A-Za-z .]*?)\s*(?:[-\u2014(]|$)/.exec(t); if (m) ka = m[1] + ' ' + m[2].trim(); }); }); if (R) R.ka = ka; return R ? { hasil: R, L: L } : { bukan: true, L: L };
}
var HURUF = [" ", "M", "P", "3", "O", "L", "I", ",", "S", "A", "Y", "B", "E", "N", "G", ".", "T", "R", "U", "D", "-", "Z", "H", "J", "?", "\"", "W", "#", "K", "C", ":", "@", "V", ")", "F", "/", "X", "(", "0", "4", "2", "”", "—", "!", "1", "5", "8", "7", "9", "6", "'", "“", "|", "»", "&", "€", "«", "$", "£", "o", "n", "v", "e", "s", "i", "a", "l", "d", "b", "w", "h", "j", "g", "k", "u", "t", "p", "y", "m", "r", "x", "c", "z", "f", "Joined"];
var siap = null;
function mesin() { return siap || (siap = fetch('baca.bin').then(function (r) { if (!r.ok) throw 0; return r.arrayBuffer(); }).then(function (b) { return new Mesin(b, HURUF); }, function (e) { siap = null; throw e; })); }
onmessage = async function (e) {
  var d = e.data;
  try {
    if (d.teks) { postMessage({ id: d.id, hasil: susunLKDR(d.teks) }); return; }
    if (d.jadwal) { var mj = await mesin(), oj = bacaTabel(mj, abuTanpaCap(new Uint8Array(d.abu), d.w, d.h), d.w, d.h, function (p) { postMessage({ id: d.id, maju: p }); }); postMessage({ id: d.id, hasil: oj.hasil, bukan: oj.bukan }); return; }
    var m = await mesin(), kb = function (p) { postMessage({ id: d.id, maju: p }); }, px = new Uint8Array(d.abu), o = d.sppd ? bacaPutar(m, abuTanpaCap(px, d.w, d.h), d.w, d.h, kb, POLA_SPPD, bacaSPPD) : bacaPutar(m, px, d.w, d.h, kb); postMessage({ id: d.id, hasil: o.hasil, bukan: o.bukan });
  } catch (x) { postMessage({ id: d.id, galat: String(x && x.message || x) }); }
};
