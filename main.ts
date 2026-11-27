// png-squeeze-01: lossless PNG recompressor.
// Reads /input/<id>/image.png (1280x720 stored RGBA PNG), writes the smallest
// lossless PNG it can to /output/<id>/image.png. Node 22, stdlib only.
// Deterministic: fixed work budgets, no clock, no randomness.
// Pipeline: decode stored PNG -> colour-type reduction (palette/grey/RGB/RGBA)
// -> per-row filter choice by byte entropy -> optimal-parse LZ77 deflate
// (zopfli-style: hash chains, lazy matching, length-limited dynamic Huffman,
// two cost-model iterations, dynamic-vs-fixed block choice).
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync, deflateSync } from 'node:zlib';

const W = 1280;
const H = 720;
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Tunables (fixed => deterministic).
const BLOCK = 200000;      // deflate block size in bytes
const MAX_CHAIN = 4096;     // hash-chain steps per match search
const GOOD_LEN = 64;        // match this long skips the lazy check
const ITERATIONS = 2;       // LZ77 parses per block (first with fixed costs)
const BAND_ROWS = 45;       // rows per band for filter selection
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const MAX_DIST = 32768;

// ---------------- CRC-32 / Adler-32 ----------------
const CRC_T = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(buf, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_T[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function adler32(buf) {
  let a = 1, b = 0;
  for (let i = 0; i < buf.length;) {
    const end = Math.min(buf.length, i + 5552);
    for (; i < end; i++) { a += buf[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------------- PNG input decode ----------------
// Input is a stored colour-type-6 PNG (filter 0 rows). Unfilter generically.
function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}
function decodeInput(buf) {
  let at = 8;
  const idat = [];
  while (at < buf.length) {
    const len = buf.readUInt32BE(at);
    const type = buf.toString('ascii', at + 4, at + 8);
    if (type === 'IDAT') idat.push(buf.subarray(at + 8, at + 8 + len));
    at += 12 + len;
    if (type === 'IEND') break;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const stride = W * 4;
  const rgba = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) { rgba.set(raw.subarray(src, src + stride), o); continue; }
    for (let i = 0; i < stride; i++) {
      const v = raw[src + i];
      if (ft === 1) rgba[o + i] = v + (i >= 4 ? rgba[o + i - 4] : 0);
      else if (ft === 2) rgba[o + i] = v + (y > 0 ? rgba[p + i] : 0);
      else if (ft === 3) rgba[o + i] = v + (((i >= 4 ? rgba[o + i - 4] : 0) + (y > 0 ? rgba[p + i] : 0)) >> 1);
      else {
        const a = i >= 4 ? rgba[o + i - 4] : 0;
        const b = y > 0 ? rgba[p + i] : 0;
        const c = y > 0 && i >= 4 ? rgba[p + i - 4] : 0;
        rgba[o + i] = v + paeth(a, b, c);
      }
    }
  }
  return rgba;
}

// ---------------- Colour-type reduction ----------------
function reduce(rgba) {
  const n = W * H;
  let grey = true, alphaAll = true;
  const palMap = new Map();
  const pal = [];
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2], a = rgba[i * 4 + 3];
    if (r !== g || g !== b) grey = false;
    if (a !== 255) alphaAll = false;
    if (palMap.size <= 256) {
      const key = (r << 24) | (g << 16) | (b << 8) | a;
      if (!palMap.has(key)) { palMap.set(key, pal.length); pal.push(key); }
    }
  }
  // Opaque grey first: type 0 stores the grey levels directly, so neighbouring
  // pixels differ by small amounts and filters predict well; a palette would
  // scatter the same levels over arbitrary indices.
  if (grey && alphaAll) {
    const s = new Uint8Array(n);
    for (let i = 0; i < n; i++) s[i] = rgba[i * 4];
    return { colourType: 0, bpp: 1, samples: s, plte: null, trns: null };
  }
  if (pal.length <= 256) {
    // Sort entries by colour so similar colours get adjacent indices: filters
    // then see small index differences between neighbouring pixels.
    pal.sort((a, b) => (a >>> 0) - (b >>> 0));
    const palMap2 = new Map();
    for (let e = 0; e < pal.length; e++) palMap2.set(pal[e], e);
    const idx = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const key = (rgba[i * 4] << 24) | (rgba[i * 4 + 1] << 16) | (rgba[i * 4 + 2] << 8) | rgba[i * 4 + 3];
      idx[i] = palMap2.get(key);
    }
    const plte = new Uint8Array(pal.length * 3);
    const trns = new Uint8Array(pal.length);
    let lastNonOpaque = -1;
    for (let e = 0; e < pal.length; e++) {
      const k = pal[e];
      plte[e * 3] = (k >> 24) & 0xff;
      plte[e * 3 + 1] = (k >> 16) & 0xff;
      plte[e * 3 + 2] = (k >> 8) & 0xff;
      trns[e] = k & 0xff;
      if ((k & 0xff) !== 255) lastNonOpaque = e;
    }
    return { colourType: 3, bpp: 1, samples: idx, plte, trns: lastNonOpaque < 0 ? null : trns.subarray(0, lastNonOpaque + 1) };
  }
  if (grey) {
    const s = new Uint8Array(n * 2);
    for (let i = 0; i < n; i++) { s[i * 2] = rgba[i * 4]; s[i * 2 + 1] = rgba[i * 4 + 3]; }
    return { colourType: 4, bpp: 2, samples: s, plte: null, trns: null };
  }
  if (alphaAll) {
    const s = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) { s[i * 3] = rgba[i * 4]; s[i * 3 + 1] = rgba[i * 4 + 1]; s[i * 3 + 2] = rgba[i * 4 + 2]; }
    return { colourType: 2, bpp: 3, samples: s, plte: null, trns: null };
  }
  return { colourType: 6, bpp: 4, samples: rgba, plte: null, trns: null };
}

// ---------------- Row filtering ----------------
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) { out.set(cur); return; }
  if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
    return;
  }
  if (type === 2) {
    if (prev === null) { out.set(cur); return; }
    for (let i = 0; i < n; i++) out[i] = cur[i] - prev[i];
    return;
  }
  if (type === 3) {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      out[i] = cur[i] - ((a + b) >> 1);
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = prev === null ? 0 : prev[i];
    const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    out[i] = cur[i] - paeth(a, b, c);
  }
}

// Entropy cost table (fixed point, x256) from byte frequencies.
function costTable(freq, total) {
  const c = new Uint16Array(256);
  for (let b = 0; b < 256; b++) c[b] = Math.round(-Math.log2((freq[b] + 1) / (total + 256)) * 256);
  return c;
}

function filterImage(samples, bpp) {
  const stride = W * bpp;
  const raw = new Uint8Array(H * (stride + 1));
  const row = new Uint8Array(stride);
  // Pass A: fixed Paeth -> global byte frequencies.
  const freq = new Uint32Array(256);
  for (let y = 0; y < H; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    filterRow(4, cur, prev, bpp, row);
    for (let i = 0; i < stride; i++) freq[row[i]]++;
    raw[y * (stride + 1)] = 4;
    raw.set(row, y * (stride + 1) + 1);
  }
  // Passes B/C: per-row entropy choice, then re-estimate and re-choose once.
  const trials = [new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride)];
  for (let pass = 0; pass < 2; pass++) {
    const cost = costTable(freq, H * stride);
    freq.fill(0);
    for (let y = 0; y < H; y++) {
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
      let best = 0, bestCost = Infinity;
      for (let t = 0; t < 5; t++) {
        filterRow(t, cur, prev, bpp, trials[t]);
        let s = 0;
        const tr = trials[t];
        for (let i = 0; i < stride; i++) s += cost[tr[i]];
        if (s < bestCost) { bestCost = s; best = t; }
      }
      raw[y * (stride + 1)] = best;
      const chosen = trials[best];
      raw.set(chosen, y * (stride + 1) + 1);
      for (let i = 0; i < stride; i++) freq[chosen[i]]++;
    }
  }
  return raw;
}

// ---------------- DEFLATE tables ----------------
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXT = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXT = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_SYM = new Uint16Array(259);   // length -> lit/len symbol
const DIST_SYM = new Uint16Array(32769); // distance -> dist symbol
const DIST_SYM_EXT = new Uint8Array(32769);
{
  for (let s = 0; s < 29; s++) {
    const top = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
    for (let l = LEN_BASE[s]; l <= top; l++) LEN_SYM[l] = 257 + s;
  }
  for (let s = 0; s < 30; s++) {
    const top = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
    for (let d = DIST_BASE[s]; d <= top; d++) { DIST_SYM[d] = s; DIST_SYM_EXT[d] = DIST_EXT[s]; }
  }
}
const FIXED_LIT_LEN = new Uint8Array(288);
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);
for (let i = 0; i < 144; i++) FIXED_LIT_LEN[i] = 8;
for (let i = 144; i < 256; i++) FIXED_LIT_LEN[i] = 9;
for (let i = 256; i < 280; i++) FIXED_LIT_LEN[i] = 7;
for (let i = 280; i < 288; i++) FIXED_LIT_LEN[i] = 8;

// ---------------- Huffman: length-limited code lengths ----------------
// freq: array-like counts. Returns Uint8Array of lengths (0 = unused), all <= maxBits,
// Kraft-complete when >= 2 symbols are used (single symbol gets length 1).
function buildLengths(freq, maxBits) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  const count = syms.length;
  if (count === 0) return lengths;
  if (count === 1) { lengths[syms[0]] = 1; return lengths; }
  syms.sort((a, b) => freq[a] - freq[b] || a - b);
  // Huffman tree, two-queue method. Leaves 0..count-1, internals count..2*count-2.
  const parent = new Int32Array(2 * count).fill(-1);
  const weight = new Float64Array(2 * count);
  for (let i = 0; i < count; i++) weight[i] = freq[syms[i]];
  let li = 0, qi = 0, next = count;
  const takeMin = () => {
    if (qi >= next - count || (li < count && weight[li] <= weight[count + qi])) return li++;
    return count + (qi++);
  };
  for (let k = 0; k < count - 1; k++) {
    const a = takeMin(), b = takeMin();
    parent[a] = next; parent[b] = next;
    weight[next] = weight[a] + weight[b];
    next++;
  }
  const root = 2 * count - 2;
  const depth = new Uint16Array(2 * count);
  let maxLen = 0;
  for (let i = 0; i < count; i++) {
    let d = 0, node = i;
    while (node !== root) { node = parent[node]; d++; }
    depth[i] = d;
    if (d > maxLen) maxLen = d;
  }
  const blCount = new Int32Array(Math.max(maxLen, maxBits) + 2);
  for (let i = 0; i < count; i++) blCount[depth[i]]++;
  // Cap lengths at maxBits; fix the Kraft sum to exactly 2^maxBits units.
  let over = 0;
  for (let l = maxBits + 1; l <= maxLen; l++) { over += blCount[l]; blCount[l] = 0; }
  blCount[maxBits] += over;
  let kraft = 0;
  for (let l = 1; l <= maxBits; l++) kraft += blCount[l] * (1 << (maxBits - l));
  const full = 1 << maxBits;
  while (kraft > full) {
    let bits = maxBits - 1;
    while (bits > 0 && blCount[bits] === 0) bits--;
    blCount[bits]--;
    blCount[bits + 1] += 2;
    blCount[maxBits]--;
    kraft -= 1;
  }
  // Assign shortest lengths to highest frequencies (optimal for this profile).
  const order = syms.slice().sort((a, b) => freq[b] - freq[a] || a - b);
  let p = 0;
  for (let l = 1; l <= maxBits; l++) {
    for (let k = 0; k < blCount[l]; k++) lengths[order[p++]] = l;
  }
  return lengths;
}

function codesFromLengths(lengths) {
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Uint16Array(maxLen + 1);
  for (const l of lengths) if (l) blCount[l]++;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) { code = (code + blCount[bits - 1]) << 1; nextCode[bits] = code; }
  const codes = new Uint32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) { const l = lengths[i]; if (l) codes[i] = nextCode[l]++; }
  return codes;
}

// DEFLATE packs Huffman codes most-significant bit first, but the bit writer
// packs least-significant bit first, so codes are bit-reversed before writing
// (as zlib does internally). Plain integer fields and extra bits are not reversed.
function revBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; }
  return r;
}
function revCodes(lengths) {
  const codes = codesFromLengths(lengths);
  const out = new Uint32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) out[i] = revBits(codes[i], lengths[i]);
  return out;
}

// ---------------- Bit writer (LSB-first) ----------------
class BitWriter {
  constructor(size) { this.out = new Uint8Array(size); this.pos = 0; this.bitBuf = 0; this.bitCnt = 0; }
  grow() { const o = new Uint8Array(this.out.length * 2); o.set(this.out); this.out = o; }
  writeBits(value, count) {
    this.bitBuf |= (value << this.bitCnt) >>> 0;
    this.bitCnt += count;
    while (this.bitCnt >= 8) {
      if (this.pos >= this.out.length) this.grow();
      this.out[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  writeBytes(bytes) {
    this.align();
    if (this.pos + bytes.length > this.out.length) { while (this.pos + bytes.length > this.out.length) this.grow(); }
    this.out.set(bytes, this.pos);
    this.pos += bytes.length;
  }
  align() {
    if (this.bitCnt > 0) {
      if (this.pos >= this.out.length) this.grow();
      this.out[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf = 0; this.bitCnt = 0;
    }
  }
  bytes() { this.align(); return this.out.subarray(0, this.pos); }
}

// ---------------- LZ77 parse ----------------
function hash3(d, p) {
  return (Math.imul((d[p] << 16) ^ (d[p + 1] << 8) ^ d[p + 2], 2654435761) >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
}

// Find longest match at pos (<= end), using head/prev chains that hold only
// positions < pos (chain.inserted tracks how far positions were inserted).
// Returns [len, dist].
function findMatch(data, pos, end, chain, maxChain) {
  const { head, prev } = chain;
  while (chain.inserted < pos) {
    const i = chain.inserted++;
    if (i + 2 < data.length) {
      const h = hash3(data, i);
      prev[i] = head[h];
      head[h] = i;
    }
  }
  let bestLen = 0, bestDist = 0;
  if (pos + 2 >= data.length) return [0, 0];
  const maxLen = Math.min(258, end - pos);
  if (maxLen < 3) return [0, 0];
  const h = hash3(data, pos);
  let cur = head[h];
  let steps = 0;
  while (cur !== -1 && steps < maxChain) {
    const dist = pos - cur;
    if (dist > MAX_DIST) break;
    if (bestLen === 0 || data[cur + bestLen] === data[pos + bestLen]) {
      let len = 0;
      while (len < maxLen && data[cur + len] === data[pos + len]) len++;
      if (len > bestLen) {
        bestLen = len; bestDist = dist;
        if (len >= maxLen) break;
      }
    }
    cur = prev[cur];
    steps++;
  }
  return [bestLen, bestDist];
}

// One hash-chain state: head/prev plus how many positions were inserted.
// A fresh state holds no positions; parseBlock inserts positions as it goes,
// so chains only ever reference positions before the current one.
function newChain(n) {
  return { head: new Int32Array(HASH_SIZE).fill(-1), prev: new Int32Array(n).fill(-1), inserted: 0 };
}

// Parse one block [bs, be) of data. litLen/distLen are the current cost model.
// Fills syms/dists/lx/dx (Uint16Array, capacity >= be-bs+1) and freq arrays.
// Returns item count (last item is the end-of-block symbol 256).
function parseBlock(data, bs, be, chain, litLen, distLen, syms, dists, lx, dx, freqLit, freqDist) {
  freqLit.fill(0);
  freqDist.fill(0);
  // Cost of a match of length len at distance dist, in bits.
  const costLen = new Uint16Array(259);
  for (let len = 3; len <= 258; len++) costLen[len] = litLen[LEN_SYM[len]] + LEN_EXT[LEN_SYM[len] - 257];
  let ip = 0;
  let pos = bs;
  while (pos < be) {
    const [len, dist] = findMatch(data, pos, be, chain, MAX_CHAIN);
    if (len >= 3) {
      let take = true;
      if (len < GOOD_LEN && pos + 1 < be) {
        const [len2, dist2] = findMatch(data, pos + 1, be, chain, MAX_CHAIN);
        if (len2 >= 3 && len2 > len) {
          const c2 = costLen[len2] + distLen[DIST_SYM[dist2]] + DIST_SYM_EXT[dist2];
          const c1 = litLen[data[pos]] + costLen[len] + distLen[DIST_SYM[dist]] + DIST_SYM_EXT[dist];
          if (c2 < c1) take = false;
        }
      }
      if (take) {
        const s = LEN_SYM[len];
        syms[ip] = s;
        dists[ip] = DIST_SYM[dist];
        lx[ip] = len - LEN_BASE[s - 257];
        dx[ip] = dist - DIST_BASE[DIST_SYM[dist]];
        freqLit[s]++; freqDist[DIST_SYM[dist]]++;
        ip++;
        pos += len;
        continue;
      }
    }
    syms[ip] = data[pos];
    dists[ip] = 0; lx[ip] = 0; dx[ip] = 0;
    freqLit[data[pos]]++;
    ip++;
    pos++;
  }
  syms[ip] = 256; dists[ip] = 0; lx[ip] = 0; dx[ip] = 0;
  freqLit[256]++;
  ip++;
  return ip;
}

// ---------------- Block emission ----------------
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// RLE-encode the concatenated lit+dist code lengths; returns tokens [sym, extra, extraBits].
function rleLengths(lengths) {
  const tokens = [];
  let i = 0;
  while (i < lengths.length) {
    const v = lengths[i];
    let run = 1;
    while (i + run < lengths.length && lengths[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); tokens.push([18, take - 11, 7]); r -= take; }
      if (r >= 3) { tokens.push([17, r - 3, 3]); r = 0; }
      while (r > 0) { tokens.push([0, 0, 0]); r--; }
    } else {
      tokens.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); tokens.push([16, take - 3, 2]); r -= take; }
      while (r > 0) { tokens.push([v, 0, 0]); r--; }
    }
    i += run;
  }
  return tokens;
}

// Exact bit cost of emitting items with the given dynamic lengths, including header.
function dynamicPlan(litLen, distLen, items, freqLit, freqDist, syms, dists, lx, dx) {
  let litCount = 257;
  for (let i = 287; i >= 257; i--) if (litLen[i]) { litCount = i + 1; break; }
  let distCount = 1;
  for (let i = 29; i >= 1; i--) if (distLen[i]) { distCount = i + 1; break; }
  const all = new Uint8Array(litCount + distCount);
  all.set(litLen.subarray(0, litCount), 0);
  all.set(distLen.subarray(0, distCount), litCount);
  const tokens = rleLengths(all);
  const clFreq = new Uint32Array(19);
  for (const [s] of tokens) clFreq[s]++;
  const clLen = buildLengths(clFreq, 7);
  let hclen = 4;
  for (let i = 18; i >= 4; i--) if (clLen[CL_ORDER[i]]) { hclen = i + 1; break; }
  let bits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (const [s, , eb] of tokens) bits += clLen[s] + eb;
  let extra = 0;
  for (let i = 0; i < items; i++) {
    const s = syms[i];
    if (s >= 257) extra += LEN_EXT[s - 257] + DIST_EXT[dists[i]];
  }
  for (let i = 0; i < 286; i++) if (freqLit[i]) bits += freqLit[i] * litLen[i];
  for (let i = 0; i < 30; i++) if (freqDist[i]) bits += freqDist[i] * distLen[i];
  bits += extra;
  return { litCount, distCount, tokens, clLen, hclen, bits };
}

function emitDynamic(bw, isLast, plan, litLen, distLen, items, syms, dists, lx, dx) {
  const litCodes = revCodes(litLen);
  const distCodes = revCodes(distLen);
  const clCodes = revCodes(plan.clLen);
  bw.writeBits(isLast ? 1 : 0, 1);
  bw.writeBits(2, 2);
  bw.writeBits(plan.litCount - 257, 5);
  bw.writeBits(plan.distCount - 1, 5);
  bw.writeBits(plan.hclen - 4, 4);
  for (let i = 0; i < plan.hclen; i++) bw.writeBits(plan.clLen[CL_ORDER[i]], 3);
  for (const [s, extra, eb] of plan.tokens) {
    bw.writeBits(clCodes[s], plan.clLen[s]);
    if (eb) bw.writeBits(extra, eb);
  }
  for (let i = 0; i < items; i++) {
    const s = syms[i];
    bw.writeBits(litCodes[s], litLen[s]);
    if (s >= 257) {
      bw.writeBits(lx[i], LEN_EXT[s - 257]);
      const ds = dists[i];
      bw.writeBits(distCodes[ds], distLen[ds]);
      bw.writeBits(dx[i], DIST_EXT[ds]);
    }
  }
}

function emitFixed(bw, isLast, items, syms, dists, lx, dx) {
  const litCodes = revCodes(FIXED_LIT_LEN);
  const distCodes = revCodes(FIXED_DIST_LEN);
  bw.writeBits(isLast ? 1 : 0, 1);
  bw.writeBits(1, 2);
  for (let i = 0; i < items; i++) {
    const s = syms[i];
    bw.writeBits(litCodes[s], FIXED_LIT_LEN[s]);
    if (s >= 257) {
      bw.writeBits(lx[i], LEN_EXT[s - 257]);
      const ds = dists[i];
      bw.writeBits(distCodes[ds], 5);
      bw.writeBits(dx[i], DIST_EXT[ds]);
    }
  }
}

function fixedCost(items, freqLit, freqDist, syms, dists) {
  let bits = 3;
  for (let i = 0; i < 286; i++) if (freqLit[i]) bits += freqLit[i] * FIXED_LIT_LEN[i];
  for (let i = 0; i < 30; i++) if (freqDist[i]) bits += freqDist[i] * 5;
  for (let i = 0; i < items; i++) {
    const s = syms[i];
    if (s >= 257) bits += LEN_EXT[s - 257] + DIST_EXT[dists[i]];
  }
  return bits;
}

// ---------------- Full deflate (zlib stream) ----------------
function deflate(data) {
  const n = data.length;
  // One hash-chain state per cost-model iteration: each iteration re-sweeps
  // the same blocks, so states cannot be shared (a later sweep would see
  // positions inserted beyond its current point). States are carried across
  // blocks, so matches may reference earlier blocks.
  const chains = [];
  for (let it = 0; it < ITERATIONS; it++) chains.push(newChain(n));
  const bw = new BitWriter(n + (n >> 2) + 65536);
  bw.writeBytes(new Uint8Array([0x78, 0x9c]));
  const syms = new Uint16Array(BLOCK + 1);
  const dists = new Uint16Array(BLOCK + 1);
  const lx = new Uint16Array(BLOCK + 1);
  const dx = new Uint16Array(BLOCK + 1);
  const freqLit = new Uint32Array(288);
  const freqDist = new Uint32Array(30);
  // Snapshots of the best parse seen for the current block.
  const sSyms = new Uint16Array(BLOCK + 1);
  const sDists = new Uint16Array(BLOCK + 1);
  const sLx = new Uint16Array(BLOCK + 1);
  const sDx = new Uint16Array(BLOCK + 1);
  for (let bs = 0; bs < n; bs += BLOCK) {
    const be = Math.min(n, bs + BLOCK);
    const isLast = be === n;
    let litLen = FIXED_LIT_LEN;
    let distLen = FIXED_DIST_LEN;
    let items = 0;
    // Cost-model iterations; keep the parse with the lowest actual emission
    // cost (later iterations can overfit and get worse).
    let bestBits = Infinity, bestItems = 0, bestLitLen = null, bestDistLen = null, bestPlan = null, bestDynamic = true;
    for (let it = 0; it < ITERATIONS; it++) {
      items = parseBlock(data, bs, be, chains[it], litLen, distLen, syms, dists, lx, dx, freqLit, freqDist);
      litLen = buildLengths(freqLit, 15);
      distLen = buildLengths(freqDist, 15);
      if (!distLen.some((v) => v)) distLen[0] = 1; // no matches: keep one dummy distance code
      const plan = dynamicPlan(litLen, distLen, items, freqLit, freqDist, syms, dists, lx, dx);
      const fc = fixedCost(items, freqLit, freqDist, syms, dists);
      const bits = Math.min(plan.bits, fc);
      if (bits < bestBits) {
        bestBits = bits;
        bestItems = items;
        sSyms.set(syms.subarray(0, items));
        sDists.set(dists.subarray(0, items));
        sLx.set(lx.subarray(0, items));
        sDx.set(dx.subarray(0, items));
        bestLitLen = litLen.slice();
        bestDistLen = distLen.slice();
        bestPlan = plan;
        bestDynamic = plan.bits <= fc;
      }
    }
    if (bestDynamic) {
      emitDynamic(bw, isLast, bestPlan, bestLitLen, bestDistLen, bestItems, sSyms, sDists, sLx, sDx);
    } else {
      emitFixed(bw, isLast, bestItems, sSyms, sDists, sLx, sDx);
    }
  }
  const body = bw.bytes();
  const out = new Uint8Array(body.length + 4);
  out.set(body, 0);
  const a = adler32(data);
  out[body.length] = (a >>> 24) & 0xff;
  out[body.length + 1] = (a >>> 16) & 0xff;
  out[body.length + 2] = (a >>> 8) & 0xff;
  out[body.length + 3] = a & 0xff;
  return out;
}

// ---------------- PNG writer ----------------
function writePng(img, zlibData) {
  const chunks = [];
  let size = 8;
  const ihdr = new Uint8Array(13);
  const v = new DataView(ihdr.buffer);
  v.setUint32(0, W); v.setUint32(4, H);
  ihdr[8] = 8; ihdr[9] = img.colourType;
  const parts = [['IHDR', ihdr]];
  if (img.colourType === 3) {
    parts.push(['PLTE', img.plte]);
    if (img.trns) parts.push(['tRNS', img.trns]);
  }
  parts.push(['IDAT', zlibData]);
  parts.push(['IEND', new Uint8Array(0)]);
  for (const [, d] of parts) size += 12 + d.length;
  const out = new Uint8Array(size);
  const ov = new DataView(out.buffer);
  out.set([137, 80, 78, 71, 13, 10, 26, 10], 0);
  let at = 8;
  for (const [type, d] of parts) {
    ov.setUint32(at, d.length);
    out[at + 4] = type.charCodeAt(0); out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2); out[at + 7] = type.charCodeAt(3);
    out.set(d, at + 8);
    ov.setUint32(at + 8 + d.length, crc32(out, at + 4, at + 8 + d.length));
    at += 12 + d.length;
  }
  return out;
}

// ---------------- Main ----------------
// Filter the whole image with one fixed filter type.
function filterFixed(samples, bpp, type) {
  const stride = W * bpp;
  const raw = new Uint8Array(H * (stride + 1));
  for (let y = 0; y < H; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    raw[y * (stride + 1)] = type;
    filterRow(type, cur, prev, bpp, raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)));
  }
  return raw;
}

// Choose the filter per band of rows: for each band, the candidate version
// whose slice compresses smallest under zlib level 6 (a fast proxy for the
// real deflater; level 1 ranks badly, level 9 costs twice the time for ~4k
// points). Whole-image strategies disagree wildly per image (no filter wins
// on flat shots, Paeth/Up on rich ones), and bands adapt to mixed content.
function chooseFiltered(samples, bpp) {
  const stride = W * bpp;
  const rowLen = stride + 1;
  const versions = [0, 1, 2, 3, 4].map((t) => filterFixed(samples, bpp, t));
  versions.push(filterImage(samples, bpp)); // entropy-adaptive candidate
  const nbands = Math.ceil(H / BAND_ROWS);
  const bandSum = new Float64Array(versions.length);
  const raw = new Uint8Array(H * rowLen);
  for (let b = 0; b < nbands; b++) {
    const y0 = b * BAND_ROWS, y1 = Math.min(H, y0 + BAND_ROWS);
    let best = Infinity, bestT = 0;
    for (let t = 0; t < versions.length; t++) {
      const s = deflateSync(versions[t].subarray(y0 * rowLen, y1 * rowLen), { level: 6 }).length;
      bandSum[t] += s;
      if (s < best) { best = s; bestT = t; }
    }
    raw.set(versions[bestT].subarray(y0 * rowLen, y1 * rowLen), y0 * rowLen);
  }
  // Guard against the band proxy's blind spot (it ignores cross-band matches):
  // keep the best whole-image version if it is smaller at level 6. The best
  // whole version is the one with the smallest band-sum (no extra work).
  let bestWholeT = 0;
  for (let t = 1; t < versions.length; t++) if (bandSum[t] < bandSum[bestWholeT]) bestWholeT = t;
  if (deflateSync(raw, { level: 6 }).length > deflateSync(versions[bestWholeT], { level: 6 }).length) return versions[bestWholeT];
  return raw;
}

function main() {
  for (const id of readdirSync(INPUT).sort()) {
    const inPath = join(INPUT, id, 'image.png');
    const rgba = decodeInput(readFileSync(inPath));
    const img = reduce(rgba);
    const raw = chooseFiltered(img.samples, img.bpp);
    const png = writePng(img, deflate(raw));
    const dir = join(OUTPUT, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'image.png'), png);
  }
}
main();
