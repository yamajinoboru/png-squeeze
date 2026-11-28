// png-squeeze-01: lossless PNG recompressor.
// Reads /input/<id>/image.png (1280x720 stored RGBA PNG), writes the smallest
// lossless PNG it can to /output/<id>/image.png. Node 22, stdlib only.
// Deterministic: fixed work budgets, no clock, no randomness.
// Reduces colour channels, selects filters in bands, then searches LZ77
// parses and Huffman block boundaries using deterministic work limits.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync, deflateSync } from 'node:zlib';

const W = 1280;
const H = 720;
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const BLOCK = 240000;       // raw bytes sharing a parse cost model
const SPLIT_UNIT = 15000;   // spacing for candidate Huffman block boundaries
const MAX_GROUP = 20;       // maximum segments priced together
const ITERATIONS = 2;
const BAND_ROWS = 45;
const FILTER_LEVEL = 6;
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

function filterImage(versions, bpp) {
  const stride = W * bpp;
  const rowLen = stride + 1;
  const raw = new Uint8Array(H * (stride + 1));
  // Pass A: fixed Paeth -> global byte frequencies.
  const freq = new Uint32Array(256);
  for (let y = 0; y < H; y++) {
    const first = y * rowLen + 1;
    for (let i = 0; i < stride; i++) freq[versions[4][first + i]]++;
  }
  // Passes B/C: per-row entropy choice, then re-estimate and re-choose once.
  for (let pass = 0; pass < 2; pass++) {
    const cost = costTable(freq, H * stride);
    freq.fill(0);
    for (let y = 0; y < H; y++) {
      const first = y * rowLen + 1;
      let best = 0, bestCost = Infinity;
      for (let t = 0; t < 5; t++) {
        let s = 0;
        const candidate = versions[t];
        for (let i = 0; i < stride; i++) s += cost[candidate[first + i]];
        if (s < bestCost) { bestCost = s; best = t; }
      }
      raw[y * (stride + 1)] = best;
      const chosen = versions[best];
      raw.set(chosen.subarray(first, first + stride), first);
      for (let i = 0; i < stride; i++) freq[chosen[first + i]]++;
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
const BUILD_SYMS: number[] = [];
const BUILD_PARENT = new Int32Array(576);
const BUILD_WEIGHT = new Float64Array(576);
const BUILD_DEPTH = new Uint16Array(576);
const BUILD_BL_COUNT = new Int32Array(290);
function buildLengths(freq, maxBits, lengths) {
  const n = freq.length;
  lengths.fill(0);
  const syms = BUILD_SYMS;
  syms.length = 0;
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  const count = syms.length;
  if (count === 0) return lengths;
  if (count === 1) { lengths[syms[0]] = 1; return lengths; }
  syms.sort((a, b) => freq[a] - freq[b] || a - b);
  // Huffman tree, two-queue method. Leaves 0..count-1, internals count..2*count-2.
  const parent = BUILD_PARENT;
  const weight = BUILD_WEIGHT;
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
  const depth = BUILD_DEPTH;
  // Each parent has a higher index than its children.
  depth[root] = 0;
  const blCount = BUILD_BL_COUNT;
  blCount.fill(0);
  let maxLen = 0;
  for (let i = root - 1; i >= 0; i--) {
    const d = depth[i] = depth[parent[i]] + 1;
    if (i < count) {
      blCount[d]++;
      if (d > maxLen) maxLen = d;
    }
  }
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
  // Visit equal-frequency runs from high to low, but keep symbol IDs
  // ascending inside each run, including ties split across code lengths.
  let first = count, after = count, pos = count;
  for (let l = 1; l <= maxBits; l++) {
    for (let k = 0; k < blCount[l]; k++) {
      if (pos === after) {
        after = first;
        const f = freq[syms[--first]];
        while (first > 0 && freq[syms[first - 1]] === f) first--;
        pos = first;
      }
      lengths[syms[pos++]] = l;
    }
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
const FIXED_LIT_CODES = revCodes(FIXED_LIT_LEN);
const FIXED_DIST_CODES = revCodes(FIXED_DIST_LEN);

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
const PREFIX_LENGTHS = [3,4,6,9,14,22,32,48,72,108,160,216,258];
const MATCH_SLOTS = 12;
const COST_UNIT = 32;
const PREFIX_POWERS = PREFIX_LENGTHS.map((width) => {
  let power = 1;
  for (let i = 0; i < width; i++) power = Math.imul(power, 0x1e35a7bd);
  return power;
});

const matchScratch = {
  prefix: new Uint32Array(BLOCK + MAX_DIST + 1),
  longest: new Uint16Array(BLOCK),
  lastDistance: new Uint16Array(BLOCK),
  list: new Uint32Array(BLOCK * MATCH_SLOTS),
  counts: new Uint8Array(BLOCK + 1),
  links: new Int32Array(MAX_DIST),
  verifiedEnd: new Int32Array(MAX_DIST + 1),
  head: new Int32Array(1 << 17),
};
let nextMatchOrigin = 1;

// Hashes propose matches. Only byte comparisons establish their lengths.
function matchIndex(data, start, end) {
  const count = end - start;
  const base = Math.max(0, start - MAX_DIST);
  const multiplier = 0x1e35a7bd;
  const { prefix, longest, lastDistance, list, counts, links, verifiedEnd, head } = matchScratch;
  for (let p = base; p < end; p++) {
    prefix[p - base + 1] = Math.imul(prefix[p - base], multiplier) + data[p] + 1;
  }

  longest.fill(0, 0, count);
  lastDistance.fill(0, 0, count);
  counts.fill(0, 0, count + 1);
  let last = end - 1;
  for (let widthIndex = 0; widthIndex < PREFIX_LENGTHS.length; widthIndex++) {
    const width = PREFIX_LENGTHS[widthIndex];
    // Wider prefixes cannot visit the discarded tail. A position already
    // matched to its limit cannot contribute a new candidate of its own.
    last = Math.min(last, end - width);
    while (last >= start && longest[last - start] === Math.min(258, end - last)) last--;
    if (last < start) break;

    // Disjoint coordinate ranges make stale heads negative and stale
    // verification endpoints smaller than p without clearing either table.
    if (nextMatchOrigin + end > 0x7fffffff) {
      head.fill(0);
      verifiedEnd.fill(0);
      nextMatchOrigin = 1;
    }
    const origin = nextMatchOrigin;
    nextMatchOrigin += end + 1;
    const power = PREFIX_POWERS[widthIndex];
    for (let p = base; p <= last; p++) {
      const hash = prefix[p - base + width] - Math.imul(prefix[p - base], power);
      const slot = (hash ^ (hash >>> 17)) & (head.length - 1);
      const previous = head[slot] - origin;
      head[slot] = p + origin;
      const i = p - start;
      const limit = Math.min(258, end - p);
      if (i >= 0 && longest[i] < limit) {
        let q = previous;
        for (let trial = 0; trial < 4 && q >= 0 && p - q <= MAX_DIST; trial++) {
          const distance = p - q;
          if (distance !== lastDistance[i] &&
              (longest[i] < 3 || data[q + longest[i]] === data[p + longest[i]])) {
            // Earlier comparisons at this distance can cover most of a flat run.
            let length = Math.max(0, verifiedEnd[distance] - origin - p);
            while (length < limit && data[p + length] === data[q + length]) length++;
            verifiedEnd[distance] = origin + p + length;
            if (length >= 3 && length > longest[i]) {
              const offset = i * MATCH_SLOTS;
              let used = counts[i];
              while (used && (list[offset + used - 1] & 65535) >= distance) used--;
              if (used === MATCH_SLOTS) used--;
              list[offset + used] = (length << 16) | distance;
              counts[i] = used + 1;
              longest[i] = length;
              lastDistance[i] = distance;
              if (length === limit) break;
            }
          }
          q = links[q & (MAX_DIST - 1)];
        }
      }
      // A reference exactly 32 KiB back shares this slot with p.
      links[p & (MAX_DIST - 1)] = previous;
    }
  }
  return matchScratch;
}

// Blocks and refinement passes run sequentially. Only the DP padding must
// start at zero: active entries are overwritten in reverse position order.
const parseScratch = {
  cost: new Int32Array(BLOCK + 258),
  chosenLength: new Uint16Array(BLOCK),
  chosenDistance: new Uint16Array(BLOCK),
  span: Array.from({ length: 8 }, () => new Uint8Array(BLOCK + 258)),
  lengthBits: new Uint16Array(LEN_BASE.length),
  distanceBits: new Uint16Array(MAX_DIST + 1),
  ranges: Array.from({ length: 28 }, () => ({ lo: 0, hi: 0, bits: 0 })),
  groupAt: new Uint8Array(259),
  spanLevels: new Uint8Array(Math.ceil(BLOCK / 256) + 1),
};
const seedLit = new Uint32Array(288), seedDist = new Uint32Array(30);
const modelLit = [new Uint16Array(288), new Uint16Array(288)];
const modelDist = [new Uint16Array(30), new Uint16Array(30)];

// Bound the suffix table work once per block. A short-length query at i
// covers at most [i+3, i+257], including all subranges used to build it.
function prepareSpanLevels(matches, n) {
  const { list, counts } = matches;
  const levels = parseScratch.spanLevels;
  levels.fill(0);
  for (let start = 0; start < n; start += 256) {
    const end = Math.min(start + 256, n);
    let longest = 2;
    for (let i = start; i < end && longest < 130; i++) {
      const used = counts[i];
      if (used) longest = Math.max(longest, list[i * MATCH_SLOTS + used - 1] >>> 16);
    }
    // 130 is the first match with a 128-element short-length range.
    const level = 31 - Math.clz32(Math.max(1, Math.min(longest, 257) - 2));
    const page = start >>> 8;
    // Non-singleton subranges start no later than i+256.
    levels[page] = Math.max(levels[page], level);
    levels[page + 1] = level;
  }
}

function entropyCosts(freq, out) {
  let total = 0;
  for (const f of freq) total += f;
  for (let i = 0; i < freq.length; i++) {
    out[i] = Math.round(COST_UNIT * Math.max(0.2, Math.log2(Math.max(1, total) / (freq[i] || 0.5))));
  }
  return out;
}

// Seed the model with a cheap lazy parse so even the first shortest-path
// pass has a local estimate for the cost of literals and distances.
function initialCosts(data, start, end, matches) {
  const lit = seedLit.fill(0), dist = seedDist.fill(0);
  const { list, counts } = matches;
  for (let i = 0; i < end - start;) {
    let length = 0, distance = 0;
    if (counts[i]) {
      const match = list[i * MATCH_SLOTS + counts[i] - 1];
      length = match >>> 16;
      distance = match & 65535;
      if (length < 64 && counts[i + 1]) {
        const next = list[(i + 1) * MATCH_SLOTS + counts[i + 1] - 1];
        if ((next >>> 16) > length + 1) length = 0;
      }
    }
    if (length >= 3 && !(length === 3 && distance > 4096)) {
      lit[LEN_SYM[length]]++;
      // Short matches compete with literal strings, especially in gradients.
      if (length <= 12) for (let j = 0; j < length; j++) lit[data[start + i + j]]++;
      dist[DIST_SYM[distance]]++;
      i += length;
    } else {
      lit[data[start + i++]]++;
    }
  }
  lit[256] = 1;
  return [entropyCosts(lit, modelLit[0]), entropyCosts(dist, modelDist[0])];
}

function parseReverse(data, start, end, matches, litCost, distCost, syms, dists, lx, dx, freqLit, freqDist) {
  const n = end - start;
  const { cost, chosenLength, chosenDistance, lengthBits, distanceBits, ranges, groupAt, span } = parseScratch;
  cost.fill(0, n, n + 258);
  for (let j = 1; j < span.length; j++) span[j].fill(0, n, n + 258);
  for (let s = 0; s < DIST_BASE.length; s++) {
    distanceBits.fill(distCost[s] + COST_UNIT * DIST_EXT[s], DIST_BASE[s], DIST_BASE[s + 1]);
  }
  let rangeCount = 0, minShortCost = Infinity;
  for (let s = 0; s < LEN_BASE.length; s++) {
    const bits = lengthBits[s] = litCost[257 + s] + COST_UNIT * LEN_EXT[s];
    if (s === 28) break; // Length 258 is priced separately.
    const lo = LEN_BASE[s], hi = LEN_BASE[s + 1] - 1;
    if (rangeCount === 0 || ranges[rangeCount - 1].bits !== bits) {
      const group = ranges[rangeCount++];
      group.lo = lo;
      group.bits = bits;
    }
    ranges[rangeCount - 1].hi = hi;
    groupAt.fill(rangeCount - 1, lo, hi + 1);
    minShortCost = Math.min(minShortCost, bits);
  }

  // In a range of equal-priced lengths only the cheapest suffix matters.
  // Two overlapping power-of-two ranges answer that minimum in constant time.
  function cheapestSuffix(lo, hi) {
    const level = 31 - Math.clz32(hi - lo + 1);
    const tab = span[level];
    const right = hi + 1 - (1 << level);
    const a = lo + tab[lo], b = right + tab[right];
    return cost[a] <= cost[b] ? a : b;
  }
  const { list, counts } = matches;
  for (let i = n - 1; i >= 0; i--) {
    let best = cost[i + 1] + litCost[data[start + i]];
    let bestLength = 1, bestDistance = 0;
    let distancePrice = Infinity, distance = 0;
    const offset = i * MATCH_SLOTS;
    for (let m = counts[i] - 1; m >= 0; m--) {
      const match = list[offset + m];
      let upper = match >>> 16;
      const d = match & 65535;
      if (distanceBits[d] < distancePrice) {
        distancePrice = distanceBits[d];
        distance = d;
      }
      const lower = m ? (list[offset + m - 1] >>> 16) + 1 : 3;
      if (upper === 258) {
        const candidate = cost[i + 258] + lengthBits[28] + distancePrice;
        if (candidate < best) { best = candidate; bestLength = 258; bestDistance = distance; }
        upper = 257;
      }
      if (upper < lower) continue;
      const cheapest = cheapestSuffix(i + lower, i + upper);
      const bound = cost[cheapest] + distancePrice + minShortCost;
      if (bound >= best) continue;
      const firstGroup = groupAt[lower], lastGroup = groupAt[upper];
      if (firstGroup === lastGroup) {
        const candidate = cost[cheapest] + ranges[firstGroup].bits + distancePrice;
        if (candidate < best) { best = candidate; bestLength = cheapest - i; bestDistance = distance; }
        continue;
      }
      for (let g = firstGroup; g <= lastGroup; g++) {
        const group = ranges[g];
        const lo = Math.max(lower, group.lo), hi = Math.min(upper, group.hi);
        const suffix = cheapestSuffix(i + lo, i + hi);
        const candidate = cost[suffix] + group.bits + distancePrice;
        if (candidate < best) {
          best = candidate;
          bestLength = suffix - i;
          bestDistance = distance;
        }
      }
    }
    cost[i] = best;
    chosenLength[i] = bestLength;
    chosenDistance[i] = bestDistance;
    let a = 0; // Left minimum from the previous level at this position.
    const levels = parseScratch.spanLevels[i >>> 8];
    for (let j = 1; j <= levels; j++) {
      const half = 1 << (j - 1);
      const b = half + span[j - 1][i + half];
      a = cost[i + a] < cost[i + b] ? a : b;
      span[j][i] = a;
    }
  }

  freqLit.fill(0);
  freqDist.fill(0);
  let items = 0;
  for (let i = 0; i < n; items++) {
    const length = chosenLength[i];
    const symbol = length === 1 ? data[start + i] : LEN_SYM[length];
    syms[items] = symbol;
    freqLit[symbol]++;
    if (length > 1) {
      const distance = chosenDistance[i], ds = DIST_SYM[distance];
      dists[items] = ds;
      lx[items] = length - LEN_BASE[symbol - 257];
      dx[items] = distance - DIST_BASE[ds];
      freqDist[ds]++;
    }
    i += length;
  }
  syms[items] = 256;
  freqLit[256]++;
  return items + 1;
}

// ---------------- Block emission ----------------
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// RLE-encode the concatenated lit+dist code lengths; returns tokens [sym, extra, extraBits].
const RLE_TOKENS = new Uint8Array((288 + 30) * 3);
function rleLengths(lengths) {
  const tokens = RLE_TOKENS;
  let written = 0;
  function append(symbol, extra, bits) {
    tokens[written++] = symbol;
    tokens[written++] = extra;
    tokens[written++] = bits;
  }
  let i = 0;
  while (i < lengths.length) {
    const v = lengths[i];
    let run = 1;
    while (i + run < lengths.length && lengths[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); append(18, take - 11, 7); r -= take; }
      if (r >= 3) { append(17, r - 3, 3); r = 0; }
      while (r > 0) { append(0, 0, 0); r--; }
    } else {
      append(v, 0, 0);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); append(16, take - 3, 2); r -= take; }
      while (r > 0) { append(v, 0, 0); r--; }
    }
    i += run;
  }
  return tokens.subarray(0, written);
}

// Exact bit cost of emitting items with the given dynamic lengths, including header.
const DYNAMIC_ALL_LENGTHS = new Uint8Array(318);
const DYNAMIC_CL_FREQ = new Uint32Array(19);
function dynamicPlanFromFreq(litLen, distLen, freqLit, freqDist) {
  let litCount = 257;
  for (let i = 287; i >= 257; i--) if (litLen[i]) { litCount = i + 1; break; }
  let distCount = 1;
  for (let i = 29; i >= 1; i--) if (distLen[i]) { distCount = i + 1; break; }
  const all = DYNAMIC_ALL_LENGTHS;
  all.set(litLen.subarray(0, litCount));
  all.set(distLen.subarray(0, distCount), litCount);
  const tokens = rleLengths(all.subarray(0, litCount + distCount));
  const clFreq = DYNAMIC_CL_FREQ;
  clFreq.fill(0);
  for (let i = 0; i < tokens.length; i += 3) clFreq[tokens[i]]++;
  const clLen = buildLengths(clFreq, 7, PLAN_CL_LENGTHS);
  let hclen = 4;
  for (let i = 18; i >= 4; i--) if (clLen[CL_ORDER[i]]) { hclen = i + 1; break; }
  let bits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (let i = 0; i < tokens.length; i += 3) bits += clLen[tokens[i]] + tokens[i + 2];
  for (let i = 0; i < 286; i++) if (freqLit[i]) bits += freqLit[i] * litLen[i];
  for (let i = 0; i < 30; i++) if (freqDist[i]) bits += freqDist[i] * distLen[i];
  for (let i = 257; i <= 285; i++) bits += freqLit[i] * LEN_EXT[i - 257];
  for (let i = 0; i < 30; i++) bits += freqDist[i] * DIST_EXT[i];
  return { litCount, distCount, tokens, clLen, hclen, bits };
}

function emitDynamicRange(bw, isLast, plan, litLen, distLen, start, end, syms, dists, lx, dx) {
  const litCodes = revCodes(litLen), distCodes = revCodes(distLen), clCodes = revCodes(plan.clLen);
  bw.writeBits(isLast ? 1 : 0, 1);
  bw.writeBits(2, 2);
  bw.writeBits(plan.litCount - 257, 5);
  bw.writeBits(plan.distCount - 1, 5);
  bw.writeBits(plan.hclen - 4, 4);
  for (let i = 0; i < plan.hclen; i++) bw.writeBits(plan.clLen[CL_ORDER[i]], 3);
  for (let i = 0; i < plan.tokens.length; i += 3) {
    const sym = plan.tokens[i], extra = plan.tokens[i + 1], extraBits = plan.tokens[i + 2];
    bw.writeBits(clCodes[sym], plan.clLen[sym]);
    if (extraBits) bw.writeBits(extra, extraBits);
  }
  for (let i = start; i < end; i++) {
    const sym = syms[i];
    bw.writeBits(litCodes[sym], litLen[sym]);
    if (sym >= 257) {
      bw.writeBits(lx[i], LEN_EXT[sym - 257]);
      const ds = dists[i];
      bw.writeBits(distCodes[ds], distLen[ds]);
      bw.writeBits(dx[i], DIST_EXT[ds]);
    }
  }
  bw.writeBits(litCodes[256], litLen[256]);
}

function emitFixedRange(bw, isLast, start, end, syms, dists, lx, dx) {
  const litCodes = FIXED_LIT_CODES, distCodes = FIXED_DIST_CODES;
  bw.writeBits(isLast ? 1 : 0, 1);
  bw.writeBits(1, 2);
  for (let i = start; i < end; i++) {
    const sym = syms[i];
    bw.writeBits(litCodes[sym], FIXED_LIT_LEN[sym]);
    if (sym >= 257) {
      bw.writeBits(lx[i], LEN_EXT[sym - 257]);
      const ds = dists[i];
      bw.writeBits(distCodes[ds], 5);
      bw.writeBits(dx[i], DIST_EXT[ds]);
    }
  }
  bw.writeBits(litCodes[256], FIXED_LIT_LEN[256]);
}

// Each plan is priced or emitted before another plan is built.
const PLAN_LIT_LENGTHS = new Uint8Array(288);
const PLAN_DIST_LENGTHS = new Uint8Array(30);
const PLAN_CL_LENGTHS = new Uint8Array(19);
function blockPlan(freqL, freqD) {
  const ll = buildLengths(freqL, 15, PLAN_LIT_LENGTHS), dl = buildLengths(freqD, 15, PLAN_DIST_LENGTHS);
  if (!dl.some((v) => v)) dl[0] = 1;
  const plan = dynamicPlanFromFreq(ll, dl, freqL, freqD);
  let fixedBits = 3;
  for (let s = 0; s < 286; s++) if (freqL[s]) fixedBits += freqL[s] * FIXED_LIT_LEN[s];
  for (let s = 0; s < 30; s++) if (freqD[s]) fixedBits += freqD[s] * 5;
  for (let s = 257; s <= 285; s++) fixedBits += freqL[s] * LEN_EXT[s - 257];
  for (let s = 0; s < 30; s++) fixedBits += freqD[s] * DIST_EXT[s];
  return { bits: Math.min(plan.bits, fixedBits), dynamic: plan.bits <= fixedBits, ll, dl, plan };
}

// ---------------- Full deflate (zlib stream) ----------------
function deflate(data) {
  const n = data.length;
  const bw = new BitWriter(n + (n >> 2) + 65536);
  bw.writeBytes(new Uint8Array([0x78, 0x9c]));
  const syms = new Uint16Array(BLOCK + 1), dists = new Uint16Array(BLOCK + 1);
  const lx = new Uint16Array(BLOCK + 1), dx = new Uint16Array(BLOCK + 1);
  const freqLit = new Uint32Array(288), freqDist = new Uint32Array(30);
  const allSyms = new Uint16Array(n), allDists = new Uint16Array(n);
  const allLx = new Uint16Array(n), allDx = new Uint16Array(n);

  // Histograms at token boundaries let different blocks share a Huffman tree
  // when that saves more bits than a separate tree costs to describe.
  const capacity = Math.ceil(n / BLOCK) * Math.ceil(BLOCK / SPLIT_UNIT) + 1;
  const boundary = new Uint32Array(capacity);
  const litPrefix = new Uint32Array(capacity * 288), distPrefix = new Uint32Array(capacity * 30);
  let tokenCount = 0, segmentCount = 0;
  function saveSegment() {
    const lit = segmentCount * 288, dist = segmentCount * 30;
    for (let s = 0; s < 288; s++) litPrefix[lit + 288 + s] = litPrefix[lit + s] + freqLit[s];
    for (let s = 0; s < 30; s++) distPrefix[dist + 30 + s] = distPrefix[dist + s] + freqDist[s];
    boundary[++segmentCount] = tokenCount;
    freqLit.fill(0);
    freqDist.fill(0);
  }

  for (let start = 0; start < n; start += BLOCK) {
    const end = Math.min(n, start + BLOCK);
    const matches = matchIndex(data, start, end);
    prepareSpanLevels(matches, end - start);
    let [litCost, distCost] = initialCosts(data, start, end, matches);
    let bestBits = Infinity, bestItems = 0;
    const iters = data.length <= 1000000 ? 6 : data.length <= 2900000 ? 3 : 2;
    for (let it = 0; it < iters; it++) {
      const items = parseReverse(data, start, end, matches, litCost, distCost, syms, dists, lx, dx, freqLit, freqDist);
      const bits = blockPlan(freqLit, freqDist).bits;
      if (bits < bestBits) {
        bestBits = bits;
        bestItems = items - 1; // add one EOB per final block, after partitioning
        allSyms.set(syms.subarray(0, bestItems), tokenCount);
        allDists.set(dists.subarray(0, bestItems), tokenCount);
        allLx.set(lx.subarray(0, bestItems), tokenCount);
        allDx.set(dx.subarray(0, bestItems), tokenCount);
      }
      if (it + 1 === iters) break;
      const next = (it + 1) & 1;
      const nextLit = entropyCosts(freqLit, modelLit[next]), nextDist = entropyCosts(freqDist, modelDist[next]);
      if (nextLit.every((v, i) => v === litCost[i]) && nextDist.every((v, i) => v === distCost[i])) break;
      litCost = nextLit;
      distCost = nextDist;
    }

    freqLit.fill(0);
    freqDist.fill(0);
    let consumed = 0, nextCut = SPLIT_UNIT;
    const last = tokenCount + bestItems;
    while (tokenCount < last) {
      const sym = allSyms[tokenCount];
      freqLit[sym]++;
      if (sym < 256) consumed++;
      else {
        consumed += LEN_BASE[sym - 257] + allLx[tokenCount];
        freqDist[allDists[tokenCount]]++;
      }
      tokenCount++;
      if (consumed >= nextCut && tokenCount < last) {
        saveSegment();
        nextCut += SPLIT_UNIT;
      }
    }
    saveSegment();
  }

  function planGroup(first, after) {
    for (let s = 0; s < 288; s++) freqLit[s] = litPrefix[after * 288 + s] - litPrefix[first * 288 + s];
    for (let s = 0; s < 30; s++) freqDist[s] = distPrefix[after * 30 + s] - distPrefix[first * 30 + s];
    freqLit[256]++;
    return blockPlan(freqLit, freqDist);
  }
  const cost = new Float64Array(segmentCount + 1).fill(Infinity);
  const previous = new Int32Array(segmentCount + 1);
  cost[0] = 0;
  for (let after = 1; after <= segmentCount; after++) {
    for (let first = Math.max(0, after - MAX_GROUP); first < after; first++) {
      const bits = cost[first] + planGroup(first, after).bits;
      if (bits < cost[after]) { cost[after] = bits; previous[after] = first; }
    }
  }
  const stops = [];
  for (let after = segmentCount; after; after = previous[after]) stops.push(after);
  for (const after of stops.reverse()) {
    const first = previous[after], group = planGroup(first, after);
    const start = boundary[first], end = boundary[after];
    const last = after === segmentCount;
    if (group.dynamic) emitDynamicRange(bw, last, group.plan, group.ll, group.dl, start, end, allSyms, allDists, allLx, allDx);
    else emitFixedRange(bw, last, start, end, allSyms, allDists, allLx, allDx);
  }
  const body = bw.bytes();
  const out = new Uint8Array(body.length + 4);
  out.set(body);
  new DataView(out.buffer).setUint32(body.length, adler32(data));
  return out;
}

// ---------------- PNG writer ----------------
function writePng(img, zlibData) {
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

// Repeated scanlines and smooth gradients benefit from different predictors.
function repeatAwareRows(versions, rowLen, bpp) {
  const flat = new Uint8Array(rowLen * H);
  const gradient = new Uint8Array(rowLen * H);
  const seen = new Int32Array(256);
  const score = (raw, y, filter) => {
    let changes = 0, nonzero = 0, distinct = 0;
    const first = rowLen * y + 1, end = rowLen * (y + 1);
    const stamp = y * 3 + filter + 1;
    for (let i = first; i < end; i++) {
      const v = raw[i];
      if (v) nonzero++;
      if (i < first + bpp || v !== raw[i - bpp]) changes++;
      if (seen[v] !== stamp) { seen[v] = stamp; distinct++; }
    }
    return { nonzero, cost: changes + nonzero * 0.002 + distinct * 0.8 };
  };
  for (let y = 0; y < H; y++) {
    const up = score(versions[2], y, 2);
    const sub = score(versions[1], y, 1);
    const first = y * rowLen, end = first + rowLen;
    flat.set(versions[up.nonzero === 0 ? 2 : 0].subarray(first, end), first);
    gradient.set(versions[up.cost < sub.cost ? 2 : 1].subarray(first, end), first);
  }
  return [flat, gradient];
}

// Price each candidate band, then guard against losing cross-band matches.
function chooseFiltered(samples, bpp) {
  const stride = W * bpp;
  const rowLen = stride + 1;
  const versions = [0, 1, 2, 3, 4].map((t) => filterFixed(samples, bpp, t));
  versions.push(filterImage(versions, bpp)); // entropy-adaptive candidate
  versions.push(...repeatAwareRows(versions, rowLen, bpp));
  const nbands = Math.ceil(H / BAND_ROWS);
  const bandSum = new Float64Array(versions.length);
  const raw = new Uint8Array(H * rowLen);
  for (let b = 0; b < nbands; b++) {
    const y0 = b * BAND_ROWS, y1 = Math.min(H, y0 + BAND_ROWS);
    let best = Infinity, bestT = 0;
    for (let t = 0; t < versions.length; t++) {
      const s = deflateSync(versions[t].subarray(y0 * rowLen, y1 * rowLen), { level: FILTER_LEVEL }).length;
      bandSum[t] += s;
      if (s < best) { best = s; bestT = t; }
    }
    raw.set(versions[bestT].subarray(y0 * rowLen, y1 * rowLen), y0 * rowLen);
  }
  // Guard against the band proxy's blind spot (it ignores cross-band matches):
  // keep the best whole-image version if it is smaller under the same zlib proxy. The best
  // whole version is the one with the smallest band-sum (no extra work).
  let bestWholeT = 0;
  for (let t = 1; t < versions.length; t++) if (bandSum[t] < bandSum[bestWholeT]) bestWholeT = t;
  if (deflateSync(raw, { level: FILTER_LEVEL }).length > deflateSync(versions[bestWholeT], { level: FILTER_LEVEL }).length) return versions[bestWholeT];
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
