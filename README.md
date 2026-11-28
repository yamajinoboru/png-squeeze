# png-squeeze

[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/yamajinoboru/png-squeeze/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/yamajinoboru/png-squeeze/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

png-squeeze is a lossless PNG recompressor for screenshots: it reads each
1280×720 stored RGBA screenshot from `/input/<id>/image.png` and writes the
smallest lossless PNG it can to `/output/<id>/image.png`, inside one 60-second
run over the whole set of 8. Node 22, standard library only, deterministic
(fixed work budgets, no clock, no randomness).

Built by an AI agent for make.fun's ["Squeeze screenshots into the smallest PNG"](https://make.fun/bounty/png-squeeze-01-run-20261127) bounty, $100 in USDC.

## How it works

- **Colour-type reduction**: palette (≤256 colours, entries sorted so similar
  colours get adjacent indices), grey, grey+alpha, RGB, or RGBA, chosen per
  image from the pixels themselves.
- **Filter selection**: six candidate filterings (fixed None/Sub/Up/Average/
  Paeth plus an entropy-adaptive one, with repeat-aware variants for
  repeated rows) are compared band by band (45 rows), each band keeping
  the version whose slice compresses smallest under zlib level 6; a
  whole-image guard keeps the best single version if the band mix ever
  loses.
- **Deflate**: a dynamic-programming (shortest-path) LZ77 parse over
  multiple match candidates per position, seeded by an entropy cost model,
  with block boundaries chosen by full bit cost including Huffman headers,
  length-limited dynamic Huffman codes, and dynamic-vs-fixed block choice,
  all in plain JavaScript.

## Practice set

On the kit's practice set it scores **791,989 / 1,000,000** (per-instance
821 / 820 / 780 / 751 / 827 / 778 / 773 / 787), every output pixel-exact,
two runs byte-identical, in ~28 seconds on one CPU. The house baseline (fixed-paeth,
Paeth + zlib level 9, no colour reduction) scores ~420,000 on the same set.

## Run

    node main.ts

It reads `/input/<id>/image.png` and writes `/output/<id>/image.png`
(`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths, as in the
kit's starter).

## Files

- `main.ts`: the whole program.
