# TLS1: sliding context and a context-mixing back end

`compress-cm` / `decompress-cm` add an opt-in stream format, TLS1, for the same
Jolt model, with about 6% smaller output on the held-out slices. The weights
are unchanged and no retraining is needed. Existing streams and sizes are
unchanged: `compress-adaptive-fast` output is byte-identical before and after
this change. `decompress-auto` (and `decompress-parallel`, which falls back to
it) now also recognise TLS1 streams. They decode them one lane at a time
(`decompress-parallel`'s `--threads` does not apply), using about 220 MB of
model state and tables plus the input and output buffers.

TLS1 trades Jolt's small footprint for ratio: the network still runs from L2,
but the context-mixing stage adds hashed tables of about 200 MB per lane by
default (40 MiB with `--table-bits 18`), against TLI's 14 MB total.

## Results

Exact round trips on the held-out slices from `scripts/check.sh`. Local build:
Apple M6, Apple clang 21.0.0 (clang-2100.5.3.3). Not yet run on an M4. TLS1
sizes depend on the build, like TLI's. This build gives TLI sizes 3 bytes over /
2 bytes under the published reference, while the v1.0 release binary
(`isa-net-m4-macos-arm64`, sha256
`4a8c5899b4aafd74beec59db4bc855dd0f1d3e6a064f4f32984f92a52c136547` as downloaded, before
ad-hoc signing) reproduces the reference exactly on the same
machine: `compress-adaptive-fast` gives 169,645 / 180,600.

| enwik9 slice | `compress-adaptive-fast` | `compress-cm` | `compress-cm --views 2` | `compress-cm --table-bits 18` |
|---|---:|---:|---:|---:|
| [909M:+1MB] validation | 169,648 | **159,472** (−6.0%) | **158,788** (−6.4%) | 159,957 (−5.7%) |
| [959M:+1MB] test | 180,598 | **170,225** (−5.7%) | **169,481** (−6.2%) | 170,766 (−5.4%) |
| CPU time vs `main`'s TLI | 1× | about 1.3–1.5× | about 2.1–2.5× | about 1.3–1.5× |
| peak RSS | 14 MB | 205 MiB | 206 MiB | 40 MiB |

To reproduce a row:

```sh
dd if=enwik9 of=slice bs=1000000 skip=909 count=1
build/isa-net-m4 compress-cm slice slice.tls [--views 2] [--table-bits 18]
build/isa-net-m4 decompress-cm slice.tls slice.out && cmp slice slice.out
```

The relative gain is smaller on short inputs, where the context models have
little to learn from: about −4% at 100–250 KB (−4.0% to −4.4% on the first
100 KB and 250 KB of each slice).

CPU-time ratios were measured on a loaded machine and vary between runs.

Full enwik9 (`--lanes 6 --views 2`, same M6 build): **143,809,833 bytes**,
exact round trip, against 155,874,783 for Jolt on the LTCB table (−7.7%).
That took 1 h 58 min each way on 6 cores, with 2.5 GB peak RSS. An earlier
revision of this branch that allowed 2^26-slot tables gave 140,998,788 bytes
(about 2% smaller) at 19 GB peak RSS. That option is not part of this change.

Throughput is about 28 KB/s per lane on the M6 (one lane by default). Lanes run
in parallel at a small ratio cost: `--lanes 4` gives 160,201 bytes (+0.5%) on
the validation slice.

## How it works

1. **No reset every 1536 bytes.** TLI calls `model.reset()` at every block
   boundary, so the first bytes of each block are predicted with little
   context. TLS1 keeps the ring-buffer KV cache rolling, so once enough
   history exists every head sees its full span (up to 1536 bytes for the
   global head, less with `--window`). Jolt was trained on fresh windows, but
   it predicts better with the longer history.
2. **Bitwise context mixing on top of the network** (`native/cm.h`). The
   256-way network distribution is split into binary decisions (a 511-node
   sum tree). Each bit's network probability is mixed with:
   - hashed order-1 to order-6, word, sparse and word-pair context models,
     each with an adaptive counter and an indirect bit-history map,
   - an order-0 model,
   - two match models (minimum length 5 and 12).

   Four linear mixers, each with weight sets selected by a small context, and
   four SSE/APM stages follow. Then comes a binary arithmetic coder with 16-bit
   probabilities. This replaces TLI's fixed match-model mix.
3. **Optional second view** (`--views 2`): the same network run a second time
   with a 256-byte attention window. It feeds two more mixer inputs.

## Determinism

- Everything after the network's float bit probabilities is integer arithmetic
  with embedded squash/stretch tables (`native/cm_tables.h`). The checked-in
  tables are the reference; `scripts/gen_cm_tables.py` regenerates them
  byte-identically here (it uses Python's `math.exp`/`math.log`).
- TLS1's RoPE uses libm-free exp/sin/cos (`Transformer::exact_exp`,
  `exact_sincos`). Reassociation is disabled there, so `-ffast-math` can't fold
  the two-constant reduction. FMA contraction may still fuse steps, which is
  fixed for a given build. TLI keeps its existing libm path, so its streams are
  unchanged. Only the default shared-RoPE build has this path; other RoPE
  builds use libm in TLS1 too and get a different fingerprint.
- `tls_network_step`, `network_tree` and `cm::Predictor::probability()`, the
  float code between the network and the integer stage, are `noinline`.
  Encoder and decoder therefore share a single compiled copy.
- As with TLI, encoder and decoder must be the same build. The fingerprint
  combines the model hash, TLI's arithmetic tag (clang version, fast-math, exp
  mode), the RoPE build variant and a TLS revision constant, so those
  mismatches are refused up front.
  Other build differences, such as `-mcpu`, are caught by the CRC after
  decoding.

## Usage

```sh
build/isa-net-m4 compress-cm   in out.tls [--lanes N] [--threads T] [--window W] [--views 1|2] [--table-bits B]
build/isa-net-m4 decompress-cm out.tls restored [--threads T]   # or decompress-auto
make check-tls ENWIK9=path/to/enwik9                    # TLS1 round trips on the check.sh slices
```

- `--lanes N` (1–255) splits the input into N contiguous lanes, each with its
  own model and tables, processed in parallel. Each lane costs a little ratio.
  Inputs under 4 KiB per lane use one lane, and lanes are capped below 2 GiB,
  so larger inputs get more lanes automatically.
- `--threads T` processes at most T lanes at once (default 0 = one per core).
  It is always limited to what fits a 4 GiB table budget.
- `--window W` caps attention spans (default and maximum 1536).
- **Memory.** Each lane takes about 44 × 2^B bytes of context and match tables
  plus about 20 MB of fixed state.
  - By default B = ceil(log2 lane bytes) + 2, clamped to [18, 22]: at most
    about 200 MB of tables per lane (205 MiB peak RSS on a 1 MB input).
  - `--table-bits B` can range from 16 up to that default. B = 18 gives
    40 MiB.
- **Untrusted input.** The decoder checks every header field before
  allocating. It uses at most about 200 MB of tables per lane decoded at once:
  at most 4 GiB in total with `decompress-cm`, and about 220 MB with
  `decompress-auto`, which decodes one lane at a time. Output is
  bounded by an upper bound on the format's ratio, about 45,000 bytes per payload
  byte per lane: a crafted stream of a few KB can still claim hundreds of MB of
  output, and decoding it takes time in proportion before the CRC fails.

## Stream format

```
"TLS1" | u64 size | u32 crc32 | 16B fingerprint | u16 attention window |
u8 views | u8 table bits | u8 lanes | lanes x u64 payload bytes | payloads
```

All fields are little-endian. The header is 37 + 8 × lanes bytes.

## Also in this change

- `Transformer::set_attention_window` (default: full context) and
  `enable_exact_rope` (not called by existing modes). Neither changes existing
  modes.
- `make check-tls` / `scripts/check_tls.sh`: TLS1 round trips, with sizes
  printed for information. `make check` is unchanged.
