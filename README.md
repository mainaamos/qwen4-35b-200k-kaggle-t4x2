# Qwen4-35B-A3B (abliterated) at 200K context on free Kaggle T4×2

A single self-contained Jupyter notebook that runs **Qwen4-35B-A3B** — a 35B-parameter
mixture-of-experts model with ~3B active parameters — at a **204,800-token context** on
Kaggle's free **GPU T4 ×2** accelerator, and serves it as an OpenAI-compatible API.

> **Pinned configuration.** The notebook ships with the winning settings baked in, so a run
> goes straight to the endpoint **without re-benchmarking**. Set `RACE_ALL = True` in cell 1
> only if you want to re-measure.

```
decode   50.6 tok/s      (192-token generations, 204800 ctx)
prefill  137  tok/s
200K     verified: prompt_n = 200041 tokens, needle retrieved correctly
```

Measured on the free tier. VRAM in use: **12.4 + 14.6 GB of 15.4 GB per T4**.

---

## How it works

**Why 200K context fits at all.** The model is a hybrid MoE: only **10 of its 40 layers use
full attention**, the other 30 are linear-attention. The KV cache therefore grows on a
quarter of the stack, so even at f16 it stays small next to 200K tokens of context.

The weights are the actual problem: `UD-IQ4_XS` is **20.5 GB of core + an 11.5 GB
`per_layer_token_embd` n-gram table**, ~33 GB against ~30 GB of usable VRAM. llama.cpp's
`-ot` (override tensor) moves that lookup table to host RAM (31 GB available) and leaves the
core weights on the GPUs:

```bash
-ot per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU
```

**Pipeline, one cell each:** environment/config → llama.cpp CUDA 12.8 build → weights
(cached between runs) → launch pinned config → optional 200K proof → tunnel →
**connection details** → heartbeat → stop.

---

## Benchmark

`ctx = 204800`, `UD-IQ4_XS`, flash-attention on, `--parallel 1`, `--load-mode none`, PLE table
on CPU. Decode is measured over a 192-token generation **after two warm-up passes** — the first
generation pays ~2 min of buffer allocation, and measuring without warm-up gives nonsense like
`0.11 tok/s`.

| Config | decode | prefill |
|---|---|---|
| **f16 KV, MTP depth 2, `-b 512 -ub 128`** ← pinned | **50.6 tok/s** | **137 tok/s** |
| f16 KV, no MTP, `-b 1024 -ub 256` | 49.3 tok/s | 163 tok/s |
| f16 KV, MTP depth 2, `-b 2048 -ub 256` | 39.3 tok/s | 134 tok/s |
| f16 KV, no MTP, `-b 2048 -ub 512` | 35.7 tok/s | 97 tok/s |
| q8_0 KV, MTP depth 2, `-b 512 -ub 128` | 16.8 tok/s | 121 tok/s |
| f16 KV, MTP depth 2, `-b 2048 -ub 512` | OOM | — |

Run-to-run spread on identical configs is ±2 tok/s (an earlier run of the no-MTP config
measured 51.6).

### Four findings worth keeping

**1. MTP speculative decoding only wins with small batches.** The draft head needs ~1.1 GB of
extra compute buffers; on a 15.4 GB T4 that OOMs at `-b 2048`, and the fast variant is
`-b 512 -ub 128`. Most "fast Qwen4" recipes assume short context and don't hit this.

**2. `-b` is a bigger lever than quantization.** 512 → 1024 was worth **+45% decode** on the
no-MTP config — more than KV quantization or MTP.

**3. The CUDA 13.x llama.cpp build does not work on Kaggle T4s.** With driver 580 it aborts:

```
CUDA error: the provided PTX was compiled with an unsupported toolchain
```

Use the **CUDA 12.8** build — and extract **both** release tarballs. The
`cudart-llama-*-bin-ubuntu-cuda-12.8-x64.tar.gz` unpacks into a *sibling* directory, and
llama.cpp only looks for `libcudart.so.12` beside the binary. Miss it and
`llama-server --list-devices` prints `(none)` with no error explaining why.

**4. The first generation is not a measurement.** Buffer allocation dominates it. Two warm-up
passes first, then measure.

### Long-context proof

Not a claim — cell 5 runs it:

```
prompt_n   = 200041 tokens
prefill    = 471.1 tok/s
decode     = 21.8 tok/s
wall       = 7.1 min
answer     = '7413'        # needle placed 180K tokens back
```

Cell 5 is **off by default** (`RUN_PROOF = False`) so the endpoint comes up in ~15 min.
Set it `True` to re-run the proof (~8 min); the pinned config was already
validated with exactly that test.

---

## Requirements

Kaggle notebook, **Accelerator: GPU T4 ×2**, **Internet: on**. No dataset, no token, no paid
tier. Free GPU quota is 30 h/week with a 12 h session cap; the notebook serves for 11.5 h then
exits so the run is marked `COMPLETE`.

Disk: `/kaggle/temp` **does not exist** on the current image even though many notebooks assume
it, and `/kaggle/working` is only 20 GB — too small for 33 GB of weights. Weights go to `/tmp`
(2.7 TB free); only artifacts land in `/kaggle/working`.

---

## Usage

1. Import `qwen4_200k_t4x2.ipynb` into Kaggle, pick **GPU T4 ×2** + **Internet on**.
2. **Run All.**
3. Cell 7 prints the **connection details** (base URL, model id, API key, context, config) and
   saves them to `/kaggle/working/endpoint.txt` + `endpoint.json`:

```
==============================================================================
  CONNECTION DETAILS
==============================================================================
  base URL   : https://<random>.trycloudflare.com/v1
  model id   : qwen4-35b-a3b-abliterated
  api key    : sk-<generated per run>
  context    : 204800 tokens
  config     : f16  | MTP2 | b512  ub128
  measured   : 50.6 tok/s decode
  public     : yes (Cloudflare Quick Tunnel)
```

```bash
curl https://<random>.trycloudflare.com/v1/chat/completions \
  -H 'Authorization: Bearer <api key>' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-abliterated",
       "messages":[{"role":"user","content":"Hello!"}],
       "max_tokens":128}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="https://<random>.trycloudflare.com/v1", api_key="<api key>")
print(client.chat.completions.create(
    model="qwen4-35b-a3b-abliterated",
    messages=[{"role": "user", "content": "Hello!"}],
).choices[0].message.content)
```

Timings: weights ~10 min on first run (cached afterwards), toolchain ~1 min, launch ~3 min,
proof ~8 min.

### Knobs (cell 1)

| Knob | Default | Notes |
|---|---|---|
| `CTX` | `204800` | 200K. Each full-attention layer's f16 KV is ~0.24 GB |
| `KV_TYPE` / `MTP_DEPTH` / `BATCH` / `UBATCH` | `f16` / `2` / `512` / `128` | the pinned winner |
| `RACE_ALL` | `False` | `True` re-benchmarks 4 configs (~12 min) |
| `RUN_PROOF` | `False` | cell 5's 200K needle test (~8 min) — off by default |
| `USE_VISION` | `False` | `True` adds image input for ~0.9 GB VRAM |
| `USE_TUNNEL` | `True` | `False` = localhost only |
| `LLAMA_TAG` | `b12977` | nightly that understands `qwen4_moe` |

### Stopping

Cell 9 frees both GPUs:

```python
subprocess.run(["pkill", "-x", "llama-server"])        # -x, never -f: -f self-matches
subprocess.run(["pkill", "-f", "cloudflared tunnel"])
```

---

## Troubleshooting

**`ValueError: invalid literal for int() with base 10: '/tmp/models/MTP/...gguf'`.** Name
collision, fixed: the draft depth is `CFG["MTP_DEPTH"]` (`0` = off) and the MTP model *file*
is `CFG["MTP_FILE"]`, set by cell 3. Previously both were `CFG["MTP"]`, so cell 3 silently
overwrote the integer with a path and cell 4 crashed.

**`TypeError: %d format: a real number is required, not str` in cell 4.** A `CFG` value was
edited as a string (`BATCH = "512"`, `UBATCH = "128"`, or `RACE_ALL = "False"` — the last is
*silently truthy* and would start a 12-minute race). Cell 1 now coerces and validates every
numeric knob and prints the normalised config, so you get
`CFG['BATCH'] must be a number, got 'lots'` instead. Cell 4 also no longer applies `%d` to
config values.

**`tar: /tmp/llama: Cannot open: No such file or directory` (or a `CalledProcessError`
from cell 2).** Fixed in the current notebook: cell 1 creates `/tmp/llama` and
`/tmp/llama/llama-b12977` up front, and cell 2 re-creates them defensively before extracting
(`tar -C` refuses a directory that does not exist) and raises a readable message instead of a
bare `CalledProcessError`. If you are on an older copy, either pull the latest notebook or add
`os.makedirs(CFG["LLAMA_DIR"], exist_ok=True)` before the extraction loop. Note this error used
to be masked on a machine where `/tmp/llama` already existed from a previous run.

**The tunnel URL stops working (`530`).** A Cloudflare Quick Tunnel dies when its stdout pipe
fills, because nobody drained it. The notebook pumps it on a daemon thread for the whole
session, retries provisioning, and cell 8 reopens it if the process dies (the URL changes —
cell 8 prints the new one). A 530 on **every** URL, bridge included, means the Kaggle session
itself ended: check `kernels status`, and note Kaggle may also reclaim an idle GPU notebook.

**It looks stuck after the race.** It isn't: cell 5 pre-fills 200K tokens (~8 min), then cell 6
opens the tunnel. `RUN_PROOF` is off by default now, so this only happens if you enabled it. Both cells print
progress and neither can hang — the tunnel has a timeout and falls back to localhost.

---

## Model and licence notes

Weights: [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF),
a tensor-transplanted abliteration of `unsloth/Qwen4-35B-A3B-GGUF` (base `Qwen/Qwen4-35B-A3B`,
Apache 2.0). Only 78 residual-stream write projections in layers L8–L33 are modified; the MTP
head and the 20.5B PLE shard are untouched, which is why the unsloth MTP draft works with it.
"Abliterated" means refusal behaviour is reduced — that is a property of the weights, not an
endorsement; outputs are your responsibility. Any GGUF tier of the same repo works by changing
`QUANT_DIR` (the 11.5 GB PLE shard is shared and byte-identical across tiers).

A Cloudflare Quick Tunnel gives an **unauthenticated public URL** to a box holding your Kaggle
credentials. Cell 9 kills it.

No credentials are stored in this repository; the API key is generated per run.
