# Qwen4-35B-A3B (abliterated) at 200K context on free Kaggle T4×2

A single self-contained Jupyter notebook that runs **Qwen4-35B-A3B** — a 35B-parameter
mixture-of-experts model with ~3B active parameters — at a **204,800-token context** on
Kaggle's free **GPU T4 ×2** accelerator, and serves it as an OpenAI-compatible API.

```
decode   51.6 tok/s      (192-token generations, 204800 ctx)
prefill  182  tok/s
200K     verified: prompt_n = 200041 tokens, needle retrieved correctly
```

Everything below was measured on the free tier, not extrapolated. Total VRAM in use:
**12.6 + 12.0 GB of 15.4 GB per T4**.

---

## Why 200K context fits at all

The model is a hybrid MoE: only **10 of its 40 layers use full attention**, the other 30 are
linear-attention. So the KV cache grows on a quarter of the stack, and at f16 that is only
a few GB even at 200K — small enough to sit next to the weights.

The weights are the real problem: `UD-IQ4_XS` is **20.5 GB of core + an 11.5 GB
`per_layer_token_embd` n-gram table**, ~33 GB total, against ~30 GB of usable VRAM.

llama.cpp's `-ot` ("override tensor") flag solves it:

```bash
-ot per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU
```

The lookup table moves to host RAM (31 GB available). Core weights stay on the GPUs.

---

## Benchmark

All runs: `ctx = 204800`, `UD-IQ4_XS`, flash-attention on, `--parallel 1`,
`--load-mode none`, PLE table on CPU. Decode measured over a 192-token generation after
two warm-up passes (the first pass is where buffer allocation costs ~2 min — measuring
without it gives absurd numbers like `0.11 tok/s`).

| Config | decode | prefill |
|---|---|---|
| **f16 KV, no MTP, `-b 1024 -ub 256`** | **51.6 tok/s** | **182 tok/s** |
| f16 KV, MTP depth 2, `-b 2048 -ub 256` | 42.4 tok/s | 137 tok/s |
| f16 KV, no MTP, `-b 2048 -ub 512` | 35.7 tok/s | 97 tok/s |
| q8_0 KV, MTP depth 2 | 16.8 tok/s | 121 tok/s |
| f16 KV, MTP depth 2, `-b 2048 -ub 512` | OOM | — |

### The three findings worth keeping

**1. MTP speculative decoding loses at 200K.** The MTP draft head needs ~1.1 GB of extra
compute buffers. On a 15.4 GB T4 that only leaves room for small batches, and the net result
is 22% *slower* than plain decode. It wins below ~32K context; at 200K it is a regression.
Most "fast Qwen4" recipes assume short context — they are not applicable here.

**2. `-b` is the real bottleneck, not quantization.** Going from `-b 512` to `-b 1024` was
worth **+45% decode** — a bigger lever than KV quantization, MTP, or batch-of-expert tuning.

**3. The CUDA 13.x llama.cpp build does not work on Kaggle T4s.** With driver 580 it aborts:

```
CUDA error: the provided PTX was compiled with an unsupported toolchain
```

Use the **CUDA 12.8** build. And it needs **both** release tarballs: the
`cudart-llama-*-bin-ubuntu-cuda-12.8-x64.tar.gz` extracts into a *sibling* directory, and
llama.cpp only looks for `libcudart.so.12` next to the binary. Miss it and
`llama-server --list-devices` prints `(none)` with no error explaining why.

### Long-context proof

Not a claim — the notebook runs it (cell 5):

```
prompt_n   = 200041 tokens
prefill    = 471.1 tok/s
decode     = 21.8 tok/s
wall       = 7.1 min
answer     = '7413'        # needle placed 180K tokens back
```

---

## Requirements

Kaggle notebook, **Accelerator: GPU T4 ×2**, **Internet: on**. No dataset, no token, no
paid tier. Free GPU quota is 30 h/week with a 12 h session cap; the notebook serves for
11.5 h and then exits so the run is marked `COMPLETE`.

Disk: `/kaggle/temp` **does not exist** on the current image even though many notebooks
assume it. `/kaggle/working` is only 20 GB — too small for 33 GB of weights. The notebook
stores weights in `/tmp` (2.7 TB free) and only artifacts in `/kaggle/working`.

---

## Usage

1. Import `qwen4_200k_t4x2.ipynb` into Kaggle, pick **GPU T4 ×2** + **Internet on**.
2. **Run All.** Cells: environment → toolchain → weights → speed race → 200K proof →
   public endpoint → heartbeat.
3. Read the banner (or `/kaggle/working/endpoint.txt`) for the base URL and API key.
   Both are generated per run.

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

Timings: weights download ~10 min on first run (cached afterwards, cell 3 prints
`cached`), toolchain ~1 min, and the race is either ~12 min (`RACE_ALL = True`,
4 configs) or ~2 min (`False`, winning config only).

### Knobs (cell 1)

| Knob | Default | Notes |
|---|---|---|
| `CTX` | `204800` | 200K. Each full-attention layer's f16 KV is ~0.24 GB |
| `RACE_ALL` | `True` | `False` skips the race and loads the winner directly |
| `USE_MTP` | `False` | keep `False` at 200K — see finding 1 |
| `BATCH` / `UBATCH` | `1024` / `256` | biggest single lever — see finding 2 |
| `KV_TYPE` | `"f16"` | `q8_0`/`q4_0` shrink KV but cost attention throughput |
| `USE_VISION` | `False` | `True` adds image input for ~0.9 GB VRAM |
| `USE_TUNNEL` | `True` | `False` = localhost only |
| `LLAMA_TAG` | `b12977` | nightly that understands `qwen4_moe` |

### Stopping

Cell 9 kills the server and the tunnel and frees the GPUs:

```python
subprocess.run(["pkill", "-x", "llama-server"])        # never -f: it self-matches
subprocess.run(["pkill", "-f", "cloudflared tunnel"])
```

---

## Model and licence notes

Weights: [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF),
a tensor-transplanted abliteration of `unsloth/Qwen4-35B-A3B-GGUF` (base `Qwen/Qwen4-35B-A3B`,
Apache 2.0). Only 78 residual-stream write projections in layers L8–L33 are modified; the MTP
head and the 20.5B PLE shard are untouched, which is why the unsloth MTP draft works with it.
"Abliterated" means refusal behaviour is reduced — that is a property of the weights, not an
endorsement; outputs are your responsibility. Any GGUF tier of the same repo works by changing
`QUANT_DIR` (the 11.5 GB PLE shard is shared and byte-identical across tiers).

The Cloudflare Quick Tunnel cell gives an **unauthenticated public URL** to a box holding your
Kaggle credentials. Kill the bridge/tunnel cells when you are done with them.

No credentials are stored in this repository.
