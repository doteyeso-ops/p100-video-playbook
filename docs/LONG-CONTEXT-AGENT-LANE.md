# Long-context agent lane (P100)

## Measured: RAM cannot substitute for VRAM

| mechanism | decode | vs baseline |
|---|---|---|
| KV in VRAM (normal) | **87.3 t/s** | — |
| KV in system RAM (`-nkvo`) | **3.8 t/s** | **23x slower** |
| layers in RAM (`-ngl` partial) | 9.62 t/s | 7.3x slower |

PCIe Gen3 x8 (~8 GB/s) against HBM2 (732 GB/s) is a ~90x gap. There is no
configuration that makes host RAM behave like VRAM. 64K context *does* work with
`-nkvo`, but at 3.8 t/s it is unusable for agents.

## What actually gives longer context: a smaller model in VRAM

Measured on Qwen3-VL-8B-Instruct UD-Q4_K_XL (4.8 GB):

| context | KV | VRAM | decode |
|---|---|---|---|
| 32K | f16 | 9,645 MiB | 71.5 t/s |
| 64K | f16 | 14,285 MiB | 71.4 t/s |
| **128K** | **q8_0** | **15,001 MiB** | **66.5 t/s** |

128K context at 66.5 t/s beats 32K at 87 t/s for agent work: an agent that can hold
a whole codebase outperforms a faster one that forgets the middle. q8_0 KV halves
the cache and is what makes 128K fit.

## Lanes (switchable, not concurrent)

Both want 15-16 GB, so only one runs at a time.

| service | model | context | speed | use |
|---|---|---|---|---|
| `p100-coder-abl` | Qwen3-30B-A3B abliterated | 32K | 87 t/s | coding, tool use (default at boot) |
| `p100-agent-long` | Qwen3-VL-8B | **128K** | 66 t/s | long-context repo/agent work |

```bash
sudo -S -p '' systemctl stop p100-coder-abl
sudo -S -p '' systemctl start p100-agent-long     # :8119
```

Only `p100-coder-abl` is enabled at boot. Enabling both would collide on VRAM.

## Model survey (2026-12-10) — what fits 16 GB with real context

| model | Q4 size | max ctx (measured) | KV | VRAM | decode | agentic |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B abliterated | 12.4 GB | 32K | f16 | 16,137 MiB | **87.3 t/s** | general |
| Qwen3-VL-8B | 4.8 GB | **128K** | q8_0 | 15,001 MiB | 66.5 t/s | general + vision |
| **Hermes-4-14B** | **9.0 GB** | **128K** | **q4_0** | **14,485 MiB** | **44.8 t/s** | **tool-use trained** |

Hermes-4-14B also verified to emit real `tool_calls` (returned
`get_weather({"city":"Dallas"})` against a supplied schema) rather than describing
the call in prose — which is the failure mode that quietly breaks agent loops.

q4_0 KV is what makes 128K fit on a 14B. f16 failed at 128K even on the 8B.

Rejected for this card: Hermes-4-70B and Hermes-4.3-36B (40 GB+, no quant fits),
DeepHermes-3-Mistral-24B and Devstral (24B, no room left for context), GLM-4-9B
(no standard K-quants in the repos found). `NousResearch/Hermes-4-14B-GGUF` is
gated (401); bartowski's mirror is the usable copy.

## Lanes

| service | port | model | ctx | speed |
|---|---|---|---|---|
| `p100-coder-abl` (boot default) | 8118 | Qwen3-30B-A3B | 32K | 87 t/s |
| `p100-agent-long` | 8119 | Qwen3-VL-8B | 128K | 66 t/s |
| `p100-hermes4` | 8126 | Hermes-4-14B | 128K | 45 t/s |

All three want 13-16 GB, so exactly one runs at a time. Only `p100-coder-abl` is
enabled at boot; enabling more than one will collide on VRAM.
