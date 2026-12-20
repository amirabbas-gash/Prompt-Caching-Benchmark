# Prompt Caching Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amirabbas-gash/Prompt-Caching-Benchmark/blob/main/notebook.ipynb)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![vLLM](https://img.shields.io/badge/vLLM-0.12.0-green)
![GPU](https://img.shields.io/badge/GPU-Tesla%20T4-76B900)

An empirical benchmark investigating how prompt structure affects LLM inference latency through Automatic Prefix Caching (APC) in vLLM.

## Key Results

Reordering static and dynamic prompt components reduced mean Time to First Token (TTFT) by **75.6%** in the recorded experiment.

| Metric | Dynamic First | Static First | Reduction |
|---|---:|---:|---:|
| Mean TTFT | 164.04 ms | 40.09 ms | 75.6% |
| P50 TTFT | 160.17 ms | 36.83 ms | 77.0% |
| P95 TTFT | 196.17 ms | 52.50 ms | 73.2% |
| Mean E2E | 1587.96 ms | 1385.99 ms | 12.7% |
| Cache Hit Ratio | 0% | 98.05% | — |
| Mean Cached Tokens | 0 | 2800 | — |
| Mean Input Tokens | 2855.77 | 2855.77 | — |
| Mean Output Tokens | 64 | 64 | — |

**Static First achieved lower TTFT in all 30 request pairs.**

## Motivation

Production LLM applications frequently combine reusable instructions
with dynamic information such as user IDs, timestamps, retrieved
documents, and conversation history.

The position of these components determines how much previous
computation can be reused through prefix caching.

This experiment investigates a simple question.

> How much can inference latency improve simply by rearranging
> prompt components?

## How Prefix Caching Works

During the prefill phase, a Transformer computes Key and Value
representations for input tokens.

Automatic Prefix Caching allows vLLM to reuse previously computed
KV cache blocks when incoming requests share an identical token prefix.

Placing dynamic content early in the prompt can prevent reuse of
the subsequent static content.

## Experiment Design

### Dynamic First

```python
prompt = f"{uuid}\n{static_prompt}\n{question}"
```

The unique identifier appears before the shared instructions,
limiting prefix reuse.

### Static First

```python
prompt = f"{static_prompt}\n{uuid}\n{question}"
```

The shared instructions appear first, allowing previously computed
KV cache blocks to be reused.

### Configuration

| Parameter | Value |
|---|---|
| Model | Qwen2.5-0.5B-Instruct |
| Inference Engine | vLLM 0.12.0 |
| GPU | NVIDIA Tesla T4 |
| Environment | Google Colab |
| Precision | FP16 |
| Prefix Caching | Enabled |
| KV Cache Block Size | 16 tokens |
| Temperature | 0 |
| Max Output Tokens | 64 |
| Concurrency | 1 |
| Warm-up Requests | 4 |
| Measured Requests | 60 |

Each request pair uses the same UUID, static instructions, and
question. A new UUID is generated for every pair.

Requests alternate between Dynamic First and Static First.

## Metrics

- **TTFT (Time to First Token)** — Client-side latency until the
  first non-whitespace response content arrives.
- **E2E (End-to-End Latency)** — Time from request submission
  until the streaming completion event.
- **P50 / P95** — Median and 95th percentile latency.
- **Cache Hit Ratio** — Percentage of input tokens served from
  the prefix cache.

$$
\text{Cache Hit Ratio} =
\frac{\sum \text{Cached Tokens}}{\sum \text{Input Tokens}}
\times 100
$$

Cache statistics are collected from streaming usage metadata
and vLLM Prometheus metrics when available.

## Reproduce the Experiment

1. Open the notebook using the Colab badge above.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all**.
4. Review the benchmark table and generated visualizations.

The notebook automatically installs dependencies in an isolated
environment, starts a local vLLM server, performs warm-up requests,
and executes the benchmark.

No external LLM API key is required.

### Control Experiment

To repeat the experiment with prefix caching disabled, change
the following configuration and rerun the notebook.

```python
CACHE_ON = False
```

## Engineering Takeaways

- Place reusable instructions before request-specific information
  when application semantics allow.
- Keep shared prompt prefixes consistent across requests.
- Measure cache utilization alongside latency.
- Evaluate TTFT independently from end-to-end latency.
- Validate prompt optimizations against output quality.

Prefix caching primarily reduces prefill computation. This helps
explain why the observed TTFT improvement was considerably larger
than the end-to-end latency improvement.

## Limitations

The reported results come from a single GPU, a synthetic prompt,
and 30 request pairs with a fixed execution order.

The recorded benchmark uses prefix caching enabled. A cache-disabled
control run would help isolate its contribution to the observed
latency difference.

Results may vary across models, hardware, workloads, and serving
configurations.

## Future Work

- [ ] Compare cache-enabled and cache-disabled configurations
- [ ] Evaluate different prompt lengths
- [ ] Benchmark concurrent requests
- [ ] Measure GPU memory utilization
- [ ] Evaluate realistic RAG and agent workloads
- [ ] Compare different model sizes

## References

- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [vLLM Documentation](https://docs.vllm.ai/)

## Author

**Amirabbas Gashtil**

[GitHub](https://github.com/amirabbas-gash) · [LinkedIn](https://www.linkedin.com/in/amirabbas-gashtil)
