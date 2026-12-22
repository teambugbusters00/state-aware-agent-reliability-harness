# State-aware Agent Reliability Harness

Independent proof of work inspired by public engineering observations from Kim.cc, not affiliated with the company or evaluated on its data.

## Research question
Can a typed tool guard and frozen-state replay prevent retries against invalid identifiers, incorrect historical ticket scores, and premature automated resolution?

Sources: [invalid repeated tool call](https://www.linkedin.com/posts/kaushikbarodiya_why-did-our-ai-just-retry-the-same-failed-activity-7465227790431350784-ZIos), [historical ticket replay](https://www.linkedin.com/posts/kaushikbarodiya_we-tested-our-ai-agent-against-500-real-customer-activity-7503301168098508800-or2S), [resolution over deflection](https://kim.cc/blog/ticket-deflection/).

The project combines concepts from AutoHF (validation and bounded recovery) and resource_limited_subprocess (controlled held-out evaluation). All data here is generated; no real customer data, no live refunds, no external API calls, no LLM fine-tuning.

## Reproduce
```bash
pip install -r requirements.txt
python harness.py
python -m unittest -v
```

## First actual run
1200 synthetic cases, 24 merchant groups, training 900 / held-out test 300 (6 completely held-out merchant groups). Random forest using observable tool traces and state features, no merchant ID or ground-truth label as input.

| Metric | Result |
|---|---:|
| Failure taxonomy classifier accuracy | 93.67% |
| Classifier macro-F1 | 93.95% |
| Naive baseline action accuracy | 45.67% |
| Rule-based safety guard action accuracy | 100% |
| Baseline / guard invalid or denied calls (simulated) | 880 / 0 |
| Baseline / guard wrong-state resolutions (simulated) | 42 / 0 |
| Baseline / guard ambiguous auto-resolutions | 29 / 0 |
| Unit tests | 4 passed |

The guard's perfect score is a **construction check**: the synthetic labels and guard use shared explicit rules. It is not independent evidence of production performance. Classifier results reflect separability of synthetic traces; the classifier is a diagnostic model, not an autonomous authority to act. The naive comparator is intentionally weak, not Kim's actual agent. No customer support accuracy, latency or cost claim follows from these results.

## Next
Make the benchmark harder with multi-turn ambiguous tickets, overlapping faults, noisy or missing observations and independent test authorship. Add an LLM tool-call runner against frozen fixtures and compare against the deterministic guard; record actual model inference costs and failures.

## Public retail intent data
The complete Bitext retail corpus (44,884 rows, 46 intents, CDLA-Sharing 1.0) is attributed in `data/SOURCES.md`. Train the independent intent router with `python train_intent.py data/bitext-retail.csv.gz`. This is a conventional ML baseline and not an LLM fine-tune.

## Two-model LLM evaluation
`llm_benchmark.py` supports running the identical scenario fixtures against two OpenAI-compatible model endpoints, such as local Qwen and SmolLM. Run once per model:
```bash
python llm_benchmark.py --endpoint http://127.0.0.1:8080/v1 --model qwen --per-class 4
```
Raw predictions and guarded decisions are reported separately. The LLM experiment is not yet measured; the first verified numeric results above are conventional ML and deterministic simulation only.
