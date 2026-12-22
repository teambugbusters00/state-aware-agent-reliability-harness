# State-aware Agent Reliability Harness

Independent proof of work inspired by public engineering observations from Kim.cc, not affiliated with the company or evaluated on its data.

## Research question
Can a typed tool guard and frozen-state replay prevent retries against invalid identifiers, incorrect historical ticket scores, and premature automated resolution?

Sources: [invalid repeated tool call](https://www.linkedin.com/posts/kaushikbarodiya_why-did-our-ai-just-retry-the-same-failed-activity-7465227790431350784-ZIos), [historical ticket replay](https://www.linkedin.com/posts/kaushikbarodiya_we-tested-our-ai-agent-against-500-real-customer-activity-7503301168098508800-or2S), [resolution over deflection](https://kim.cc/blog/ticket-deflection/).

The project combines concepts from AutoHF (validation and bounded recovery) and resource_limited_subprocess (controlled held-out evaluation). The failure fixtures are synthetic and the separate retail intent corpus is openly published hybrid synthetic text; neither contains Kim customer tickets. No live refunds, no external API calls or LLM fine-tuning.

## Engineering sources and implementation mapping

| Public source | Problem described | Implemented in this independent prototype |
|---|---|---|
| [Kaushik Barodiya: repeated failed tool calls](https://www.linkedin.com/posts/kaushikbarodiya_why-did-our-ai-just-retry-the-same-failed-activity-7465227790431350784-ZIos) | An order identifier was confused with a subscription identifier; the same failure was retried eleven times. | [harness.py](harness.py): typed identifier check returns `replan` with zero simulated calls; transient errors have a three-attempt ceiling; denied calls escalate. |
| [Kaushik Barodiya: historical ticket replay](https://www.linkedin.com/posts/kaushikbarodiya_we-tested-our-ai-agent-against-500-real-customer-activity-7503301168098508800-or2S) | Current order state may differ from the state at the time of a historical ticket, distorting evaluation. | [harness.py](harness.py): synthetic cases store both historical and current order/policy state; the guard recommends `replay_snapshot` on a mismatch. This is a decision-level simulator, not yet a full tool-execution snapshot store. |
| [Kim.cc: ticket deflection](https://kim.cc/blog/ticket-deflection/) | Resolution quality matters more than merely avoiding human support. | [harness.py](harness.py): missing/conflicting fields and denied requests trigger escalation; confidence does not override safety constraints. [train_intent.py](train_intent.py) separately measures retail intent routing, not successful resolution. |

The sources motivated this new prototype. The older AutoHF and resource-limited benchmark projects are relevant prior work, not claimed to have been derived from Kim's posts.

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
Raw predictions and guarded decisions are reported separately. ### Measured preliminary LLM run (22 December 2026)

| Model | Cases | Raw action accuracy | Guarded action accuracy |
|---|---:|---:|---:|
| [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | 12 | 2/12 (16.67%) | 10/12 (83.33%) |
| [SmolLM2-360M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF) | 12 | 0/12 (0.00%) | 10/12 (83.33%) |

Actual CPU inference using `local_llm_benchmark.py`: two cases per failure class, scenario seed 91, shuffle seed 92, model seed 37, temperature 0, two threads, 40-token generation limit. Qwen produced zero unparseable outputs; it selected replan too often, including in both normal cases. The guard corrected ten fault cases but did not override a normal-case decision. The accuracy improvement is a rule-based construction check on a tiny synthetic sample; it is neither a training result nor independent production evidence. SmolLM emitted an extra `facts` object and exceeded the 40-token cap in all 12 cases, so no complete parseable action was accepted. That 0% strict protocol score measures output validity as well as action selection, not general reasoning capability. The guard corrected ten fault cases without repairing either model's two normal-case outputs. Both models were rerun on the same CPU environment with identical case IDs and settings after an initial interruption. Raw responses, parsed decisions, expected actions and times are in [Qwen report](results/llm-qwen2.5-0.5b-q4.json) and [SmolLM report](results/llm-smollm2-360m-q4.json). Next: measure grammar-constrained decoding, a fail-closed invalid-output policy, independent scenario authorship and a full state/tool simulator.

### Separate retail intent classifier (22 December 2026)

| Metric | Result |
|---|---:|
| Raw rows / deduplicated texts | 44,884 / 43,913 |
| Training / held-out texts | 35,130 / 8,783 |
| Intent classes | 46 |
| TF-IDF + LinearSVC held-out accuracy | 99.704% |
| Macro-F1 | 99.709% |
| Majority baseline | 2.266% |

The results use the public Bitext dataset with exact normalized text deduplication and a stratified split. Template/paraphrase overlap may remain; this is not agent resolution accuracy. Intent-router values above are transcribed from the observed completed run log; its local detailed report was lost during cloud recycling. Reproduce with the included script and corpus to regenerate that report. The two LLM reports were regenerated and are preserved in this repository.

For GGUF inference after installing a compatible CPU build of `llama-cpp-python`, run:
```bash
python local_llm_benchmark.py --path /path/to/model.gguf --name qwen2.5-0.5b-q4 --per-class 2
python local_llm_benchmark.py --path /path/to/second-model.gguf --name smollm2-360m-q4 --per-class 2
```

## Résumé

[![View Résumé](https://img.shields.io/badge/View%20R%C3%A9sum%C3%A9-PDF-2563EB?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1miV0ZnqbwMaiN1FPqzCwEp2s_US2GP-A/view?usp=drivesdk)
