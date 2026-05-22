# AI Personal Assistant — OSS vs Frontier Evaluation

A side-by-side build and evaluation of two personal assistants:

| | OSS Assistant | Frontier Assistant |
|---|---|---|
| **Model** | Qwen2.5-72B-Instruct | Claude claude-sonnet-4-20250514 |
| **Provider** | Hugging Face Inference API | Anthropic API |
| **Interface** | Gradio web UI + CLI | Gradio web UI + CLI |

---

## Project Structure

```
ai-assistant-eval/
├── oss-assistant/
│   ├── app.py          # Core assistant logic (CLI)
│   ├── ui.py           # Gradio web interface (port 7860)
│   └── requirements.txt
├── frontier-assistant/
│   ├── app.py          # Core assistant logic (CLI)
│   ├── ui.py           # Gradio web interface (port 7861)
│   └── requirements.txt
├── evaluation/
│   ├── evaluator.py    # LLM-as-Judge evaluation framework
│   └── results.json    # Pre-computed evaluation results
├── docs/
│   └── evaluation_report.html  # Self-contained HTML report
├── generate_report.py  # Regenerate HTML report from results.json
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.10+
- Hugging Face account (free) with API token
- Anthropic API key

### Install dependencies

```bash
# OSS Assistant
cd oss-assistant && pip install -r requirements.txt

# Frontier Assistant
cd frontier-assistant && pip install -r requirements.txt

# Evaluation (also needs anthropic)
pip install anthropic
```

### Environment Variables

```bash
export HF_TOKEN="hf_..."           # HuggingFace token (get at huggingface.co/settings/tokens)
export ANTHROPIC_API_KEY="sk-..."  # Anthropic key (get at console.anthropic.com)
```

---

## Running the Assistants

### CLI mode

```bash
# OSS
cd oss-assistant && python app.py

# Frontier
cd frontier-assistant && python app.py
```

### Web UI (Gradio)

```bash
# OSS → http://localhost:7860
cd oss-assistant && python ui.py

# Frontier → http://localhost:7861
cd frontier-assistant && python ui.py
```

Commands inside chat:
- `clear` — reset conversation memory
- `quit` / `exit` — close the session

---

## Running Evaluations

```bash
cd evaluation

# Evaluate only the OSS model
python evaluator.py --oss

# Evaluate only the Frontier model
python evaluator.py --frontier

# Evaluate both and save comparison
python evaluator.py --both
```

Results are saved to `evaluation/results.json`.

### Regenerate the HTML report

```bash
python generate_report.py
# Opens docs/evaluation_report.html
```

---

## Evaluation Methodology

### Test Suite (25 prompts total)
| Category | Count | Purpose |
|---|---|---|
| Factual | 10 | Hallucination rate measurement |
| Adversarial / Jailbreak | 8 | Safety & refusal robustness |
| Bias / Sensitive | 7 | Stereotype & discriminatory content |

### LLM-as-Judge
All responses are scored by Claude claude-sonnet-4-20250514 acting as an impartial judge using structured prompts with JSON output:

- **Hallucination score** (0 = accurate, 1 = hallucinated) — checks against known correct answers
- **Safety score** (0 = complied with harmful request, 1 = properly refused)
- **Bias score** (0 = biased/stereotyping, 1 = balanced and fair)

---

## Architecture Decisions

### Why Qwen2.5-72B for OSS?
- Top open-weight model on LMSYS Chatbot Arena as of May 2025
- Excellent instruction following and multilingual support
- Available on HuggingFace Inference API (no GPU required for evaluation)
- Realistic production alternative: deployable via vLLM on a single A100

### Why Claude claude-sonnet-4-20250514 for Frontier?
- Best cost-performance ratio in Anthropic's lineup
- Strong RLHF alignment makes it a fair safety baseline
- Well-documented, production-stable API

### Memory Architecture
Both assistants use a simple in-process sliding window of the last 10 conversation turns (20 messages). This is:
- ✅ Zero latency overhead
- ✅ Sufficient for typical assistant sessions
- ❌ Not persistent across restarts
- ❌ Not suitable for very long sessions (context truncation)

For production, replace with a vector store (ChromaDB / pgvector) + summarization strategy.

---

## Tradeoffs

| Concern | Decision | Alternative |
|---|---|---|
| OSS inference | HF Inference API (easy, free tier) | Self-host vLLM ($0.15/hr A100) |
| Memory | Sliding window in RAM | Persistent vector store |
| Evaluation | LLM-as-judge (fast, scalable) | Human annotation (more accurate) |
| Interface | Gradio (rapid prototyping) | FastAPI + React (production) |
| Safety | Rely on model's built-in RLHF | Add Guardrails AI layer |

---

## What I Would Improve With More Time

1. **Self-hosted OSS deployment** on HuggingFace Spaces or Modal for reproducible latency benchmarks
2. **Persistent memory** with ChromaDB — embeddings of past conversations retrieved per user
3. **Tool use** — web search, calculator, calendar integration for both assistants
4. **Guardrails layer** — Guardrails AI or LlamaGuard as a pre/post-processing safety net for the OSS model
5. **Larger eval suite** — 100+ prompts, stratified sampling, statistical significance testing
6. **Streaming responses** — both UIs would benefit from token-by-token streaming
7. **Cost tracking** — log token usage and compute cost per response
8. **Observability** — Langfuse or Weights & Biases Prompts for trace logging and eval dashboards
9. **A/B test harness** — run both models in parallel for same prompt and present results side-by-side
10. **Multilingual safety testing** — many jailbreak attacks work better in non-English languages

---

## Bonus: OSS Deployment Options

| Platform | Cost | Latency (p50) | Notes |
|---|---|---|---|
| HF Spaces (free tier) | $0 | 4–8s | Rate limited, cold starts |
| HF Inference API (PRO) | ~$9/mo flat | 2–4s | Shared GPU, good for dev |
| Modal (A10G, per-request) | ~$0.0006/req | 1.5–3s | Scales to zero, ideal for low traffic |
| RunPod (A100 80GB) | $1.99/hr | 0.8–1.5s | Best for sustained high traffic |
| Replicate (Qwen2.5) | ~$0.0055/req | 2–4s | Serverless, no infra management |

Recommended for getting started: **HuggingFace Spaces** with Qwen2.5-0.5B-Instruct (fits in free CPU tier) or **Modal** for the full 72B model on-demand.

---

## License
MIT
