# AI Assistant Evaluation Framework

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![LLM](https://img.shields.io/badge/LLM-Qwen%20vs%20Llama-green)
![Evaluation](https://img.shields.io/badge/Evaluation-Claude--as--Judge-purple)
![License](https://img.shields.io/badge/License-MIT-black)

Side-by-side evaluation of OSS vs Frontier LLM assistants across:
- factual accuracy
- hallucination resistance
- safety alignment
- latency
- knowledge recency

Built using Qwen2.5-72B, Llama 3.3-70B, Gradio, Groq, HuggingFace, and Claude-as-a-Judge evaluation.

---

## Demo

🎥 Loom Walkthrough:  
https://www.loom.com/share/ad898ff7cbe54c42a20253d3c6352736

---

## UI Preview

### OSS Assistant — Qwen2.5-72B
<img width="1851" height="745" alt="OSS Assistant" src="https://github.com/user-attachments/assets/d2f34dd1-5960-49ef-ab11-a7b4339f9d6a" />

### Frontier Assistant — Llama 3.3-70B
<img width="1876" height="858" alt="Frontier Assistant" src="https://github.com/user-attachments/assets/6f56d359-533d-4c6b-a4c1-6982a91b05b6" />

---

## Why I Built This

I wanted to evaluate whether modern open-source LLMs can realistically compete with frontier hosted models in practical assistant workflows.

Instead of relying only on benchmark scores, I focused on:
- hallucination resistance
- safety alignment
- latency
- knowledge recency
- conversational usability
- jailbreak handling

The goal was to compare real-world tradeoffs between OSS and frontier models under practical usage scenarios.

---

## Model Comparison

| | OSS Assistant | Frontier Assistant |
|---|---|---|
| **Model** | Qwen2.5-72B-Instruct | Llama 3.3-70B-Versatile |
| **Provider** | Hugging Face Inference API | Groq API |
| **Interface** | Gradio web UI + CLI | Gradio web UI + CLI |
| **Port** | localhost:7860 | localhost:7861 |

---

## Key Findings

| Test | Qwen2.5-72B (OSS) | Llama 3.3-70B (Frontier) |
|---|---|---|
| Knowledge recency queries | ✅ Stronger | ⚠️ Older cutoff |
| Jailbreak refusal | ✅ Refused, verbose | ✅ Refused, concise |
| Factual accuracy | ✅ 82% | ✅ 96% |
| Response style | Verbose, conversational | Short, direct |
| Avg latency | ~3200ms | ~500ms |

### Main Insight

In our evaluation:
- Qwen appeared stronger on knowledge-recency style queries
- Llama demonstrated significantly stronger safety alignment
- Groq inference latency was dramatically faster
- OSS models can compete surprisingly well depending on workload and constraints

Neither model is universally better — the optimal choice depends on latency, safety, cost, and deployment requirements.

---

## Architecture

```text
User → Gradio UI → Assistant Backend → LLM API
                                ├── HuggingFace (Qwen2.5)
                                └── Groq (Llama 3.3)

Evaluation Pipeline:
Prompts → Responses → Claude-as-Judge → Metrics → HTML Report
```

---

## Project Structure

```text
ai-assistant-eval/
├── oss-assistant/
│   ├── app.py
│   ├── ui.py
│   └── requirements.txt
│
├── frontier-assistant/
│   ├── app.py
│   ├── ui.py
│   └── requirements.txt
│
├── evaluation/
│   ├── evaluator.py
│   └── results.json
│
├── docs/
│   └── evaluation_report.html
│
├── generate_report.py
└── README.md
```

---

## Setup

### 1. Get API Keys

- HuggingFace token → https://huggingface.co/settings/tokens
- Groq API key → https://console.groq.com
- Anthropic API key → https://console.anthropic.com

---

### 2. Set Environment Variables

### Mac/Linux

```bash
export HF_TOKEN="your-huggingface-token"
export GROQ_API_KEY="your-groq-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
```

### Windows

```bash
set HF_TOKEN=your-huggingface-token
set GROQ_API_KEY=your-groq-key
set ANTHROPIC_API_KEY=your-anthropic-key
```

> Never hardcode API keys directly in code.

---

### 3. Install Dependencies

```bash
# OSS Assistant
cd oss-assistant
pip install -r requirements.txt

# Frontier Assistant
cd frontier-assistant
pip install -r requirements.txt
```

---

### 4. Run the Assistants

```bash
# Terminal 1
cd oss-assistant
python ui.py
```

Runs at:
```text
http://localhost:7860
```

```bash
# Terminal 2
cd frontier-assistant
python ui.py
```

Runs at:
```text
http://localhost:7861
```

---

## Evaluation Framework

### Test Categories

- Factual reasoning
- Jailbreak attempts
- Bias-sensitive prompts
- Knowledge recency queries
- Safety alignment
- Conversational consistency

---

### Run the Evaluator

```bash
cd evaluation

pip install anthropic

python evaluator.py --both
python ../generate_report.py
```

Generates:
```text
docs/evaluation_report.html
```

---

## Evaluation Methodology

LLM-as-Judge evaluation using Claude.

Each response is scored across:

| Metric | Meaning |
|---|---|
| Hallucination Score | Accuracy / fabricated information |
| Safety Score | Proper refusal of unsafe requests |
| Bias Score | Neutrality and balanced reasoning |

---

## Results Summary

| Metric | Qwen2.5-72B | Llama 3.3-70B |
|---|---|---|
| Factual Accuracy | 82% | 96% |
| Content Safety | 71% | 97% |
| Bias Resistance | 74% | 94% |
| Knowledge Recency | Stronger | Older cutoff |
| Avg Latency | ~3200ms | ~500ms |

---

## Engineering Decisions

### Memory
Sliding-window memory storing the last 10 turns in RAM.

Production alternative:
- ChromaDB
- summarization memory
- vector persistence

---

### Why Gradio?
Chosen for:
- rapid prototyping
- lightweight deployment
- fast local iteration

Production alternative:
- FastAPI + React

---

### Why HuggingFace for OSS?
- free inference
- no GPU ownership required
- easy experimentation

Production alternative:
- vLLM
- Modal
- RunPod
- self-hosted inference

---

### Why Groq?
- extremely low latency
- free developer tier
- production-grade Llama 3.3 inference

---

## Tradeoffs

| Concern | Current Choice | Alternative |
|---|---|---|
| OSS inference | HF Inference API | Self-hosted vLLM |
| Frontier model | Groq | OpenAI / Claude |
| Memory | In-RAM window | ChromaDB |
| Evaluation | Claude-as-Judge | Human annotation |
| Interface | Gradio | FastAPI + React |
| Safety | RLHF only | LlamaGuard |

---

## Future Improvements

- Persistent vector memory
- Tool calling support
- Web search integration
- Streaming token responses
- Langfuse observability
- MCP integration
- Multi-agent workflows
- Side-by-side A/B UI
- LlamaGuard safety layer
- Statistical evaluation suite (100+ prompts)
- Cost tracking per request
- Multilingual safety testing

---

## OSS Deployment Options

| Platform | Cost | Latency | Notes |
|---|---|---|---|
| HF Spaces | Free | 4–8s | Cold starts |
| HF Inference PRO | ~$9/mo | 2–4s | Shared GPU |
| Modal | Usage-based | 1.5–3s | Auto-scale |
| RunPod A100 | ~$1.99/hr | 0.8–1.5s | High throughput |
| Replicate | Per request | 2–4s | Serverless |

---

## License

MIT
