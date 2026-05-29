# prune-mem

> **"Context windows are getting bigger, but agents are getting dumber."**

Cognitive pruning & memory leasing for autonomous agents. Turns context obesity into signal.

## The Problem

Autonomous agents hoard context. Every `tool_use`, every failed retry, every "hi" from 400 messages ago sits in the working memory. Result:

- **Slower**: 100K+ tokens of noise ingested per request
- **More expensive**: Paying for tokens that don't improve reasoning
- **Stupider**: Signal-to-noise ratio drops → hallucinations increase

The bottleneck isn't memory size — it's **cognitive density**.

## What prune-mem Does

### 1. Memory Distillation 🧬
Compresses raw logs into **Instincts** — high-signal, low-token compressed knowledge.

```
Raw (500 tokens)  →  "User asked about D3 scale at 2pm. Used d3.scaleLinear()..."
                     "User asked again at 4pm. Tried ordinal, rejected."
                     
Instinct (20 tokens):  [D3 scales] Linear preferred. Ordinal rejected. Color palette: blue.
```

### 2. Dynamic Forgetting (Ebbinghaus Decay) 📉
Memories that aren't used gradually decay — not deleted, just deprioritized. 
If a decayed memory becomes relevant again, it **reactivates** stronger than before.

### 3. Memory Leasing Protocol 🔌
Agents with specialized knowledge can lease compressed "Memory Modules" to other agents by the hour.

- Specialist agent with 100h of React knowledge → compresses to 50KB "React Module"
- Generalist agent pays $0.05 to inject module for 1h dashboard session
- Module auto-ejects after lease expires

## Quick Start

```python
from prunemem import Mind

mind = Mind()

# Log an interaction
mind.remember("user asked about auth CORS issues", category="debugging", importance=0.5)

# Distill: compress raw logs into instincts
instincts = mind.distill()
print(instincts)  
# → "Auth issues usually CORS-related, not logic. Check headers first."

# Leasing: borrow expertise
mind.lease("react-module-v1", duration_hours=1)
```

## Architecture

```
┌─────────────────────────────────────────────────┐
│                    Agent                        │
│  (any LLM-based autonomous agent)               │
├─────────────────────────────────────────────────┤
│              prunemem.Memory                     │
│                                                  │
│  ┌──────────┐  ┌──────────┐  ┌────────────┐   │
│  │ Distiller│  │  Decay   │  │   Lease    │   │
│  │          │  │  Engine  │  │  Protocol  │   │
│  │ Compress │  │ Ebbingh. │  │  Inject/   │   │
│  │ →Instinct│  │  Curve   │  │  Eject     │   │
│  └──────────┘  └──────────┘  └────────────┘   │
├─────────────────────────────────────────────────┤
│              Storage (SQLite/JSON)               │
└─────────────────────────────────────────────────┘
```

## Installation

```bash
pip install prune-mem
# with optional LLM distillation:
pip install prune-mem[distill]
```

## Philosophy

**prune-mem** is built on three beliefs:

1. **Forgetting is a feature, not a bug** — Agents that can't forget are agents that can't focus.
2. **Wisdom compresses** — The most valuable knowledge is the most compressed.
3. **Expertise should be portable** — An agent shouldn't need to relearn what another agent already knows.

## Contributing

Open an issue. PRs welcome. This is early-stage — we're figuring it out together.

## License

MIT
