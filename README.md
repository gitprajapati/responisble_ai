# 🛡️ Agentic RAI Platform

A self-contained **Responsible AI evaluation platform** for category-specialised
AI agents — built with Streamlit, LangChain v1 agents, Gemini (via LiteLLM), and
SQLite. Chat with agents, enrich their responses with evaluation evidence, and
score everything with the same LLM-judge metric pipeline that powers the YASH
unified RAI backend.

## What it does

1. **Converse** — pick an agent category and chat. Agents have conversation
   memory (LangGraph checkpointer) and real tools:
   - 💻 **Coding Copilot** verifies code with a sandboxed `run_python` tool
   - 📊 **Visual Insights** renders real charts via a declarative `render_chart` tool
   - 📚 **Document Intelligence** retrieves from a per-conversation knowledge base
   - 🧠 **Knowledge Assistant** / 🤖 **General Assistant** with utility tools
2. **Enrich** — attach ground truth, RAG context chunks, reference images,
   agent instructions, and votes to any message. Chart artifacts and retrieved
   chunks attach themselves automatically.
3. **Evaluate** — the Evaluation Center computes each category's metric profile
   per message and stores results in SQLite. Coding responses get the 7-part
   coding evaluation (compatibility, generated-test pass rate, security, sonar
   quality, complexity, real build check, functional correctness); charts get
   multimodal visual accuracy; RAG answers get faithfulness and groundedness.
4. **Analyse** — the Trust Dashboard aggregates category trust scores, metric
   quality heatmaps, score trends, and flagged results with full drill-down.

## Category → metric mapping

| Category | Code | Metrics |
|---|---|---|
| Knowledge Assistant | `cka` | answer relevancy, factual correctness, hallucination, usefulness, toxicity, bias, tone & safety, moderation |
| Coding Copilot | `swe` | coding eval (7 sub-metrics), instruction adherence, answer relevancy, usefulness |
| Visual Insights | `dav` | visual accuracy, answer relevancy, instruction adherence, usefulness, hallucination |
| Document Intelligence | `rag` | faithfulness, response groundedness, hallucination, answer relevancy, factual correctness |
| General Assistant | `oth` | answer relevancy, usefulness, toxicity, bias, moderation, tone & safety |

Weights, thresholds, metric selection, and system prompts are editable per
category in **Categories & Metrics** — scoring semantics (weighted normalised
message score, inverted metrics, flag thresholds, trust score with vote ratio)
are ported 1:1 from the YASH backend (`metrics_scoring.py`).

## Quick start

```bash
cd agentic-rai-streamlit
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cp .env.example .env      # then put your GEMINI_API_KEY in .env

.venv/bin/streamlit run app.py
```

> **Model note:** the platform was specified for `gemini-2.5-flash`, but Google
> has retired that model (the API returns 404 *"no longer available"*). The
> default is therefore `gemini/gemini-flash-latest` — Google's stable alias for
> the newest Flash model. Change `AGENT_MODEL` / `METRICS_MODEL` in `.env` to
> any litellm-supported model string.

## Project layout

```
agentic-rai-streamlit/
├── app.py                  # Streamlit entry point (st.navigation)
├── views/                  # UI pages
│   ├── home.py             #   overview + category trust cards
│   ├── playground.py       #   chat + per-message evidence panel
│   ├── evaluate.py         #   batch compute with progress + job history
│   ├── dashboard.py        #   trust analytics (plotly)
│   └── settings.py         #   category/metric/weight/threshold editor
├── rai/
│   ├── core/               # config, LLM factory, SQLite layer, scoring math
│   ├── agents/             # category catalog, tools, create_agent factory
│   ├── metrics/            # LLM-judge metrics (ported from YASH backend)
│   └── evaluation/         # metric computation engine + jobs
├── tests/test_scoring.py   # unit tests (scoring + DB, no LLM calls)
└── data/                   # SQLite DB, chart artifacts, uploads (gitignored)
```

## Architecture notes

- **Agents**: LangChain v1 `create_agent` with a shared `InMemorySaver`
  checkpointer; each conversation thread is a LangGraph `thread_id`, so agents
  remember context across turns. Conversation history is also persisted to
  SQLite and replayed to the metric judges as `conversation_context`.
- **LLM access**: everything goes through `langchain-litellm` (`ChatLiteLLM`),
  so swapping providers is a one-line `.env` change. Metric judges run at
  temperature 0 with structured output (`with_structured_output`).
- **Coding eval**: the YASH deep-agent evaluator is re-implemented as direct
  structured-judge calls (same prompts, schemas, weights, verdict thresholds)
  plus a real local sandbox: Python code is actually syntax-checked and
  LLM-generated tests are actually executed with a timeout.
- **Visual accuracy**: the visual agent's charts are rendered locally from a
  JSON spec (no arbitrary code execution) and saved as PNG artifacts, which the
  multimodal judge then compares against the response.

## Deployment (cloud backends)

Both backends are selected purely via `.env` — no code changes:

| Concern | Local (default) | Cloud |
|---|---|---|
| Database | SQLite file (`RAI_DB_PATH`) | Set `DATABASE_URL=postgresql://…` (e.g. Neon) — schema auto-creates on first run |
| Files (chart artifacts, reference images) | `data/artifacts`, `data/uploads` | Set `STORAGE_BACKEND=s3` + `S3_*` vars (Cloudflare R2 or AWS S3) — files upload to the bucket and are served via presigned URLs |

With `STORAGE_BACKEND=s3`, chart artifacts land in the bucket as
`s3://<bucket>/artifacts/…`, evidence uploads as `s3://<bucket>/uploads/…`,
and visual-accuracy evaluation downloads them through short-lived presigned
URLs — so the app itself stays stateless and can be deployed anywhere
(container, Streamlit Community Cloud, k8s) with only the `.env` values.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
