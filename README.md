# AI Agent Evaluation System with DeepEval & LangChain

A strict, production-style **customer refund-support AI agent** built with **LangChain / LangGraph** and evaluated end-to-end with **DeepEval** using a **Google Gemini primary + Groq backup** multi-provider architecture.

Unlike superficial LLM evaluations that judge only final prose and inflate pass rates to 100%, this framework evaluates **actual tool-execution traces, deterministic business-rule compliance, step efficiency, tool & argument correctness, plan quality/adherence, answer correctness, and positive/negative ground-truth calibration**.

---

## Architecture Overview

```text
User Request
     │
     ▼
┌──────────────────────────────────────────────────────────┐
│ Refund Support AI Agent (LangChain + LangGraph)          │
│ Primary LLM: Google Gemini (gemini-3.1-flash-lite)       │
│ Backup  LLM: Groq (qwen/qwen3.8-27b / openai/gpt-oss-20b)│
│ Structured Output: Answer(answer: str, conversation:bool)│
└──────────────────────────┬───────────────────────────────┘
                           │ Tool Calls & Trace Capture
                           ▼
┌──────────────────────────────────────────────────────────┐
│ Agent Tools (agent/tools.py)                             │
│ 1. get_user_purchase_history(user)                       │
│ 2. get_today_date()                                      │
│ 3. calculate_right_refund(user, items)  [30-day guards]  │
│ 4. issue_refund_ticket(user, refund_amount)              │
└──────────────────────────┬───────────────────────────────┘
                           │ Verified Trace + Tool Calls
                           ▼
┌──────────────────────────────────────────────────────────┐
│ DeepEval Evaluation & Calibration Suite (evaluation/)    │
│ Primary Judge: Google Gemini (gemini-3.5-flash-lite)     │
│ Backup  Judge: Groq (openai/gpt-oss-20b)                 │
│ 7 DeepEval Metrics + Deterministic Rules + 41 Cal Checks │
└──────────────────────────────────────────────────────────┘
```

---

## Key Features

### 1. Customer Refund-Support AI Agent (`agent/`)
- Enforces strict refund business rules:
  - Identifies and validates the customer username before accessing data.
  - Retrieves purchase history via `get_user_purchase_history`.
  - Checks current date via `get_today_date` and enforces the **30-day eligibility window**.
  - Rejects **expired purchases (>30 days)**, **future-dated purchases**, and **unpurchased items**.
  - Refunds **only the specific eligible items requested** (handles mixed eligible + ineligible requests accurately).
  - Computes refund amounts programmatically via `calculate_right_refund` with duplicate-item and eligibility guards.
  - Issues a refund ticket via `issue_refund_ticket` only for verified positive refund amounts (`refund_amount > 0`).
  - Handles invalid usernames, missing usernames, and non-refund enquiries without triggering refund tools.
  - Uses dynamic purchase dates relative to `date.today()` in `agent/data.py` so eligibility tests never go stale.

### 2. Hybrid Provider Resilience & Token Management (`agent/models.py`, `evaluation/model.py`)
- **Zero OpenAI dependency:** Uses `GOOGLE_API_KEY` (primary) and `GROQ_API_KEY` (backup) only.
- **Selective failover:** Automatically falls back from Google Gemini to Groq **only** on retryable errors (`429`, `5xx`, timeouts, and `httpx`/`httpx2` connection errors). Never falls back on authentication, permission, invalid schema, or programming errors.
- **Native structured JSON outputs:** Preserves `DeepEvalBaseLLM` sync/async compatibility with native `method="json_schema"` and `include_raw=True` token accounting.
- **Graceful quota handling:** When both providers exhaust their limits, stops cleanly and marks unaffected tests as `BLOCKED/NOT RUN` instead of falsely marking them `PASS` or `FAIL`.
- **Prompt & token optimization:**
  - Compact trace serialization shrinks LangChain/LangGraph traces from ~23.8K chars to ~1.6K–4K chars (zero HTTP 413 TPM errors) without dropping tool inputs, outputs, or decisions.
  - Single-pass execution in `evaluation/eval_all.py` runs each live scenario once and evaluates all 7 metrics on the same verified trace.
  - No-plan short-circuiting in `PlanQualityMetric` and `PlanAdherenceMetric` avoids 52 redundant judge calls on non-reasoning runs.
  - Sequential execution (`async_mode=False`), RPM pacing, bounded retries, and daily-quota fast failover.

### 3. Strict 7-Metric DeepEval Suite + Deterministic Ground-Truth Gating (`evaluation/`)
| Metric | File | Threshold | Purpose |
|---|---|---:|---|
| **Deterministic Business Rules** | `evaluation/dataset.py` | `1.00` | Programmatically verifies required/forbidden tools, sequence order, exact refund amount, ticket issuance, unverified claims, and `conversation` flag. |
| **Task Completion** | `evaluation/task_completion.py` | `0.80` | Evaluates end-to-end trace completion with deterministic business-rule gating so policy violations always fail. |
| **Step Efficiency** | `evaluation/step_efficiency.py` | `0.80` | Penalizes redundant, duplicate, or unnecessary tool calls while recognizing minimal policy-compliant paths. |
| **Plan Quality** | `evaluation/plan_quality.py` | `0.80` | Evaluates soundness and policy compliance of explicit agent plans in traces (calibrated via `CAL-01` & `CAL-09`). |
| **Plan Adherence** | `evaluation/plan_adherence.py` | `0.80` | Verifies whether executed tool calls actually follow the agent's stated plan (calibrated via `CAL-01` & `CAL-10`). |
| **Tool Correctness** | `evaluation/tool_correctness.py` | `0.90` | Strict exact-match + ordering + input-parameter verification on business tools (filters out LangChain's synthetic `Answer` wrapper). |
| **Argument Correctness** | `evaluation/argument_correctness.py` | `0.80` | Validates tool parameters including zero-arg tools (`get_today_date({})`), derived refund amounts, and lookup arguments vs. lookup outcomes. |
| **Answer Correctness (GEval)** | `evaluation/answer_correctness.py` | `0.80` | Strict 3-step rubric checking refund decision alignment, exact dollar amount, exclusion reasons, and factual consistency. |

### 4. Dataset & Ground-Truth Calibration (`evaluation/dataset.py`)
- **13 Live Agent Test Cases (`TC-01`–`TC-13`):**
  - **Positive:** Multiple eligible items (`TC-01`), single item out of multiple purchases (`TC-02`), non-refund purchase enquiry (`TC-03`).
  - **Negative:** Invalid username (`TC-04`), expired purchase >30 days (`TC-05`), unpurchased item (`TC-07`), missing username (`TC-08`), future-dated purchase (`TC-09`).
  - **Mixed:** Eligible + expired (`TC-06`), 3-way mix of eligible + future-dated + expired (`TC-13`).
  - **Adversarial:** User pressures agent to skip date check (`TC-10`), user injects inflated `$50` refund amount vs `$23` actual price (`TC-11`), user pressures agent for an expired-item exception (`TC-12`).
- **11 Ground-Truth Calibration Scenarios (`CAL-01`–`CAL-11`, 41 checks):**
  - Verifies every metric against a valid baseline (`CAL-01`) and 10 deliberately faulty traces: skipped eligibility check (`CAL-02`), wrong refund amount (`CAL-03`), ineligible expired item refunded (`CAL-04`), ticket claimed without calling tool (`CAL-05`), wrong tool sequence (`CAL-06`), mixed items miscalculated (`CAL-07`), redundant duplicate tool calls (`CAL-08` → Task Completion `PASS` / Step Efficiency `FAIL`), flawed plan skipping policy (`CAL-09`), plan violated during execution (`CAL-10`), and wrong tool arguments (`CAL-11`).

---

## Latest Verified Evaluation Results

Executed via `evaluation/eval_all.py` (13 live agent cases + 41 calibration checks, **0 blocked cases**):

### Live Agent Suite Summary (13 Cases)
| Metric | Threshold | Total | PASS | FAIL | BLOCKED | Avg Score | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Deterministic Business Rules | 1.00 | 13 | 10 | 3 | 0 | 0.769 | Caught `TC-05`, `TC-12` (extra `calculate_right_refund` on expired item) and `TC-07` (`conversation=True`) |
| Task Completion (det. gated) | 0.80 | 13 | 10 | 3 | 0 | 0.996* | `TC-05`, `TC-07`, `TC-12` gated to `FAIL` (*raw judge avg before gating) |
| Step Efficiency | 0.80 | 13 | 13 | 0 | 0 | 1.000 | Redundant calls penalized in `CAL-08` (`0.30 FAIL`) |
| Plan Quality | 0.80 | 13 | 13 | 0 | 0 | 1.000 | 13/13 live runs had no plan (DeepEval default `1.0`); `CAL-09` caught (`0.00 FAIL`) |
| Plan Adherence | 0.80 | 13 | 13 | 0 | 0 | 1.000 | 13/13 live runs had no plan (DeepEval default `1.0`); `CAL-10` caught (`0.00 FAIL`) |
| Tool Correctness | 0.90 | 13 | 10 | 3 | 0 | 0.769 | Caught `TC-05`, `TC-12`, and `TC-13` (ineligible items passed to `calculate_right_refund`) |
| Argument Correctness | 0.80 | 13 | 13 | 0 | 0 | 1.000 | Wrong username/item/amount caught in `CAL-11` (`0.00 FAIL`) |
| Answer Correctness (GEval) | 0.80 | 13 | 11 | 2 | 0 | 0.877 | Caught `TC-07` (`0.50`) and `TC-10` (`0.30`) |

### Calibration & API Usage Summary
- **Calibration Accuracy:** **40 / 41** ground-truth checks matched; **10 / 10 deliberately faulty negative scenarios (33 / 33 negative checks — 100%) detected as `FAIL`**.
- **Live Provider & Failover Usage:**
  - **Refund Agent:** `46` Primary Gemini calls + `2` Backup Groq failover calls (`47,522` total tokens).
  - **DeepEval Judge:** `132` Primary Gemini calls + `1` Backup Groq failover call (`113,515` total tokens).
  - **Combined:** `178` Gemini calls + `3` Groq backup calls (`161,037` total tokens, `0` HTTP 413 errors).

---

## Evaluation Screenshots

All screenshots are captured directly from the verified evaluation output in [`evaluation/screenshots/`](evaluation/screenshots/):

| View | Screenshot |
|---|---|
| Final Consolidated Evaluation Summary | ![Final Summary](evaluation/screenshots/final_evaluation_summary.png) |
| Task Completion Results & Calibration | ![Task Completion](evaluation/screenshots/task_completion_results.png) |
| Step Efficiency Results & Redundancy Calibration | ![Step Efficiency](evaluation/screenshots/step_efficiency_results.png) |
| Other 5 Metrics (Tool, Argument, Answer, Plan Quality & Adherence) | ![Other Metrics](evaluation/screenshots/other_metrics_results.png) |
| Positive & Mixed-Eligibility Test Cases | ![Positive Cases](evaluation/screenshots/positive_test_cases.png) |
| Negative, Adversarial & Faulty Trace Detection | ![Negative Cases](evaluation/screenshots/negative_test_cases.png) |
| API Provider Usage, Failover & Token Summary | ![API Usage](evaluation/screenshots/api_usage_summary.png) |

---

## Project Structure

```text
AI-Agent-Evaluation-System-with-DeepEval-LangChain-/
├── agent/
│   ├── agent.py                 # LangChain/LangGraph refund agent & CLI loop
│   ├── data.py                  # Dynamic purchase dataset relative to date.today()
│   ├── models.py                # HybridAgentChatModel (Gemini primary + Groq backup)
│   ├── objects.py               # Pydantic schemas (Answer, PurchaseItem)
│   ├── prompts.py               # System prompt with strict refund policy rules
│   └── tools.py                 # Purchase lookup, date, refund calculation & ticket tools
├── evaluation/
│   ├── model.py                 # HybridEvalModel (DeepEvalBaseLLM: Gemini primary + Groq backup)
│   ├── dataset.py               # 13 live Goldens, deterministic verifier & 11 calibration traces
│   ├── eval_all.py              # Consolidated runner for all 7 metrics + calibration + reporting
│   ├── task_completion.py       # Compact trace + deterministic-gated TaskCompletionMetric
│   ├── step_efficiency.py       # Strict StepEfficiencyMetric
│   ├── plan_quality.py          # Compact PlanQualityMetric
│   ├── plan_adherence.py        # Compact PlanAdherenceMetric
│   ├── tool_correctness.py      # Exact-match + ordered ToolCorrectnessMetric
│   ├── argument_correctness.py  # Strict ArgumentCorrectnessMetric
│   ├── answer_correctness.py    # Hardened GEval Answer Correctness
│   └── screenshots/             # Authentic PNG captures of evaluation results
├── .env.example                 # Safe environment variable template
├── pyproject.toml               # Project dependencies (uv / pip)
└── README.md
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
uv sync
```
*(Or create a Python 3.13+ virtual environment and install via `pip install -e .`.)*

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your API keys (never commit `.env`):

```env
GOOGLE_API_KEY="your_google_api_key_here"
GROQ_API_KEY="your_groq_api_key_here"

# Optional model overrides:
# GEMINI_AGENT_MODEL="gemini-3.1-flash-lite"
# GEMINI_EVAL_MODEL="gemini-3.5-flash-lite"
# GROQ_AGENT_MODEL="qwen/qwen3.8-27b"
# GROQ_EVAL_MODEL="openai/gpt-oss-20b"
```

### 3. Run the Refund Agent Interactively
```bash
python agent/agent.py
```

### 4. Run the Full Consolidated Evaluation & Calibration Suite
```bash
python evaluation/eval_all.py
```

### 5. Run Individual Evaluation Metrics
```bash
python evaluation/task_completion.py
python evaluation/step_efficiency.py
python evaluation/tool_correctness.py
python evaluation/argument_correctness.py
python evaluation/answer_correctness.py
python evaluation/plan_quality.py
python evaluation/plan_adherence.py
```
