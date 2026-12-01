# Nimbus Support Agent

A full-stack customer support AI agent for **Nimbus**, a fictional team-workspace SaaS product with Starter, Pro and Enterprise plans. It handles real-time **streaming chat and live voice** in one shared session, grounds answers in a **Qdrant vector index** of support policies with confidence thresholds and answer verification, and runs an autonomous **multi-step tool chain** (verify identity → subscription tier → contract status → tier-specific docs → simulated action), streaming every step to the UI with full observability.

- **Live demo:** https://nimbus-support-agent-nu.vercel.app (backend: https://nimbus-support-api.onrender.com/health; the free Render tier sleeps after 15 idle minutes, so the first request can take ~50 s)
- **Walkthrough (Loom):** _add your Loom link here_

| Requirement | Where it lives |
| --- | --- |
| Next.js chat over SSE with live step status | `frontend/lib/useAgent.ts`, `frontend/components/MessageBubble.tsx` |
| Voice toggle: waveform, live transcripts, interruption | `frontend/lib/useVoice.ts`, `frontend/components/VoicePanel.tsx` |
| Observability drawer: prompt traces, latency, tokens, cost | `frontend/components/ObservabilityDrawer.tsx`, `backend/app/agent.py` |
| FastAPI + vector DB (Qdrant) over support policies | `backend/app/kb.py`, `backend/data/kb/*.md` |
| Confidence thresholds + secondary verification → escalation | `backend/app/kb.py` (threshold), `backend/app/agent.py` (`grounding_check`) |
| Autonomous loop chaining ≥3 tools (identity, tier, contract, docs, action) | `backend/app/agent.py`, `backend/app/tools.py` |
| Fallbacks for LLM timeouts / rate limits / tool failures | `backend/app/llm.py` (`GeminiProvider`), `backend/app/tools.py` (`run_tool`) |
| Session memory shared by chat and voice | `backend/app/store.py`, `frontend/lib/useAgent.ts` |

## Architecture

```
 Browser (Next.js 16, Vercel)                          FastAPI (Render)
 ┌────────────────────────────────────┐   POST /chat   ┌───────────────────────────────────────────────────────┐
 │ Chat UI ─┐                          │  {session_id,  │ run_turn()                                             │
 │          ├─ useAgent() ── fetch ────┼── message,  ──►│  1 retrieve: embed query ─► Qdrant (tier filter)       │
 │ Voice  ──┘   (one session_id)       │   mode,chaos}  │      score ≥ 0.62 → passages into prompt, else none    │
 │  mic → AnalyserNode (waveform, VAD) │                │  2 loop ≤ 8 rounds:                                    │
 │  SpeechRecognition (live transcript)│ ◄── SSE ───────┤      Gemini (stream, failover 3.8→3.6→3.5-lite)        │
 │  speechSynthesis (sentence by       │  step, token,  │        ├─ text tokens ─────────────► token events      │
 │   sentence), barge-in → abort()     │  tool_call,    │        └─ function calls ─► tools (timeout + retries)  │
 │ Observability drawer (traces,       │  tool_retry,   │            identity gate · state machine · policies    │
 │  latency waterfall, tokens, cost)   │  guardrail,    │  3 verify answer vs sources → flag + escalate          │
 └────────────────────────────────────┘  state, trace  │  4 store trace + history on the session                │
                                                        └───────────────────────────────────────────────────────┘
```

The agent loop is a small custom state machine rather than a framework: the turn is a Python async generator that yields typed SSE events, which keeps streaming, cancellation (barge-in) and tracing in one place.

## RAG and grounding

### Chunking choices

Policies live in `backend/data/kb/*.md` (32 chunks from 8 files), each with front matter: `title` and `tiers` (`all`, `starter`, `pro` or `enterprise`).

- **One `##` section = one chunk.** Support policies are written as short, self-contained rules ("Refund policy", "Adding seats"). Splitting at headings keeps each rule intact; fixed-size windows would cut rules mid-sentence and mix unrelated policies into one vector.
- **Long sections** (over 700 characters) are split at sentence boundaries with a **one-sentence overlap**, so a rule that spans the cut is retrievable from both halves. None of the current docs need it, but new ones might.
- **Breadcrumb prefix**: the embedded text is `"Plans and billing > Refund policy\n<text>"`. Short chunks are ambiguous on their own; the heading path restores context and measurably improves matching.
- **Tier metadata** on each chunk drives a Qdrant payload filter: once a customer is verified, retrieval is limited to `all` plus their tier. A Pro customer asking "what's my API rate limit?" gets 1,000/min, an Enterprise customer 5,000/min, from the same question.

### Embeddings and vector store

- `gemini-embedding-001` at 768 dimensions, with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types.
- **Embedded Qdrant** (`qdrant-client`, in-process, cosine distance). No extra infrastructure to deploy or pay for; the same code works against Qdrant Cloud by changing the client URL.
- Vectors are cached in `backend/data/kb_index.json`, keyed by a hash of each chunk's text, so restarts and deploys don't re-embed unchanged chunks.
- If embeddings fail (no key, quota, outage), retrieval falls back to **BM25** over the same chunks, and the UI shows "keyword fallback".

### Confidence threshold (calibrated)

I measured cosine scores for in-scope and out-of-scope questions:

| Question | Top score |
| --- | --- |
| "can I get a refund on my annual plan" | 0.78 |
| "we had downtime last month, can I get a credit" | 0.79 |
| "how do I set up SAML single sign-on" | 0.72 |
| "yo whats the price for pro" | 0.67 |
| "is Nimbus HIPAA compliant" *(not covered)* | 0.67 |
| "do you have a mobile app for android" | 0.58 |
| "do you sell kayaks" / "write me a poem" / "weather in Paris" | 0.48–0.52 |

`RAG_MIN_SCORE = 0.62`: passages below it **never reach the prompt**, and the system prompt tells the model nothing relevant was found, so it must say it doesn't know and offer a specialist. Above `0.70` counts as high confidence. The UI shows the confidence of every turn.

### Secondary verification

A threshold can't catch everything: "Is Nimbus HIPAA compliant?" scores 0.67 (it's about plans and security), yet no policy answers it, and Gemini Flash-Lite confidently invented a HIPAA/BAA policy in testing. So every final answer goes through `grounding_check`, a fast, model-free check against **its sources only** (passages that passed the threshold, tool results, earlier agent replies, the agent's own procedure; never the customer's own words):

1. **Unknown-term claims**: the answer makes claims about a term from the question that appears nowhere in the knowledge base (for example "HIPAA") and doesn't say it doesn't know.
2. **Unsupported numbers**: 2 or more numbers in the answer that appear in no source.
3. **Low support**: under 40% of the answer's content words appear in the sources (answers with 10+ content words only).

A flagged answer gets a visible caution plus an offer to escalate, emits a `guardrail` event, and is recorded in the trace. In testing it caught the HIPAA hallucination (24% support, unknown terms `hipaa` and `compliant`) while passing correct answers and honest "I don't have that information" replies.

*Trade-off:* this is a heuristic. An LLM judge would be more nuanced, but it adds a second model call (latency and free-tier quota) to every turn, and the answer has already been streamed by then. A stricter design would hold the answer back until verified, at the cost of streaming.

## Multi-step tool orchestration

| Tool | What it does |
| --- | --- |
| `verify_identity(email, pin)` | Checks the account email + 4-digit support PIN. 3 failures lock verification for 30 minutes. Never reveals which field was wrong. |
| `get_subscription()` | Tier, seats, billing cycle, monthly fee, renewal, SSO, last month's uptime. |
| `check_contract_status()` | Contract `active` / `past_due` / `expired` / `none`, payment status, dates. |
| `get_tier_docs(topic)` | Vector search restricted to the verified customer's tier. |
| `execute_action(action, …)` | `issue_service_credit`, `add_seats`, `reset_mfa`, `change_billing_cycle`, `open_upgrade_request`. Policy-checked; returns `completed` + a confirmation number, or `denied` + the reason and policy. |
| `create_ticket(…)` | Escalates to a human. |

Guardrails enforced in code, not just in the prompt:

- **Identity gate.** Account tools take no customer ID from the model; they act on the customer verified in this session, so a prompt can't make the agent read or change someone else's account.
- **State machine.** `UNVERIFIED → VERIFIED → PROFILED`: `execute_action` fails with `precondition_failed` unless subscription and contract were checked this session. The policy engine then checks tier, contract standing and limits (for example, Pro credits are 10% per 0.1% of uptime below 99.9%, capped at 30% of the monthly fee and at $500 per request; no seats while past due; no MFA reset under enterprise SSO).
- **Escalation guard.** `create_ticket` only runs if the customer asked for a human, accepted an offer to escalate, or is clearly upset. Otherwise the agent asks a fixed confirmation question instead of letting the model claim a ticket was created (a smaller model did exactly that in testing).
- **PIN handling.** The PIN is masked in tool-call events, traces and stored history.

Example: Priya (Pro, 99.6% uptime last month) asks for a credit → `verify_identity` → `get_subscription` + `check_contract_status` → `get_tier_docs` (optional) → `execute_action(issue_service_credit)` → $90 credit (3 × 10% of $300) with a confirmation number. Every call shows live in the chat as it runs.

## Resilience

| Failure | Handling |
| --- | --- |
| LLM overloaded (503), rate-limited (429), retired (404), or no first chunk within 15 s | Failover before any output: one quick retry on a fast 5xx, then `gemini-3.8-flash → 3.6-flash → 3.5-flash-lite`. Failed models are skipped for 5 minutes (1 hour for 404). Each switch is shown in the chat and the trace. |
| Tool timeout / transient error | 4 s timeout per attempt, 3 attempts with exponential backoff (400 ms, 800 ms). Each retry streams a `tool_retry` event to the UI. |
| Tool down for good | After retries the tool returns `degraded`; the agent says the system is unavailable, doesn't guess, and offers escalation. Demo: Ava's contract service is always down. |
| Embedding API down | Per-query fallback to BM25. |
| User interrupts | Voice barge-in or Esc aborts the fetch; the server cancels the turn, saves the partial answer and marks the trace `aborted`. |

**Simulate tool failures** in the drawer makes the first attempt of every tool fail, to show retries live. `TOOL_FAILURE_RATE` injects random failures server-side.

**Session memory.** The session (history, verified customer, tool-chain progress, traces) lives on the server and is keyed by a `session_id` kept in `localStorage`. Chat and voice send the same ID: verify by text, then ask by voice, and the agent already knows who you are and which plan you're on.

## Voice

All voice processing runs in the browser (no audio leaves the browser except the transcript):

- `getUserMedia` (echo cancellation and noise suppression on) → `AnalyserNode` drives the **waveform** and an **energy VAD** with an adaptive noise floor.
- Web Speech `SpeechRecognition` produces **live interim and final transcripts**. A final transcript is sent as a `mode: "voice"` turn (the backend then asks for 3 short, speakable sentences).
- `speechSynthesis` speaks the reply **sentence by sentence while it streams**, for low perceived latency.
- **Barge-in**: while the agent is thinking or speaking, speech that isn't an echo of its own words cancels the speech and aborts the request. Echo detection compares transcripts with what was just said (number words are normalised, because "twenty-six" comes back as "6"). Stop phrases ("stop", "wait", "never mind") only interrupt and are never sent as questions.

*Trade-off:* Web Speech is free and fast but works in Chrome, Edge and Safari only, and its accuracy varies. A production build would stream audio to a server-side speech-to-text service over WebSockets.

## Observability

The drawer shows session totals (turns, interruptions, p50/p95 latency, p50 time to first token, input/output tokens, estimated cost) and one card per turn:

- a **latency waterfall** (retrieval, each LLM call, each tool)
- the **prompt trace** for each LLM call (system prompt, messages, output, model, retries)
- retrieval (method, every score, used / below threshold)
- **guardrails** fired, the **answer verification** result, tool calls with attempts, and customer state after the turn

Cost uses the price of the model that actually answered (`backend/app/config.py`). Tokens come from Gemini's usage metadata; cut-off calls are estimated and labelled "est.".

## Try it: demo accounts (fictional)

| Account | PIN | Scenario |
| --- | --- | --- |
| `priya@acme-robotics.com` | 4821 | Pro, healthy, 99.6% uptime last month → eligible for a $90 credit |
| `marcus@leedesign.studio` | 1357 | Starter (free): seats and credits are denied by policy |
| `dana@globex.com` | 2468 | Enterprise with SSO: support can't reset MFA |
| `tom@initech.io` | 9090 | Pro, payment failed → past due, actions blocked |
| `ava@umbrella.health` | 5555 | Enterprise, contract service down → graceful degradation |

Things to try: "We had downtime last month, can I get a service credit?", "Add 10 seats", "Reset my MFA", "Switch me to annual billing", "Is Nimbus HIPAA compliant?" (guardrail), "Do you sell kayaks?" (out of scope), "I want to talk to a human". Turn on voice and interrupt mid-answer; tick **Simulate tool failures** to watch the retries.

## Run locally

Requires Python 3.12+ and Node 20+.

```powershell
cd backend
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env        # add GEMINI_API_KEY (free at https://aistudio.google.com/apikey)
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

```powershell
cd frontend
npm install
npm run dev                   # http://localhost:3000
```

Without `GEMINI_API_KEY` the backend runs fully offline: a rule-based **mock LLM** drives the same loop and tools, and retrieval uses BM25. All settings are documented in `backend/.env.example`.

## Deploy

- **Backend → Render.** New Blueprint from this repo (`render.yaml`). Set `GEMINI_API_KEY` and `CORS_ORIGINS` (your Vercel URL) in the dashboard. Note that the free tier sleeps after 15 idle minutes, so the first request takes about 30 s.
- **Frontend → Vercel.** Import the repo with root directory `frontend`, and set `NEXT_PUBLIC_API_URL` to the Render URL.

## API

| Method | Path | |
| --- | --- | --- |
| `POST` | `/chat` | `{message, session_id?, mode: "text"\|"voice", chaos?}` → `text/event-stream` |
| `GET` | `/health` | Provider, model chain, retrieval mode, threshold |
| `GET` | `/sessions/{id}` | History, customer state, token/cost totals |
| `GET` | `/sessions/{id}/traces` | Full traces |
| `GET` | `/demo/customers` | Demo accounts |

SSE events: `session`, `state`, `step`, `retrieval`, `tool_call`, `tool_retry`, `tool_result`, `token`, `retry` (LLM failover), `guardrail`, `usage`, `trace`, `error`, `done`. The full contract is in the docstring at the top of `backend/app/agent.py`.

## Trade-offs and next steps

- **In-memory sessions** keep the demo simple; production would use Redis or Postgres so sessions survive restarts and scale across instances.
- **A custom loop instead of LangGraph**: fewer dependencies and full control over streaming and cancellation. The state machine is small enough to read in one file; a larger graph of agents would benefit from LangGraph's checkpointing.
- **Heuristic answer verification** (see above): cheap and instant, but less nuanced than an LLM or NLI judge.
- **Browser speech APIs**: zero cost and latency, but limited browser support. Next step: server-side streaming speech-to-text and text-to-speech over WebSockets.
- **Free-tier Gemini** is often overloaded; failover keeps the agent working, but the first turn after a cold start can take 15–30 s. A paid tier or `GEMINI_MODEL=gemini-3.5-flash-lite` avoids it.
- **Next**: an evaluation set (questions, expected tool chains, expected refusals) run in CI; streaming the answer only after verification for high-risk topics; per-tenant knowledge bases.
