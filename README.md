# Acme Support Agent

A customer-support AI agent with:

- **Backend** (`backend/`, FastAPI): an agent loop with BM25 retrieval over a markdown knowledge base, a tool chain (order lookup → refund eligibility → ticket escalation), streamed to the client over **Server-Sent Events** from `POST /chat`, with full per-turn **prompt traces**, latency, token counts and estimated cost.
- **Frontend** (`frontend/`, Next.js 16): a streaming chat UI with live step and tool status, a **voice mode** (waveform, live transcripts, barge-in interruption), and a collapsible **observability drawer**. Chat and voice share one `session_id`.

## Quick start

Requires Python 3.12+ and Node 20+.

```powershell
# backend: http://localhost:8000
cd backend
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # optional: add GEMINI_API_KEY
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

```powershell
# frontend: http://localhost:3000
cd frontend
npm install
npm run dev
```

**LLM provider.** With `GEMINI_API_KEY` set, the agent uses Gemini (`GEMINI_MODEL`, default `gemini-2.5-flash`) with native function calling and streaming. Without a key it runs a built-in **mock LLM**: a deterministic, rule-based planner that drives the same agent loop, tools, streaming and tracing, so the whole app works offline. With the mock, token counts are estimates (≈4 chars/token) and are labelled "est." in the UI.

**Voice mode** uses browser APIs (`getUserMedia`, Web Speech `SpeechRecognition`, `speechSynthesis`). Use Chrome or Edge, and allow the microphone. Headphones give the most reliable barge-in.

Demo data: orders `ORD-1001` (shipped), `ORD-1002` (delivered 10 days ago, refundable), `ORD-1003` (processing, cancellable), `ORD-1004` (delivered 45 days ago, outside the return window).

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/chat` | `{ message, session_id?, mode: "text" \| "voice" }` → `text/event-stream` |
| `GET` | `/health` | Provider, model, pricing, KB size |
| `GET` | `/sessions/{id}` | Conversation history and token/cost totals |
| `GET` | `/sessions/{id}/traces` | All prompt traces for the session |
| `DELETE` | `/sessions/{id}` | Delete a session |

### SSE events from `POST /chat`

| Event | Data |
| --- | --- |
| `session` | `session_id, turn_id, provider, model, mode` |
| `step` | `id, label, status: started \| completed \| failed, ms?, detail?` (retrieval, each LLM call, each tool) |
| `retrieval` | `query, docs[{id, title, source, score, snippet}]` |
| `tool_call` | `id, name, args` |
| `tool_result` | `id, name, ok, result, ms` |
| `token` | `text`: streamed answer text |
| `usage` | per LLM call: `input_tokens, output_tokens, estimated, latency_ms, ttft_ms, cost_usd` |
| `trace` | the full trace for the turn (system prompt, messages per LLM call, outputs, tools, steps with timings) |
| `error` | `message` |
| `done` | `turn_id, status, latency_ms, ttft_ms, input_tokens, output_tokens, cost_usd, tokens_estimated` |

## How it works

```
POST /chat ─► retrieve (BM25, top-k) ─► build system prompt with KB excerpts
          └► loop ≤ MAX_TOOL_ROUNDS:
                 LLM call (streamed) ─► text tokens → `token` events
                                     └► function calls → run tools → feed results back
          └► trace stored on the session; `trace` + `done` events
```

- **Sessions** (`app/store.py`) are in memory and keyed by `session_id`. The frontend keeps the ID in `localStorage`, and both text and voice turns send it, so they share history and traces. Restarting the backend clears sessions.
- **Interruption.** When the client aborts the fetch, Starlette cancels the response generator. The agent catches the cancellation, marks the trace `aborted`, estimates tokens for any LLM call cut off mid-stream, and keeps the partial answer in history tagged `[interrupted by user]`.
- **Cost** is estimated from a per-model price table in `app/config.py` (USD per 1M input/output tokens). Override it with `PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M` if your model's published price differs.

### Voice pipeline (`frontend/lib/useVoice.ts`)

1. Microphone → `AnalyserNode` drives the waveform and an energy VAD with an adaptive noise floor.
2. `SpeechRecognition` (continuous, interim results) shows the live transcript. A final transcript sends a `mode: "voice"` turn through the same `send()` as chat.
3. Reply tokens are buffered and spoken **sentence by sentence** while the reply is still streaming.
4. **Barge-in**: while the agent is thinking or speaking, an interim transcript that is not an echo of the agent's own words (≥2 words, or 1 word with VAD energy) cancels speech and aborts the request. The next utterance starts a new turn. **Esc** or **Stop** interrupts manually.

### Observability drawer

Session totals (turns, interruptions, p50/p95 latency, p50 TTFT, input/output tokens, estimated cost), then one card per turn with a latency waterfall (retrieval, LLM calls, tools), retrieved passages with BM25 scores, the full prompt trace for each LLM call (system prompt, messages, output), and tool calls with arguments and results. The `trace` link under each reply opens that turn's card.

## Layout

```
backend/
  app/main.py      FastAPI routes + SSE
  app/agent.py     agent loop, event contract, tracing
  app/llm.py       Gemini provider + offline mock provider
  app/kb.py        BM25 retrieval over data/kb/*.md
  app/tools.py     tools + demo order data
  app/store.py     in-memory sessions
  app/config.py    env config + pricing
  data/kb/         knowledge base (markdown, one chunk per "## " section)
frontend/
  components/      SupportApp, MessageBubble, VoicePanel, Waveform, ObservabilityDrawer
  lib/useAgent.ts  session + SSE streaming + abort
  lib/useVoice.ts  mic, waveform, STT, TTS, barge-in
  lib/sse.ts       fetch-stream SSE parser
```

## Limitations

- Sessions and traces live in memory only.
- The mock LLM is rule-based and covers the demo intents (order status, refunds, escalation, and KB questions). Set `GEMINI_API_KEY` for open-ended conversation.
- Web Speech recognition depends on the browser; Firefox doesn't support it.
