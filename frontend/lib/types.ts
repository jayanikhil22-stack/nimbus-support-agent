// Mirrors the SSE contract documented in backend/app/agent.py.

export type Mode = "text" | "voice";

export type StepStatus = "started" | "completed" | "failed" | "aborted";

export interface Step {
  id: string;
  label: string;
  status: StepStatus;
  ms?: number;
  detail?: string | null;
  start_ms?: number;
}

export interface RetrievalDoc {
  id: string;
  title: string;
  source: string;
  score: number;
  snippet?: string;
  text?: string;
}

export interface ToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
  ok?: boolean;
  result?: unknown;
  ms?: number;
}

export interface RetryInfo {
  call_index?: number;
  model: string;
  reason: string;
  next_model: string | null;
  at_ms: number;
}

export interface DoneData {
  turn_id: string;
  status: "ok" | "aborted" | "error";
  latency_ms: number;
  ttft_ms: number | null;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  tokens_estimated: boolean;
}

export type AgentEvent =
  | { event: "session"; data: { session_id: string; turn_id: string; provider: string; model: string; mode: Mode } }
  | { event: "step"; data: Step }
  | { event: "retrieval"; data: { query: string; docs: RetrievalDoc[] } }
  | { event: "tool_call"; data: ToolCall }
  | { event: "tool_result"; data: ToolCall }
  | { event: "token"; data: { text: string } }
  | { event: "retry"; data: RetryInfo }
  | {
      event: "usage";
      data: {
        call_index: number;
        model: string;
        input_tokens: number;
        output_tokens: number;
        estimated: boolean;
        latency_ms: number;
        ttft_ms: number | null;
        cost_usd: number;
      };
    }
  | { event: "trace"; data: Trace }
  | { event: "error"; data: { message: string } }
  | { event: "done"; data: DoneData };

export interface LlmCall {
  index: number;
  model: string;
  system: string;
  messages: Array<Record<string, unknown>>;
  response_text: string;
  function_calls: Array<{ id: string; name: string; args: Record<string, unknown> }>;
  ttft_ms: number | null;
  latency_ms: number | null;
  input_tokens: number;
  output_tokens: number;
  estimated: boolean;
  cost_usd: number;
  retries?: RetryInfo[];
}

export interface Trace {
  turn_id: string;
  session_id: string;
  mode: Mode;
  provider: string;
  model: string;
  pricing_per_m: { input: number; output: number };
  started_at: string;
  user_message: string;
  status: "running" | "ok" | "aborted" | "error";
  retrieval: { query: string; docs: RetrievalDoc[] } | null;
  llm_calls: LlmCall[];
  tool_calls: ToolCall[];
  steps: Step[];
  answer: string;
  latency_ms: number;
  ttft_ms: number | null;
  input_tokens: number;
  output_tokens: number;
  tokens_estimated: boolean;
  cost_usd: number;
  error: string | null;
}

export interface Health {
  ok: boolean;
  provider: string;
  model: string;
  pricing_per_m: { input: number; output: number };
  kb_chunks: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  mode: Mode;
  text: string;
  status: "streaming" | "done" | "aborted" | "error";
  steps: Step[];
  tools: ToolCall[];
  retries?: RetryInfo[];
  model?: string;
  retrieval?: RetrievalDoc[];
  turnId?: string;
  metrics?: DoneData;
  error?: string;
}
