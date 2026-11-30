"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { Health, LlmCall, Trace } from "@/lib/types";
import { fmtCost, fmtMs, fmtTokens, percentile } from "@/lib/format";
import { ChevronIcon, MicIcon, Spinner, XIcon } from "./icons";

const STATUS_STYLE: Record<Trace["status"], string> = {
  ok: "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300",
  aborted: "bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-300",
  error: "bg-rose-100 text-rose-700 dark:bg-rose-950 dark:text-rose-300",
  running: "bg-zinc-100 text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300",
};

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-lg bg-zinc-50 px-3 py-2 dark:bg-zinc-900">
      <div className="text-[10px] font-medium uppercase tracking-wide text-zinc-400">{label}</div>
      <div className="text-sm font-semibold tabular-nums text-zinc-800 dark:text-zinc-100">{value}</div>
      {sub && <div className="text-[10px] tabular-nums text-zinc-400">{sub}</div>}
    </div>
  );
}

function Section({ title, children, defaultOpen = false }: { title: string; children: React.ReactNode; defaultOpen?: boolean }) {
  return (
    <details open={defaultOpen} className="group rounded-md border border-zinc-200 dark:border-zinc-800">
      <summary className="flex cursor-pointer list-none items-center gap-1.5 px-2 py-1.5 text-[11px] font-semibold uppercase tracking-wide text-zinc-500 [&::-webkit-details-marker]:hidden">
        <ChevronIcon width={11} height={11} className="transition-transform group-open:rotate-90" />
        {title}
      </summary>
      <div className="border-t border-zinc-200 p-2 dark:border-zinc-800">{children}</div>
    </details>
  );
}

function Pre({ children }: { children: string }) {
  return (
    <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded bg-zinc-50 p-2 font-mono text-[11px] leading-relaxed text-zinc-700 dark:bg-zinc-900 dark:text-zinc-300">
      {children}
    </pre>
  );
}

function Waterfall({ trace }: { trace: Trace }) {
  const total = Math.max(trace.latency_ms, 1);
  const color = (id: string) => (id.startsWith("tool-") ? "bg-indigo-400" : id.startsWith("llm-") ? "bg-violet-400" : "bg-sky-400");
  return (
    <div className="space-y-1">
      {trace.steps.map((s) => {
        const start = s.start_ms ?? 0;
        const dur = s.ms ?? Math.max(0, total - start);
        return (
          <div key={s.id} className="grid grid-cols-[110px_1fr_48px] items-center gap-2 text-[11px]">
            <span className="truncate text-zinc-600 dark:text-zinc-300" title={s.label}>
              {s.label.replace("Calling ", "")}
            </span>
            <div className="relative h-3 rounded bg-zinc-100 dark:bg-zinc-800">
              <div
                className={`absolute top-0 h-3 rounded ${color(s.id)} ${s.status === "aborted" ? "opacity-40" : ""}`}
                style={{ left: `${(start / total) * 100}%`, width: `${Math.max(0.8, (dur / total) * 100)}%` }}
              />
            </div>
            <span className="text-right tabular-nums text-zinc-400">{s.ms != null ? fmtMs(s.ms) : s.status}</span>
          </div>
        );
      })}
      <div className="flex gap-3 pt-1 text-[10px] text-zinc-400">
        <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-sm bg-sky-400" />retrieval</span>
        <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-sm bg-violet-400" />LLM</span>
        <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-sm bg-indigo-400" />tool</span>
      </div>
    </div>
  );
}

function LlmCallView({ call }: { call: LlmCall }) {
  return (
    <div className="space-y-1.5 rounded-md bg-white p-2 ring-1 ring-zinc-200 dark:bg-zinc-950 dark:ring-zinc-800">
      <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] tabular-nums text-zinc-500">
        <span className="font-semibold text-zinc-700 dark:text-zinc-200">Call #{call.index + 1}</span>
        <span className="font-mono">{call.model}</span>
        <span>{fmtMs(call.latency_ms)}</span>
        <span>TTFT {fmtMs(call.ttft_ms)}</span>
        <span>
          {call.input_tokens} in / {call.output_tokens} out{call.estimated ? " (est.)" : ""}
        </span>
        <span>{fmtCost(call.cost_usd)}</span>
      </div>
      {call.retries && call.retries.length > 0 && (
        <ul className="space-y-0.5 text-[11px] text-amber-600 dark:text-amber-400">
          {call.retries.map((r, i) => (
            <li key={i}>
              +{fmtMs(r.at_ms)} {r.model}: {r.reason} → {r.next_model ?? "gave up"}
            </li>
          ))}
        </ul>
      )}
      <Section title="System prompt">
        <Pre>{call.system}</Pre>
      </Section>
      <Section title={`Messages (${call.messages.length})`}>
        <Pre>{JSON.stringify(call.messages, null, 2)}</Pre>
      </Section>
      <Section title={call.function_calls.length ? "Output: function calls" : "Output: text"} defaultOpen>
        <Pre>{call.function_calls.length ? JSON.stringify(call.function_calls, null, 2) : call.response_text || "(empty)"}</Pre>
      </Section>
    </div>
  );
}

function TraceCard({ trace, index, focused }: { trace: Trace; index: number; focused: boolean }) {
  const [open, setOpen] = useState(focused);
  const ref = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (focused) ref.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [focused]);

  return (
    <div
      ref={ref}
      className={`rounded-xl border bg-white dark:bg-zinc-950 ${focused ? "border-indigo-400" : "border-zinc-200 dark:border-zinc-800"}`}
    >
      <button type="button" onClick={() => setOpen((o) => !o)} className="w-full px-3 py-2 text-left" aria-expanded={open}>
        <div className="flex items-center gap-2 text-xs">
          <ChevronIcon width={12} height={12} className={`shrink-0 text-zinc-400 transition-transform ${open ? "rotate-90" : ""}`} />
          <span className="tabular-nums text-zinc-400">#{index + 1}</span>
          {trace.mode === "voice" && <MicIcon width={12} height={12} className="text-zinc-400" />}
          <span className="truncate font-medium text-zinc-800 dark:text-zinc-100">{trace.user_message}</span>
          <span className={`ml-auto shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${STATUS_STYLE[trace.status]}`}>
            {trace.status}
          </span>
        </div>
        <div className="mt-1 flex flex-wrap gap-x-3 pl-5 text-[11px] tabular-nums text-zinc-500">
          <span>{fmtMs(trace.latency_ms)}</span>
          <span>TTFT {fmtMs(trace.ttft_ms)}</span>
          <span>
            {fmtTokens(trace.input_tokens)} in / {fmtTokens(trace.output_tokens)} out
            {trace.tokens_estimated ? " (est.)" : ""}
          </span>
          <span>{fmtCost(trace.cost_usd)}</span>
          <span>
            {trace.llm_calls.length} LLM · {trace.tool_calls.length} tool
            {trace.tool_calls.some((t) => (t.attempts ?? 1) > 1) ? " (retried)" : ""}
          </span>
          {trace.guardrails?.length > 0 && <span className="text-amber-600 dark:text-amber-400">🛡 {trace.guardrails.map((g) => g.type).join(", ")}</span>}
        </div>
      </button>
      {open && (
        <div className="space-y-2 border-t border-zinc-200 px-3 py-2 dark:border-zinc-800">
          <Section title="Latency waterfall" defaultOpen>
            <Waterfall trace={trace} />
          </Section>
          {trace.guardrails?.length > 0 && (
            <Section title={`Guardrails (${trace.guardrails.length})`} defaultOpen>
              <Pre>{JSON.stringify(trace.guardrails, null, 2)}</Pre>
            </Section>
          )}
          {trace.retrieval && (
            <Section title={`Retrieval · ${trace.retrieval.method === "vector" ? "Qdrant cosine" : "BM25 fallback"} · ${trace.retrieval.confidence_label}`}>
              <div className="space-y-1.5">
                <p className="text-[11px] text-zinc-500">
                  top {trace.retrieval.confidence.toFixed(3)} · threshold {trace.retrieval.threshold} · tiers {trace.retrieval.tiers.join(", ")}
                  {trace.retrieval.fallback_reason ? ` · ${trace.retrieval.fallback_reason}` : ""}
                </p>
                {trace.retrieval.docs.length === 0 && <p className="text-xs text-zinc-400">No passages matched.</p>}
                {trace.retrieval.docs.map((d) => (
                  <div key={d.id} className={`text-[11px] ${d.used ? "" : "opacity-50"}`}>
                    <div className="flex justify-between gap-2">
                      <span className="font-medium text-zinc-700 dark:text-zinc-200">{d.title}</span>
                      <span className="shrink-0 tabular-nums text-zinc-400">
                        {d.score.toFixed(3)} {d.used ? "✓ used" : "✗ below threshold"}
                      </span>
                    </div>
                    <p className="line-clamp-2 text-zinc-500">{d.text}</p>
                  </div>
                ))}
              </div>
            </Section>
          )}
          {trace.grounding && (
            <Section title={`Answer verification · ${trace.grounding.flagged ? "flagged" : "passed"} · ${Math.round(trace.grounding.support * 100)}% supported`}>
              <Pre>{JSON.stringify(trace.grounding, null, 2)}</Pre>
            </Section>
          )}
          {trace.llm_calls.length > 0 && (
            <Section title={`Prompt trace (${trace.llm_calls.length} call${trace.llm_calls.length === 1 ? "" : "s"})`} defaultOpen>
              <div className="space-y-2">
                {trace.llm_calls.map((c) => (
                  <LlmCallView key={c.index} call={c} />
                ))}
              </div>
            </Section>
          )}
          {trace.tool_calls.length > 0 && (
            <Section title={`Tool calls (${trace.tool_calls.length})`}>
              <Pre>{JSON.stringify(trace.tool_calls, null, 2)}</Pre>
            </Section>
          )}
          {trace.state_after && (
            <Section title="Customer state after turn">
              <Pre>{JSON.stringify(trace.state_after, null, 2)}</Pre>
            </Section>
          )}
          {trace.error && <Pre>{trace.error}</Pre>}
          <div className="text-[10px] text-zinc-400">
            {trace.provider} · {trace.model} · ${trace.pricing_per_m.input}/${trace.pricing_per_m.output} per 1M in/out tokens ·{" "}
            {new Date(trace.started_at).toLocaleTimeString()} · turn {trace.turn_id}
          </div>
        </div>
      )}
    </div>
  );
}

export function ObservabilityDrawer({
  open,
  onClose,
  traces,
  busy,
  health,
  sessionId,
  focusTurnId,
  chaos,
  onChaosChange,
}: {
  open: boolean;
  onClose: () => void;
  traces: Trace[];
  busy: boolean;
  health: Health | null;
  sessionId: string | null;
  focusTurnId: string | null;
  chaos: boolean;
  onChaosChange: (v: boolean) => void;
}) {
  const stats = useMemo(() => {
    const done = traces.filter((t) => t.status !== "running");
    const lat = done.filter((t) => t.status === "ok").map((t) => t.latency_ms);
    const ttft = done.map((t) => t.ttft_ms).filter((v): v is number => v != null);
    return {
      turns: done.length,
      aborted: done.filter((t) => t.status === "aborted").length,
      inTok: done.reduce((a, t) => a + t.input_tokens, 0),
      outTok: done.reduce((a, t) => a + t.output_tokens, 0),
      cost: done.reduce((a, t) => a + t.cost_usd, 0),
      p50: percentile(lat, 50),
      p95: percentile(lat, 95),
      ttft50: percentile(ttft, 50),
      estimated: done.some((t) => t.tokens_estimated),
    };
  }, [traces]);

  return (
    <aside
      aria-label="Observability"
      className={`fixed inset-y-0 right-0 z-30 flex w-full max-w-[460px] flex-col border-l border-zinc-200 bg-zinc-50/95 backdrop-blur transition-transform duration-200 dark:border-zinc-800 dark:bg-zinc-950/95 lg:static lg:z-auto lg:translate-x-0 ${
        open ? "translate-x-0" : "translate-x-full lg:hidden"
      }`}
    >
      <header className="flex items-center gap-2 border-b border-zinc-200 px-4 py-3 dark:border-zinc-800">
        <h2 className="text-sm font-semibold text-zinc-800 dark:text-zinc-100">Observability</h2>
        {busy && (
          <span className="flex items-center gap-1 text-xs text-indigo-500">
            <Spinner /> live turn
          </span>
        )}
        <button
          type="button"
          onClick={onClose}
          className="ml-auto rounded p-1 text-zinc-500 hover:bg-zinc-200 dark:hover:bg-zinc-800"
          aria-label="Close observability drawer"
        >
          <XIcon />
        </button>
      </header>

      <div className="grid grid-cols-3 gap-2 px-4 py-3">
        <Stat label="Turns" value={String(stats.turns)} sub={stats.aborted ? `${stats.aborted} interrupted` : undefined} />
        <Stat label="Latency p50" value={fmtMs(stats.p50)} sub={`p95 ${fmtMs(stats.p95)}`} />
        <Stat label="TTFT p50" value={fmtMs(stats.ttft50)} />
        <Stat label="Input tok" value={fmtTokens(stats.inTok)} sub={stats.estimated ? "estimated" : undefined} />
        <Stat label="Output tok" value={fmtTokens(stats.outTok)} />
        <Stat label="Est. cost" value={fmtCost(stats.cost)} />
      </div>

      <label className="mx-4 mb-2 flex cursor-pointer items-start gap-2 rounded-lg border border-zinc-200 px-3 py-2 text-xs dark:border-zinc-800">
        <input type="checkbox" className="mt-0.5" checked={chaos} onChange={(e) => onChaosChange(e.target.checked)} />
        <span>
          <span className="font-medium text-zinc-700 dark:text-zinc-200">Simulate tool failures</span>
          <span className="block text-zinc-400">The first attempt of every tool call times out, to show retries and fallback states.</span>
        </span>
      </label>

      <div className="px-4 pb-2 text-[10px] text-zinc-400">
        session <code className="font-mono">{sessionId?.slice(0, 12) ?? "…"}</code>
        {health && (
          <>
            {" "}
            · {health.provider === "mock" ? "mock LLM (no API key)" : health.provider} · {health.model}
            {health.fallback_models?.length ? ` → ${health.fallback_models.join(" → ")}` : ""} · retrieval {health.retrieval}
          </>
        )}
      </div>

      <div className="flex-1 space-y-2 overflow-y-auto px-4 pb-4">
        {traces.length === 0 && <p className="pt-6 text-center text-sm text-zinc-400">Traces appear here after each turn.</p>}
        {[...traces]
          .map((t, i) => ({ t, i }))
          .reverse()
          .map(({ t, i }) => (
            <TraceCard key={`${t.turn_id}-${t.turn_id === focusTurnId}`} trace={t} index={i} focused={t.turn_id === focusTurnId} />
          ))}
      </div>
    </aside>
  );
}
