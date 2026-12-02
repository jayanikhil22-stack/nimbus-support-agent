"use client";

import { useState } from "react";
import type { ChatMessage, Guardrail, RetrievalInfo, Step, ToolCall } from "@/lib/types";
import { fmtCost, fmtMs, fmtTokens } from "@/lib/format";
import { Markdown } from "./Markdown";
import { BookIcon, CheckIcon, ChevronIcon, MicIcon, Spinner, WrenchIcon, XIcon } from "./icons";

function StepRow({ step }: { step: Step }) {
  return (
    <li className="flex items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
      <span className="flex h-4 w-4 items-center justify-center">
        {step.status === "started" ? (
          <Spinner className="text-indigo-500" />
        ) : step.status === "completed" ? (
          <CheckIcon className="text-emerald-500" width={14} height={14} />
        ) : (
          <XIcon className="text-rose-500" width={14} height={14} />
        )}
      </span>
      <span className={step.status === "started" ? "text-zinc-700 dark:text-zinc-200" : ""}>{step.label}</span>
      {step.detail && <span className="text-zinc-400">· {step.detail}</span>}
      {step.ms != null && <span className="ml-auto tabular-nums text-zinc-400">{fmtMs(step.ms)}</span>}
    </li>
  );
}

function ToolChip({ tool }: { tool: ToolCall }) {
  const [open, setOpen] = useState(false);
  const pending = tool.result === undefined;
  return (
    <div className="rounded-lg border border-zinc-200 bg-zinc-50 text-xs dark:border-zinc-800 dark:bg-zinc-900/60">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left"
        aria-expanded={open}
      >
        <WrenchIcon width={13} height={13} className="text-indigo-500" />
        <code className="font-mono font-medium text-zinc-800 dark:text-zinc-200">{tool.name}</code>
        <code className="truncate font-mono text-zinc-500">({Object.values(tool.args).map(String).join(", ")})</code>
        <span className="ml-auto flex items-center gap-1.5 text-zinc-400">
          {pending ? (
            <>
              <Spinner className="text-indigo-500" /> running
            </>
          ) : (
            <>
              <span className={tool.ok ? "text-emerald-600" : "text-rose-600"}>{toolStatus(tool)}</span>
              {(tool.attempts ?? 1) > 1 && <span className="text-amber-600 dark:text-amber-400">{tool.attempts} attempts</span>}
              <span className="tabular-nums">{fmtMs(tool.ms)}</span>
            </>
          )}
          <ChevronIcon width={12} height={12} className={`transition-transform ${open ? "rotate-90" : ""}`} />
        </span>
      </button>
      {tool.retries?.map((r) => (
        <div key={r.attempt} className="border-t border-amber-200/60 px-2.5 py-1 text-[11px] text-amber-700 dark:border-amber-900/50 dark:text-amber-400">
          Attempt {r.attempt} failed ({r.error}), retrying in {fmtMs(r.retry_in_ms)}
        </div>
      ))}
      {open && (
        <pre className="max-h-56 overflow-auto border-t border-zinc-200 px-2.5 py-2 font-mono text-[11px] leading-relaxed text-zinc-600 dark:border-zinc-800 dark:text-zinc-300">
          {JSON.stringify({ args: tool.args, result: tool.result }, null, 2)}
        </pre>
      )}
    </div>
  );
}

function toolStatus(tool: ToolCall): string {
  const r = (tool.result ?? {}) as Record<string, unknown>;
  if (!tool.ok) return r.blocked ? "blocked" : r.degraded ? "unavailable" : "failed";
  if (r.status === "denied") return "denied by policy";
  if (r.verified === false) return "not verified";
  return "ok";
}

const CONF_STYLE = {
  high: "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300",
  medium: "bg-sky-100 text-sky-700 dark:bg-sky-950 dark:text-sky-300",
  low: "bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-300",
};

function RetrievalRow({ r }: { r: RetrievalInfo }) {
  const used = r.docs.filter((d) => d.used);
  return (
    <li className="flex flex-wrap items-center gap-1 pl-6 text-[11px] text-zinc-400">
      <BookIcon width={12} height={12} />
      <span className={`rounded px-1.5 py-0.5 font-medium ${CONF_STYLE[r.confidence_label]}`} title={`top similarity ${r.confidence} (threshold ${r.threshold})`}>
        {r.confidence_label} confidence · {r.confidence.toFixed(2)}
      </span>
      {r.method === "bm25" && <span className="rounded bg-amber-100 px-1.5 py-0.5 text-amber-700 dark:bg-amber-950 dark:text-amber-300">keyword fallback</span>}
      {used.map((d) => (
        <span key={d.id} className="rounded bg-zinc-100 px-1.5 py-0.5 dark:bg-zinc-800" title={d.snippet}>
          {d.title.split(" — ")[1] ?? d.title}
        </span>
      ))}
      {used.length === 0 && <span>no passage above threshold</span>}
    </li>
  );
}

function guardrailText(g: Guardrail): string {
  const d = g.detail as Record<string, unknown>;
  if (g.type === "low_confidence")
    return `Low retrieval confidence (${Number(d.top_score).toFixed(2)} < ${d.threshold}): no policy text given to the model, so it must not guess.`;
  if (g.type === "ticket_blocked") return `Escalation blocked: ${d.reason}. Asked the customer to confirm instead.`;
  const terms = (d.unsourced_question_terms as string[])?.length ? `, unknown terms: ${(d.unsourced_question_terms as string[]).join(", ")}` : "";
  return `Answer flagged by verification: only ${Math.round(Number(d.support) * 100)}% supported by sources${terms}. Caution added.`;
}

export function MessageBubble({ msg, onShowTrace }: { msg: ChatMessage; onShowTrace: (turnId: string) => void }) {
  if (msg.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-indigo-600 px-4 py-2.5 text-[15px] leading-relaxed text-white shadow-sm">
          {msg.mode === "voice" && <MicIcon width={12} height={12} className="mr-1.5 inline -translate-y-px opacity-70" />}
          {msg.text}
        </div>
      </div>
    );
  }

  const streaming = msg.status === "streaming";
  // Keep the steps box (with the retrieval confidence chip) after the answer finishes, not just while streaming.
  const showSteps = msg.steps.length > 0;

  return (
    <div className="flex flex-col gap-2">
      {showSteps && (
        <ul className="flex max-w-[85%] flex-col gap-1 rounded-xl border border-dashed border-zinc-200 px-3 py-2 dark:border-zinc-800">
          {msg.steps
            .filter((s) => !s.id.startsWith("tool-"))
            .map((s) => (
              <StepRow key={s.id} step={s} />
            ))}
          {msg.retries?.map((r, i) => (
            <li key={`retry-${i}`} className="pl-6 text-[11px] text-amber-600 dark:text-amber-400">
              {r.model} unavailable ({r.reason}){r.next_model && r.next_model !== r.model ? ` → switched to ${r.next_model}` : " → retrying"}
            </li>
          ))}
          {msg.retrieval && <RetrievalRow r={msg.retrieval} />}
        </ul>
      )}
      {msg.tools.length > 0 && (
        <div className="flex max-w-[85%] flex-col gap-1.5">
          {msg.tools.map((t) => (
            <ToolChip key={`${t.id}-${t.name}`} tool={t} />
          ))}
        </div>
      )}
      {(msg.text || streaming) && (
        <div className="max-w-[85%] self-start rounded-2xl rounded-bl-md bg-white px-4 py-2.5 text-[15px] leading-relaxed text-zinc-800 shadow-sm ring-1 ring-zinc-200 dark:bg-zinc-900 dark:text-zinc-100 dark:ring-zinc-800">
          {msg.mode === "voice" && <MicIcon width={12} height={12} className="mr-1.5 inline -translate-y-px text-zinc-400" />}
          <div className="[&>p:last-of-type]:inline">
            <Markdown text={msg.text} />
            {streaming && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-indigo-500 align-middle" />}
          </div>
          {!msg.text && streaming && <span className="text-sm text-zinc-400">Working on it…</span>}
        </div>
      )}
      {msg.guardrails?.map((g, i) => (
        <div
          key={i}
          className="flex max-w-[85%] items-start gap-1.5 rounded-lg bg-amber-50 px-3 py-1.5 text-[11px] text-amber-800 dark:bg-amber-950/40 dark:text-amber-300"
        >
          <span aria-hidden>🛡</span>
          <span>{guardrailText(g)}</span>
        </div>
      ))}
      {msg.status === "aborted" && (
        <div className="text-xs text-amber-600 dark:text-amber-400">Interrupted — request aborted</div>
      )}
      {msg.status === "error" && (
        <div className="max-w-[85%] rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700 dark:bg-rose-950/50 dark:text-rose-300">
          {msg.error}
        </div>
      )}
      {msg.metrics && msg.turnId && (
        <button
          type="button"
          onClick={() => onShowTrace(msg.turnId!)}
          className="flex w-fit items-center gap-2 text-[11px] tabular-nums text-zinc-400 hover:text-indigo-500"
        >
          <span>{fmtMs(msg.metrics.latency_ms)}</span>
          <span>·</span>
          <span>TTFT {fmtMs(msg.metrics.ttft_ms)}</span>
          <span>·</span>
          <span>
            {fmtTokens(msg.metrics.input_tokens + msg.metrics.output_tokens)} tok{msg.metrics.tokens_estimated ? " (est.)" : ""}
          </span>
          <span>·</span>
          <span>{fmtCost(msg.metrics.cost_usd)}</span>
          {msg.model && (
            <>
              <span>·</span>
              <span>{msg.model}</span>
            </>
          )}
          <span className="underline decoration-dotted underline-offset-2">trace</span>
        </button>
      )}
    </div>
  );
}
