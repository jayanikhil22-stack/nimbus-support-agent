"use client";

import { useEffect, useRef, useState } from "react";
import { useAgent } from "@/lib/useAgent";
import { useVoice } from "@/lib/useVoice";
import { MessageBubble } from "./MessageBubble";
import { ObservabilityDrawer } from "./ObservabilityDrawer";
import { VoicePanel } from "./VoicePanel";
import { CustomerBadge, DemoAccounts } from "./CustomerPanel";
import { ActivityIcon, MicIcon, PlusIcon, SendIcon, StopIcon } from "./icons";

const SUGGESTIONS = [
  "We had downtime last month. Can I get a service credit?",
  "What's the API rate limit on my plan?",
  "Can I get a refund on an annual plan?",
  "Is Nimbus HIPAA compliant?",
];

export function SupportApp() {
  const agent = useAgent();
  const voice = useVoice(agent);
  const [input, setInput] = useState("");
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [focusTurnId, setFocusTurnId] = useState<string | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const lastModel = [...agent.messages].reverse().find((m) => m.model)?.model;

  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [agent.messages]);

  // Esc interrupts whatever is in flight (text or voice).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") voice.interrupt();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [voice]);

  const submit = (text: string) => {
    if (!text.trim()) return;
    if (voice.speaking) voice.interrupt();
    void agent.send(text, "text");
    setInput("");
  };

  const showTrace = (turnId: string) => {
    setFocusTurnId(turnId);
    setDrawerOpen(true);
  };

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-zinc-100 dark:bg-black">
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center gap-2 border-b border-zinc-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-950">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-sm font-bold text-white">N</div>
          <div className="min-w-0">
            <h1 className="text-sm font-semibold text-zinc-900 dark:text-zinc-50">Nimbus Support</h1>
            <p className="truncate text-[11px] text-zinc-400">
              {agent.health
                ? `${agent.health.provider === "mock" ? "Mock LLM" : "Gemini"} · ${lastModel ?? agent.health.model} · ${
                    agent.health.retrieval === "vector" ? "Qdrant vector RAG" : "keyword RAG"
                  } over ${agent.health.kb_chunks} chunks`
                : "Connecting…"}
            </p>
          </div>
          <CustomerBadge customer={agent.customer} />
          <div className="ml-auto flex items-center gap-1.5">
            <button
              type="button"
              onClick={voice.toggle}
              aria-pressed={voice.enabled}
              className={`flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium transition ${
                voice.enabled
                  ? "bg-indigo-600 text-white hover:bg-indigo-500"
                  : "bg-zinc-100 text-zinc-700 hover:bg-zinc-200 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
              }`}
            >
              <MicIcon width={14} height={14} />
              {voice.enabled ? "Voice on" : "Voice"}
            </button>
            <button
              type="button"
              onClick={() => setDrawerOpen((o) => !o)}
              aria-pressed={drawerOpen}
              className={`flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium transition ${
                drawerOpen
                  ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                  : "bg-zinc-100 text-zinc-700 hover:bg-zinc-200 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
              }`}
            >
              <ActivityIcon width={14} height={14} />
              <span className="hidden sm:inline">Observability</span>
            </button>
            <button
              type="button"
              onClick={agent.newSession}
              title="Start a new session"
              className="rounded-full p-2 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
              aria-label="New session"
            >
              <PlusIcon />
            </button>
          </div>
        </header>

        {agent.backendError && (
          <div className="bg-rose-50 px-4 py-2 text-sm text-rose-700 dark:bg-rose-950/60 dark:text-rose-300">{agent.backendError}</div>
        )}
        {voice.error && (
          <div className="flex items-center bg-amber-50 px-4 py-2 text-sm text-amber-800 dark:bg-amber-950/60 dark:text-amber-200">
            {voice.error}
            <button type="button" className="ml-auto text-xs underline" onClick={voice.clearError}>
              dismiss
            </button>
          </div>
        )}

        <div ref={listRef} className="flex-1 overflow-y-auto">
          <div className="mx-auto flex max-w-3xl flex-col gap-4 px-4 py-6">
            {agent.messages.length === 0 && (
              <div className="py-10 text-center">
                <h2 className="text-lg font-semibold text-zinc-800 dark:text-zinc-100">How can we help?</h2>
                <p className="mt-1 text-sm text-zinc-500">
                  Ask about plans, billing, security or integrations. For account changes, verify with a demo account below.
                  Type or turn on voice.
                </p>
                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  {SUGGESTIONS.map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => submit(s)}
                      className="rounded-full border border-zinc-200 bg-white px-3 py-1.5 text-sm text-zinc-700 hover:border-indigo-300 hover:text-indigo-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300"
                    >
                      {s}
                    </button>
                  ))}
                </div>
                <DemoAccounts customers={agent.demoCustomers} onUse={(c) => setInput(`I'm ${c.email}, PIN ${c.pin}. `)} />
              </div>
            )}
            {agent.messages.map((m) => (
              <MessageBubble key={m.id} msg={m} onShowTrace={showTrace} />
            ))}
          </div>
        </div>

        <div className="mx-auto w-full max-w-3xl space-y-2 px-4 pb-4">
          {voice.enabled && <VoicePanel voice={voice} />}
          {agent.messages.length > 0 && (
            <DemoAccounts compact customers={agent.demoCustomers} onUse={(c) => setInput(`I'm ${c.email}, PIN ${c.pin}. `)} />
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              submit(input);
            }}
            className="flex items-end gap-2 rounded-2xl border border-zinc-200 bg-white p-2 shadow-sm dark:border-zinc-800 dark:bg-zinc-900"
          >
            <label htmlFor="chat-input" className="sr-only">
              Message
            </label>
            <textarea
              id="chat-input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submit(input);
                }
              }}
              rows={1}
              placeholder={voice.enabled ? "Speak, or type a message…" : "Type a message…"}
              className="max-h-40 min-h-[40px] flex-1 resize-none bg-transparent px-2 py-2 text-[15px] text-zinc-900 outline-none placeholder:text-zinc-400 dark:text-zinc-100"
            />
            {agent.busy ? (
              <button
                type="button"
                onClick={voice.interrupt}
                className="flex h-10 w-10 items-center justify-center rounded-xl bg-zinc-900 text-white hover:bg-zinc-700 dark:bg-zinc-100 dark:text-zinc-900"
                aria-label="Stop generating"
                title="Stop (Esc)"
              >
                <StopIcon />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim() || !agent.sessionId}
                className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-40"
                aria-label="Send"
              >
                <SendIcon />
              </button>
            )}
          </form>
          <p className="text-center text-[10px] text-zinc-400">
            Session <code className="font-mono">{agent.sessionId?.slice(0, 8) ?? "…"}</code> is shared by chat and voice · Esc to stop
          </p>
        </div>
      </div>

      <ObservabilityDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        traces={agent.traces}
        busy={agent.busy}
        health={agent.health}
        sessionId={agent.sessionId}
        focusTurnId={focusTurnId}
        chaos={agent.chaos}
        onChaosChange={agent.setChaos}
      />
    </div>
  );
}
