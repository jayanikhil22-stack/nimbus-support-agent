"use client";

import { useEffect, useRef } from "react";
import type { Voice, VoicePhase } from "@/lib/useVoice";
import { Waveform } from "./Waveform";
import { MicIcon, StopIcon } from "./icons";

const PHASE: Record<VoicePhase, { label: string; color: string; dot: string }> = {
  off: { label: "Voice off", color: "#a1a1aa", dot: "bg-zinc-400" },
  starting: { label: "Starting microphone…", color: "#a1a1aa", dot: "bg-zinc-400" },
  listening: { label: "Listening", color: "#6366f1", dot: "bg-indigo-500" },
  hearing: { label: "Hearing you", color: "#10b981", dot: "bg-emerald-500" },
  thinking: { label: "Thinking — speak to interrupt", color: "#f59e0b", dot: "bg-amber-500" },
  speaking: { label: "Speaking — talk to interrupt", color: "#8b5cf6", dot: "bg-violet-500" },
  error: { label: "Voice error", color: "#f43f5e", dot: "bg-rose-500" },
};

export function VoicePanel({ voice }: { voice: Voice }) {
  const p = PHASE[voice.phase];
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const recentlyInterrupted = voice.lastInterruptAt != null && voice.phase !== "speaking";

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight });
  }, [voice.lines, voice.interim, voice.assistantLive]);

  return (
    <section
      aria-label="Voice mode"
      className="rounded-2xl border border-zinc-200 bg-white/80 p-3 shadow-sm backdrop-blur dark:border-zinc-800 dark:bg-zinc-900/80"
    >
      <div className="flex items-center gap-2 text-xs font-medium text-zinc-600 dark:text-zinc-300">
        <span className="relative flex h-2.5 w-2.5">
          {voice.phase !== "off" && voice.phase !== "error" && (
            <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-60 ${p.dot}`} />
          )}
          <span className={`relative inline-flex h-2.5 w-2.5 rounded-full ${p.dot}`} />
        </span>
        <span aria-live="polite">{p.label}</span>
        {recentlyInterrupted && <span className="text-amber-600 dark:text-amber-400">· interrupted</span>}
        {(voice.phase === "speaking" || voice.phase === "thinking") && (
          <button
            type="button"
            onClick={voice.interrupt}
            className="ml-auto flex items-center gap-1 rounded-full bg-zinc-100 px-2.5 py-1 text-zinc-700 hover:bg-zinc-200 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
          >
            <StopIcon width={10} height={10} /> Stop
          </button>
        )}
      </div>

      <div className="mt-2">
        <Waveform analyser={voice.analyser} color={p.color} />
      </div>

      <div ref={scrollRef} className="mt-2 max-h-40 space-y-1.5 overflow-y-auto text-sm" aria-live="polite">
        {voice.lines.length === 0 && !voice.interim && !voice.assistantLive && (
          <p className="text-zinc-400">
            Say something like “Where is order ORD-1001?” Headphones work best: they stop the agent from hearing itself.
          </p>
        )}
        {voice.lines.map((l) => (
          <p key={l.id} className={l.role === "user" ? "text-zinc-800 dark:text-zinc-100" : "text-zinc-500 dark:text-zinc-400"}>
            <span className="mr-1.5 text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
              {l.role === "user" ? "You" : "Agent"}
            </span>
            {l.text}
            {l.interrupted && <span className="ml-1 text-xs text-amber-600 dark:text-amber-400">[interrupted]</span>}
          </p>
        ))}
        {voice.assistantLive && (
          <p className="text-violet-700 dark:text-violet-300">
            <span className="mr-1.5 text-[11px] font-semibold uppercase tracking-wide text-zinc-400">Agent</span>
            {voice.assistantLive}
          </p>
        )}
        {voice.interim && (
          <p className="italic text-emerald-700 dark:text-emerald-300">
            <MicIcon width={12} height={12} className="mr-1.5 inline -translate-y-px" />
            {voice.interim}
          </p>
        )}
      </div>
    </section>
  );
}
