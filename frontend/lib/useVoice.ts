"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { Agent } from "./useAgent";
import type { AgentEvent } from "./types";

/*
 * Voice mode, built on browser APIs only:
 *   - getUserMedia + AnalyserNode  -> waveform + a simple energy VAD
 *   - SpeechRecognition (Chrome/Edge/Safari) -> live interim + final transcripts
 *   - speechSynthesis -> speaks the reply sentence by sentence while it is still streaming
 *
 * Barge-in: while the agent is thinking or speaking, if the user starts talking (non-echo
 * interim transcript, backed by VAD energy), we cancel speech and abort the /chat request.
 * The backend sees the disconnect and stores the turn as "aborted".
 *
 * Voice turns go through the same useAgent().send(), so they share the chat's session_id.
 */

export type VoicePhase = "off" | "starting" | "listening" | "hearing" | "thinking" | "speaking" | "error";

// Minimal typings for the Web Speech API (not in lib.dom for all TS versions).
interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: { transcript: string };
}
interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}
interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start(): void;
  stop(): void;
  abort(): void;
  onresult: ((e: SpeechRecognitionEventLike) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  onspeechstart: (() => void) | null;
}
type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

function getRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as { SpeechRecognition?: SpeechRecognitionCtor; webkitSpeechRecognition?: SpeechRecognitionCtor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

// Speech recognition writes numbers as digits ("six" -> "6") while the agent's text may spell them out
// ("twenty-six"), so normalise number words to digits before comparing transcripts with what was said.
const NUMBER_WORDS: Record<string, string> = Object.fromEntries([
  ..."zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
    .split(" ")
    .map((w, i) => [w, String(i)]),
  ...["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"].map((w, i) => [w, String((i + 2) * 10)]),
  ["hundred", "100"],
  ["thousand", "1000"],
]);

const words = (s: string) =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9'\s]/g, " ")
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => NUMBER_WORDS[w] ?? w);

// Utterances that mean "stop talking": they interrupt the agent and are never sent as a question.
const STOP_COMMAND =
  /^(?:(?:hey|ok|okay|no|um|uh|please|oh)\s+)*(?:stop|wait|cancel|pause|hold on|hang on|never ?mind|be quiet|quiet|shut up|enough|that's enough)(?:\s+(?:it|that|now|please|talking|there|a (?:sec|second|moment)))*$/;
export const isStopCommand = (text: string) => STOP_COMMAND.test(words(text).join(" "));

export interface VoiceTranscriptLine {
  id: number;
  role: "user" | "assistant";
  text: string;
  interrupted?: boolean;
}

export function useVoice(agent: Agent) {
  const [enabled, setEnabled] = useState(false);
  const [starting, setStarting] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [interim, setInterim] = useState("");
  const [assistantLive, setAssistantLive] = useState("");
  const [lines, setLines] = useState<VoiceTranscriptLine[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
  const [lastInterruptAt, setLastInterruptAt] = useState<number | null>(null);

  const agentRef = useRef(agent);
  useEffect(() => {
    agentRef.current = agent;
  });

  const enabledRef = useRef(false);
  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const recRef = useRef<SpeechRecognitionLike | null>(null);
  const rafRef = useRef<number | null>(null);
  const vadActiveRef = useRef(false);
  const pendingUtterances = useRef(0);
  const sentenceBuf = useRef("");
  const spokenText = useRef(""); // everything the agent has said/streamed this turn (echo filter)
  const turnRef = useRef(0); // increments per voice turn; stale callbacks compare against it
  const bargedRef = useRef(false);
  const lineId = useRef(0);
  const liveRef = useRef(""); // assistant text streamed so far this turn
  const voiceTurnActive = useRef(false); // a voice turn is streaming or being spoken

  const setLive = (text: string) => {
    liveRef.current = text;
    setAssistantLive(text);
  };
  const addLine = (line: Omit<VoiceTranscriptLine, "id">) =>
    setLines((l) => [...l.slice(-49), { id: ++lineId.current, ...line }]);

  const isBusy = () => agentRef.current.busyRef.current || pendingUtterances.current > 0;

  // ---------------------------------------------------------------- TTS
  const speakSentence = useCallback((text: string) => {
    const clean = text.replace(/[*_`#>]/g, "").trim();
    if (!clean || !("speechSynthesis" in window)) return;
    const u = new SpeechSynthesisUtterance(clean);
    u.rate = 1.05;
    const voice = speechSynthesis.getVoices().find((v) => v.lang.startsWith("en") && /natural|google|samantha|aria|jenny/i.test(v.name));
    if (voice) u.voice = voice;
    const turn = turnRef.current;
    const finish = () => {
      if (turn !== turnRef.current) return;
      pendingUtterances.current = Math.max(0, pendingUtterances.current - 1);
      if (pendingUtterances.current === 0) setSpeaking(false);
    };
    u.onend = finish;
    u.onerror = finish;
    pendingUtterances.current += 1;
    setSpeaking(true);
    speechSynthesis.speak(u);
  }, []);

  const pushToken = useCallback(
    (token: string) => {
      sentenceBuf.current += token;
      spokenText.current += token;
      // Speak each complete sentence as soon as it arrives (lower perceived latency than waiting for the full reply).
      let m: RegExpMatchArray | null;
      while ((m = sentenceBuf.current.match(/^([\s\S]*?[.!?])(\s+)/))) {
        speakSentence(m[1]);
        sentenceBuf.current = sentenceBuf.current.slice(m[0].length);
      }
    },
    [speakSentence],
  );

  const flushSpeech = useCallback(() => {
    if (sentenceBuf.current.trim()) speakSentence(sentenceBuf.current);
    sentenceBuf.current = "";
  }, [speakSentence]);

  const cancelSpeech = useCallback(() => {
    turnRef.current += 1;
    pendingUtterances.current = 0;
    sentenceBuf.current = "";
    if (typeof window !== "undefined" && "speechSynthesis" in window) speechSynthesis.cancel();
    setSpeaking(false);
  }, []);

  // ---------------------------------------------------------------- interruption
  const interrupt = useCallback(() => {
    const streaming = agentRef.current.busyRef.current;
    const wasSpeaking = pendingUtterances.current > 0;
    cancelSpeech();
    agentRef.current.abort();
    // Only voice-mode turns belong in the voice transcript (Esc/Stop also interrupts text turns).
    if (enabledRef.current && voiceTurnActive.current && streaming) {
      setLastInterruptAt(Date.now());
      addLine({ role: "assistant", text: liveRef.current || "…", interrupted: true });
    } else if (enabledRef.current && wasSpeaking) {
      // reply had finished streaming but was still being read out: flag its transcript line
      setLastInterruptAt(Date.now());
      setLines((l) => {
        const i = l.findLastIndex((x) => x.role === "assistant");
        return i < 0 ? l : l.map((x, j) => (j === i ? { ...x, interrupted: true } : x));
      });
    }
    voiceTurnActive.current = false;
    setLive("");
  }, [cancelSpeech]);

  const isEcho = (text: string) => {
    const w = words(text);
    if (!w.length) return true;
    const said = new Set(words(spokenText.current));
    if (!said.size) return false;
    const overlap = w.filter((x) => said.has(x)).length / w.length;
    return overlap >= 0.8;
  };

  const maybeBargeIn = (interimText: string) => {
    if (!isBusy() || bargedRef.current) return;
    if (isEcho(interimText)) return;
    const n = words(interimText).length;
    if (n >= 2 || (n >= 1 && vadActiveRef.current) || isStopCommand(interimText)) {
      bargedRef.current = true;
      interrupt();
    }
  };

  // ---------------------------------------------------------------- a voice turn
  const runTurn = useCallback(
    (text: string) => {
      if (isBusy()) interrupt();
      cancelSpeech();
      const turn = turnRef.current;
      bargedRef.current = false;
      setLastInterruptAt(null);
      spokenText.current = "";
      setLive("");
      addLine({ role: "user", text });
      voiceTurnActive.current = true;
      void agentRef.current.send(text, "voice", {
        onEvent: (ev: AgentEvent) => {
          if (turn !== turnRef.current) return; // superseded by an interruption
          if (ev.event === "token") {
            pushToken(ev.data.text);
            setLive(liveRef.current + ev.data.text);
          } else if (ev.event === "done" || ev.event === "error") {
            voiceTurnActive.current = false;
            flushSpeech();
            if (ev.event === "error") {
              addLine({ role: "assistant", text: `Sorry, something went wrong: ${ev.data.message}` });
              speakSentence("Sorry, something went wrong.");
            } else if (liveRef.current) {
              addLine({ role: "assistant", text: liveRef.current });
            }
            setLive("");
          }
        },
      });
    },
     
    [cancelSpeech, flushSpeech, interrupt, pushToken, speakSentence],
  );

  // ---------------------------------------------------------------- start / stop
  const stop = useCallback(() => {
    enabledRef.current = false;
    setEnabled(false);
    setInterim("");
    interrupt();
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    try {
      recRef.current?.abort();
    } catch {}
    recRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    void ctxRef.current?.close();
    ctxRef.current = null;
    setAnalyser(null);
  }, [interrupt]);

  const start = useCallback(async () => {
    setError(null);
    const Ctor = getRecognitionCtor();
    if (!Ctor) {
      setError("Speech recognition isn't available in this browser. Use Chrome or Edge for voice mode.");
      return;
    }
    setStarting(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      streamRef.current = stream;
      const ctx = new AudioContext();
      ctxRef.current = ctx;
      const node = ctx.createAnalyser();
      node.fftSize = 2048;
      node.smoothingTimeConstant = 0.6;
      ctx.createMediaStreamSource(stream).connect(node);
      setAnalyser(node);

      // Energy VAD with an adaptive noise floor.
      const buf = new Float32Array(node.fftSize);
      let floor = 0.01;
      let aboveSince: number | null = null;
      const loop = () => {
        node.getFloatTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
        const rms = Math.sqrt(sum / buf.length);
        const threshold = Math.max(0.02, floor * 3);
        const now = performance.now();
        if (rms > threshold) {
          aboveSince ??= now;
          vadActiveRef.current = now - aboveSince > 120;
        } else {
          aboveSince = null;
          vadActiveRef.current = false;
          floor = floor * 0.98 + rms * 0.02;
        }
        rafRef.current = requestAnimationFrame(loop);
      };
      rafRef.current = requestAnimationFrame(loop);

      const rec = new Ctor();
      rec.continuous = true;
      rec.interimResults = true;
      rec.lang = "en-US";
      rec.onresult = (e) => {
        let interimText = "";
        let finalText = "";
        for (let i = e.resultIndex; i < e.results.length; i++) {
          const r = e.results[i];
          if (r.isFinal) finalText += r[0].transcript;
          else interimText += r[0].transcript;
        }
        if (interimText.trim()) {
          setInterim(interimText);
          maybeBargeIn(interimText);
        }
        if (finalText.trim()) {
          setInterim("");
          if (isStopCommand(finalText)) {
            // "stop", "hey wait", "never mind"…: interrupt only, never ask the agent about it
            interrupt();
            addLine({ role: "user", text: finalText.trim() });
            return;
          }
          if (isBusy() && isEcho(finalText) && !bargedRef.current) return; // our own TTS picked up by the mic
          if (isBusy() && !/[a-z]/i.test(finalText)) return; // bare numbers/noise while the agent talks: almost always echo
          runTurn(finalText.trim());
        }
      };
      rec.onerror = (e) => {
        if (e.error === "not-allowed" || e.error === "service-not-allowed" || e.error === "audio-capture") {
          setError(`Microphone/speech error: ${e.error}`);
          stop();
        }
        // "no-speech", "aborted", "network" are transient; onend restarts recognition.
      };
      rec.onend = () => {
        if (enabledRef.current) {
          try {
            rec.start();
          } catch {}
        }
      };
      recRef.current = rec;
      enabledRef.current = true;
      setEnabled(true);
      rec.start();
      if (ctx.state === "suspended") await ctx.resume();
    } catch (e) {
      setError(e instanceof Error ? `Could not start the microphone: ${e.message}` : "Could not start the microphone");
      stop();
    } finally {
      setStarting(false);
    }
    // maybeBargeIn / isEcho / runTurn read refs only, so a stale closure is fine here.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runTurn, stop]);

  const toggle = useCallback(() => (enabledRef.current ? stop() : void start()), [start, stop]);

  useEffect(() => () => stop(), [stop]);

  const phase: VoicePhase = error
    ? "error"
    : !enabled
      ? starting
        ? "starting"
        : "off"
      : speaking
        ? "speaking"
        : agent.busy
          ? "thinking"
          : interim
            ? "hearing"
            : "listening";

  return {
    enabled,
    phase,
    speaking,
    interim,
    assistantLive,
    lines,
    error,
    analyser,
    lastInterruptAt,
    toggle,
    interrupt,
    clearError: () => setError(null),
  };
}

export type Voice = ReturnType<typeof useVoice>;
