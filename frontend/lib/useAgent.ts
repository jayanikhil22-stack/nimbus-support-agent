"use client";

import { useCallback, useEffect, useReducer, useRef, useState, useSyncExternalStore } from "react";
import { readSSE } from "./sse";
import type { AgentEvent, ChatMessage, CustomerState, DemoCustomer, Health, Mode, Trace } from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const SESSION_KEY = "support-agent.session-id";

type Action =
  | { type: "reset"; messages: ChatMessage[] }
  | { type: "user"; id: string; text: string; mode: Mode }
  | { type: "assistant_start"; id: string; mode: Mode }
  | { type: "event"; id: string; ev: AgentEvent }
  | { type: "aborted"; id: string }
  | { type: "error"; id: string; message: string };

function updateMsg(state: ChatMessage[], id: string, fn: (m: ChatMessage) => ChatMessage) {
  return state.map((m) => (m.id === id ? fn(m) : m));
}

function reducer(state: ChatMessage[], a: Action): ChatMessage[] {
  switch (a.type) {
    case "reset":
      return a.messages;
    case "user":
      return [...state, { id: a.id, role: "user", mode: a.mode, text: a.text, status: "done", steps: [], tools: [] }];
    case "assistant_start":
      return [...state, { id: a.id, role: "assistant", mode: a.mode, text: "", status: "streaming", steps: [], tools: [] }];
    case "aborted":
      return updateMsg(state, a.id, (m) =>
        m.status === "streaming"
          ? { ...m, status: "aborted", steps: m.steps.map((s) => (s.status === "started" ? { ...s, status: "aborted" } : s)) }
          : m,
      );
    case "error":
      return updateMsg(state, a.id, (m) => ({ ...m, status: "error", error: a.message }));
    case "event":
      return updateMsg(state, a.id, (m) => applyEvent(m, a.ev));
  }
}

function applyEvent(m: ChatMessage, ev: AgentEvent): ChatMessage {
  switch (ev.event) {
    case "session":
      return { ...m, turnId: ev.data.turn_id };
    case "step": {
      const i = m.steps.findIndex((s) => s.id === ev.data.id);
      const steps = [...m.steps];
      if (i >= 0) steps[i] = { ...steps[i], ...ev.data };
      else steps.push(ev.data);
      return { ...m, steps };
    }
    case "retrieval":
      return { ...m, retrieval: ev.data };
    case "tool_call":
      return { ...m, tools: [...m.tools, ev.data] };
    case "tool_retry":
      return {
        ...m,
        tools: m.tools.map((t) =>
          t.id === ev.data.id && t.name === ev.data.name && t.result === undefined
            ? { ...t, retries: [...(t.retries ?? []), ev.data] }
            : t,
        ),
      };
    case "guardrail":
      return { ...m, guardrails: [...(m.guardrails ?? []), ev.data] };
    case "tool_result":
      return {
        ...m,
        tools: m.tools.map((t) => (t.id === ev.data.id && t.name === ev.data.name && t.result === undefined ? { ...t, ...ev.data } : t)),
      };
    case "token":
      return { ...m, text: m.text + ev.data.text };
    case "retry":
      return { ...m, retries: [...(m.retries ?? []), ev.data] };
    case "usage":
      return { ...m, model: ev.data.model };
    case "error":
      return { ...m, status: "error", error: ev.data.message };
    case "done":
      return { ...m, status: ev.data.status === "ok" ? "done" : m.status === "error" ? "error" : "aborted", metrics: ev.data };
    default:
      return m;
  }
}

// Session id lives in localStorage so text chat, voice mode and reloads all share it.
const sessionListeners = new Set<() => void>();
const newSessionId = () => crypto.randomUUID().replace(/-/g, "");
function readSessionId(): string {
  let id = localStorage.getItem(SESSION_KEY);
  if (!id) {
    id = newSessionId();
    localStorage.setItem(SESSION_KEY, id);
  }
  return id;
}
function writeSessionId(id: string) {
  localStorage.setItem(SESSION_KEY, id);
  sessionListeners.forEach((l) => l());
}
function subscribeSession(listener: () => void) {
  sessionListeners.add(listener);
  window.addEventListener("storage", listener);
  return () => {
    sessionListeners.delete(listener);
    window.removeEventListener("storage", listener);
  };
}

let counter = 0;
const uid = () => `${Date.now().toString(36)}-${(counter++).toString(36)}`;

export type SendOptions = { onEvent?: (ev: AgentEvent) => void };

export function useAgent() {
  const sessionId = useSyncExternalStore(subscribeSession, readSessionId, () => null);
  const [messages, dispatch] = useReducer(reducer, []);
  const [traces, setTraces] = useState<Trace[]>([]);
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [customer, setCustomer] = useState<CustomerState | null>(null);
  const [demoCustomers, setDemoCustomers] = useState<DemoCustomer[]>([]);
  const [chaos, setChaos] = useState(false);
  const chaosRef = useRef(false);
  useEffect(() => {
    chaosRef.current = chaos;
  }, [chaos]);
  const ctrlRef = useRef<AbortController | null>(null);
  const busyRef = useRef(false);

  const refreshTraces = useCallback(async (id: string) => {
    try {
      const res = await fetch(`${API_BASE}/sessions/${id}/traces`);
      if (res.ok) setTraces(await res.json());
      else if (res.status === 404) setTraces([]);
    } catch {
      /* backend down; health check reports it */
    }
  }, []);

  // Restore history + traces for the session, and check the backend.
  useEffect(() => {
    if (!sessionId) return;
    let cancelled = false;
    (async () => {
      try {
        const h = await fetch(`${API_BASE}/health`);
        if (!cancelled) {
          setHealth(await h.json());
          setBackendError(null);
        }
        fetch(`${API_BASE}/demo/customers`)
          .then((r) => (r.ok ? r.json() : []))
          .then((d) => !cancelled && setDemoCustomers(d))
          .catch(() => {});
      } catch {
        if (!cancelled) setBackendError(`Can't reach the backend at ${API_BASE}. Is it running?`);
        return;
      }
      const res = await fetch(`${API_BASE}/sessions/${sessionId}`);
      if (cancelled || !res.ok) return;
      const s: { messages: Array<{ role: "user" | "model"; text: string; mode: Mode }>; state?: CustomerState } = await res.json();
      setCustomer(s.state ?? null);
      dispatch({
        type: "reset",
        messages: s.messages.map((m) => ({
          id: uid(),
          role: m.role === "user" ? "user" : "assistant",
          mode: m.mode,
          text: m.text,
          status: "done",
          steps: [],
          tools: [],
        })),
      });
      refreshTraces(sessionId);
    })();
    return () => {
      cancelled = true;
    };
  }, [sessionId, refreshTraces]);

  const abort = useCallback(() => {
    ctrlRef.current?.abort();
  }, []);

  const send = useCallback(
    async (text: string, mode: Mode, opts: SendOptions = {}) => {
      if (!sessionId || !text.trim()) return;
      ctrlRef.current?.abort(); // one in-flight turn per session
      const asstId = uid();
      dispatch({ type: "user", id: uid(), text: text.trim(), mode });
      dispatch({ type: "assistant_start", id: asstId, mode });
      const ctrl = new AbortController();
      ctrlRef.current = ctrl;
      busyRef.current = true;
      setBusy(true);
      try {
        const res = await fetch(`${API_BASE}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
          body: JSON.stringify({ session_id: sessionId, message: text.trim(), mode, chaos: chaosRef.current }),
          signal: ctrl.signal,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
        for await (const ev of readSSE(res)) {
          dispatch({ type: "event", id: asstId, ev });
          opts.onEvent?.(ev);
          if (ev.event === "state") setCustomer(ev.data);
          if (ev.event === "trace") {
            const t = ev.data;
            setTraces((prev) => [...prev.filter((p) => p.turn_id !== t.turn_id), t]);
          }
        }
      } catch (e) {
        if (ctrl.signal.aborted) dispatch({ type: "aborted", id: asstId });
        else dispatch({ type: "error", id: asstId, message: e instanceof Error ? e.message : String(e) });
      } finally {
        if (ctrlRef.current === ctrl) {
          ctrlRef.current = null;
          busyRef.current = false;
          setBusy(false);
        }
        // Aborted turns never receive their trace over the stream; the server stores it, so pull it.
        if (ctrl.signal.aborted) setTimeout(() => refreshTraces(sessionId), 600);
      }
    },
    [sessionId, refreshTraces],
  );

  const newSession = useCallback(() => {
    ctrlRef.current?.abort();
    dispatch({ type: "reset", messages: [] });
    setTraces([]);
    setCustomer(null);
    writeSessionId(newSessionId());
  }, []);

  return {
    sessionId, messages, traces, busy, busyRef, health, backendError, send, abort, newSession, refreshTraces,
    customer, demoCustomers, chaos, setChaos,
  };
}

export type Agent = ReturnType<typeof useAgent>;
