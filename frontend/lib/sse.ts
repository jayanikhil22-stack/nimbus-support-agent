import type { AgentEvent } from "./types";

/**
 * Parse a text/event-stream body from a fetch() Response.
 * (EventSource can't POST, so we read the stream ourselves.)
 */
export async function* readSSE(res: Response): AsyncGenerator<AgentEvent> {
  if (!res.body) throw new Error("Response has no body");
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += value.replace(/\r\n/g, "\n");
      let idx: number;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        let event = "message";
        const data: string[] = [];
        for (const line of raw.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        }
        if (data.length) yield { event, data: JSON.parse(data.join("\n")) } as AgentEvent;
      }
    }
  } finally {
    reader.releaseLock();
  }
}
