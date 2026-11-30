"use client";

import { useEffect, useRef } from "react";

/** Live microphone waveform drawn from an AnalyserNode. Falls back to a flat line when idle. */
export function Waveform({ analyser, color, height = 72 }: { analyser: AnalyserNode | null; color: string; height?: number }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let raf = 0;
    const data = analyser ? new Uint8Array(analyser.fftSize) : null;

    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      // Mirrored bars: easier to read than a raw oscilloscope line at small sizes.
      const bars = Math.max(16, Math.floor(w / 6));
      const barW = w / bars;
      ctx.fillStyle = color;
      if (analyser && data) {
        analyser.getByteTimeDomainData(data);
        const step = Math.floor(data.length / bars);
        for (let i = 0; i < bars; i++) {
          let peak = 0;
          for (let j = 0; j < step; j++) peak = Math.max(peak, Math.abs(data[i * step + j] - 128) / 128);
          const amp = Math.min(1, peak * 2.2);
          const bh = Math.max(2, amp * (h - 6));
          ctx.globalAlpha = 0.35 + amp * 0.65;
          ctx.beginPath();
          ctx.roundRect(i * barW + 1, (h - bh) / 2, Math.max(1.5, barW - 2), bh, 2);
          ctx.fill();
        }
        raf = requestAnimationFrame(draw);
      } else {
        ctx.globalAlpha = 0.35;
        ctx.fillRect(0, h / 2 - 1, w, 2);
      }
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [analyser, color]);

  return <canvas ref={canvasRef} className="w-full" style={{ height }} aria-label="Microphone waveform" role="img" />;
}
