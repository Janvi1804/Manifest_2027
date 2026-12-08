"use client";

import { useEffect, useRef, useState } from "react";
import type { CeremonyContext } from "@/types/manifest";

const cards = [
  { key: "name", year: "2026", caption: "Before we begin", prompt: "What should we call you?" },
  { key: "beginning", year: "2026", caption: "The beginning", prompt: "How did your 2026 begin?" },
  { key: "before_pride", year: "2026", caption: "January–June", prompt: "What’s one moment you’re proud of?", pride: true },
  { key: "before_gratitude", year: "2026", caption: "January–June", prompt: "Who are you thankful to?" },
  { key: "after_pride", year: "2026", caption: "August–December", prompt: "What’s one moment you’re proud of?", pride: true },
  { key: "after_gratitude", year: "2026", caption: "August–December", prompt: "Who are you thankful to?" },
  { key: "july", year: "2026", caption: "July", prompt: "And what happened in July?" },
  { key: "ritual", year: "2026", caption: "Looking back", prompt: "What’s a ritual you actually practise that carried you through?" },
  { key: "gift", year: "2026", caption: "Year’s end", prompt: "What’s the big gift 2026 is handing you?" },
  { key: "dream", year: "2027", caption: "Looking ahead", prompt: "What’s your 2027 dream?" },
  { key: "quote", prompt: "Begin it now" },
  { key: "journey", prompt: "Manifesting 2027 now" },
  { key: "roar", year: "2027", caption: "The Roar", prompt: "Say your 2027 dream like a speech." },
] as const;

type Stage = "idle" | "requesting" | "recording" | "transcribing";

function spokenName(text: string) {
  return text.replace(/^(?:(?:hi|hey|hello)[,!.]?\s+)?(?:my name is |call me |i['’]m |i am )/i, "")
    .replace(/[.!?]+$/, "").replace(/\s+/g, " ").trim().slice(0, 60);
}

export default function VoicePriming({ onStart, error }: {
  onStart: (context: CeremonyContext) => Promise<void>;
  error: string;
}) {
  const [step, setStep] = useState(0);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [draft, setDraft] = useState("");
  const [typing, setTyping] = useState(false);
  const [status, setStatus] = useState<Stage>("idle");
  const [fault, setFault] = useState("");
  const [julyRevealed, setJulyRevealed] = useState(false);
  const [alternative, setAlternative] = useState(false);
  const [pauseDone, setPauseDone] = useState(false);
  const [starting, setStarting] = useState(false);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const operationRef = useRef(0);
  const requestRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);
  const promptRef = useRef<HTMLHeadingElement | null>(null);
  const answerRef = useRef<HTMLTextAreaElement | null>(null);
  const card = cards[step];
  const isRoar = card.key === "roar";
  let prompt: string = card.prompt;
  if (card.key === "july" && julyRevealed) prompt = "Let’s turn the page.";
  if (isRoar && typing) prompt = "Write your 2027 dream as a speech.";
  const answer = draft.trim();
  const hasAnswer = Boolean(card.key === "name" ? spokenName(answer) : answer);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      operationRef.current++;
      requestRef.current?.abort();
      if (timerRef.current) clearTimeout(timerRef.current);
      if (recorderRef.current?.state === "recording") recorderRef.current.stop();
      streamRef.current?.getTracks().forEach(track => track.stop());
    };
  }, []);

  useEffect(() => {
    if (!isRoar || !answer || typing || status !== "idle") return;
    const timer = setTimeout(() => setPauseDone(true), 2500);
    return () => clearTimeout(timer);
  }, [isRoar, answer, typing, status]);

  useEffect(() => {
    promptRef.current?.focus();
  }, [step, julyRevealed]);

  useEffect(() => {
    if (typing) answerRef.current?.focus();
  }, [typing]);

  function stopRecording() {
    if (timerRef.current) clearTimeout(timerRef.current);
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
  }

  async function record() {
    if (status !== "idle") return;
    const operation = ++operationRef.current;
    setFault("");
    setPauseDone(false);
    setStatus("requesting");
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        throw new Error("unsupported");
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (operation !== operationRef.current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      streamRef.current = stream;
      const mimeType = ["audio/webm;codecs=opus", "audio/mp4", "audio/webm"]
        .find(type => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      recorderRef.current = recorder;
      const chunks: Blob[] = [];
      recorder.ondataavailable = event => {
        if (event.data.size) chunks.push(event.data);
      };
      recorder.onerror = () => {
        if (operation !== operationRef.current) return;
        operationRef.current++;
        if (timerRef.current) clearTimeout(timerRef.current);
        stream.getTracks().forEach(track => track.stop());
        setStatus("idle");
        setFault("The recording stopped unexpectedly. Try recording again.");
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach(track => track.stop());
        if (operation !== operationRef.current) return;
        setStatus("transcribing");
        const controller = new AbortController();
        requestRef.current = controller;
        const timeout = setTimeout(() => controller.abort(), 20000);
        try {
          const audioType = recorder.mimeType || chunks[0]?.type || "audio/webm";
          const response = await fetch("/api/stt", {
            method: "POST",
            headers: { "Content-Type": audioType },
            body: new Blob(chunks, { type: audioType }),
            signal: controller.signal,
          });
          if (!response.ok) throw new Error("transcription");
          const data = await response.json();
          if (!data.success || typeof data.text !== "string") throw new Error("transcription");
          const text = data.text.trim().slice(0, isRoar ? 2400 : 800);
          if (operation !== operationRef.current) return;
          if (!text || (card.key === "name" && !spokenName(text))) {
            setFault("We didn’t catch that. Try recording again.");
          } else {
            setDraft(text);
          }
        } catch {
          if (operation === operationRef.current) setFault("We couldn’t transcribe that note. Try recording again.");
        } finally {
          clearTimeout(timeout);
          if (operation === operationRef.current) setStatus("idle");
        }
      };
      recorder.start();
      setStatus("recording");
      timerRef.current = setTimeout(stopRecording, isRoar ? 90000 : 45000);
    } catch {
      streamRef.current?.getTracks().forEach(track => track.stop());
      if (operation !== operationRef.current) return;
      setStatus("idle");
      setFault("Allow microphone access in your browser, then try again.");
    }
  }

  function next(transcript?: string) {
    if (transcript) setAnswers(previous => ({ ...previous, [card.key]: transcript }));
    setDraft("");
    setFault("");
    setAlternative(false);
    setStep(current => current + 1);
  }

  async function beginCall() {
    setStarting(true);
    try {
      await onStart({
        user_name: spokenName(answers.name),
        preferred_language: "English",
        characterNameIdea: "",
        pride2026: answers.after_pride || answers.before_pride,
        pride2027: answers.dream,
        coreQualities: [],
        priming: Object.fromEntries(Object.entries(answers).filter(([key]) => key !== "name")),
        roar: answer,
      });
    } finally {
      if (mountedRef.current) setStarting(false);
    }
  }

  const isVoiceCard = !["july", "quote", "journey"].includes(card.key);
  const sunrise = isRoar || card.key === "journey";
  const calendar = "year" in card ? card : null;
  const button = `rounded-full px-6 py-3 text-sm font-semibold transition disabled:opacity-50 ${
    calendar ? "bg-[#2b2036] text-[#fff7e8] hover:bg-[#493754]" : "bg-amber-100 text-slate-950 hover:bg-white"
  }`;
  const secondary = "rounded-full border border-[#755d76] px-5 py-2.5 text-sm text-[#3f2d4b] transition hover:bg-[#e9ded8] disabled:opacity-50";

  return (
    <main className={`relative isolate grid h-dvh place-items-center overflow-y-auto overflow-x-hidden px-5 py-12 text-white ${
      sunrise
        ? "bg-[radial-gradient(ellipse_at_50%_65%,#a65e48_0%,#3b314c_38%,#0b1225_80%)]"
        : "bg-[radial-gradient(ellipse_at_50%_20%,#303247_0%,#121525_38%,#070911_82%)]"
    }`}>
      {sunrise && (
        <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 bottom-0 -z-10 h-[30vh] overflow-hidden border-t border-orange-200/25 bg-slate-950/75">
          <span className="absolute left-[calc(50%-1.6rem)] top-5 h-18 w-10 rounded-t-full bg-slate-950 motion-safe:animate-[manifest-merge-left_2s_ease-out_forwards]" />
          <span className="absolute left-[calc(50%-0.9rem)] top-5 h-18 w-10 rounded-t-full bg-slate-950 motion-safe:animate-[manifest-merge-right_2s_ease-out_forwards]" />
        </div>
      )}
      <section className={`w-full text-center ${
        calendar ? "priming-calendar max-w-lg" : "max-w-xl rounded-3xl border border-white/15 bg-slate-950/35 p-7 shadow-2xl backdrop-blur sm:p-12"
      }`} aria-label="Manifest 2027 priming">
        {calendar && (
          <div className="priming-calendar-binding" aria-hidden="true">
            <span />
            <span />
          </div>
        )}
        <div key={card.key === "july" && julyRevealed ? "july-reveal" : card.key}
          className={calendar ? "priming-calendar-page" : "motion-safe:animate-[manifest-reveal_550ms_ease-out]"}
          data-priming-card={card.key}>
          {calendar && (
            <header className="priming-calendar-date">
              <span>{calendar.caption}</span>
              <span>{calendar.year}</span>
            </header>
          )}
          <div className={calendar ? "px-6 pb-8 pt-10 sm:px-12 sm:pb-11 sm:pt-12" : undefined}>
            {card.key === "quote" ? (
              <>
                <blockquote className="mx-auto max-w-md font-outfit text-2xl leading-snug sm:text-3xl">
                  Whatever you can do, or dream you can do, begin it. Boldness has genius, power, magic in it. Begin it now.
                </blockquote>
                <p className="mt-5 text-sm text-amber-100/90">Adapted from John Anster’s translation of Goethe’s Faust</p>
                <button type="button" className={`mt-8 ${button}`} onClick={() => next()}>Begin</button>
              </>
            ) : (
              <>
                <h1 ref={promptRef} tabIndex={-1} className="font-outfit text-3xl leading-tight focus:outline-none sm:text-4xl">
                  {prompt}
                </h1>
                {card.key === "july" && (
                  <>
                    {julyRevealed && <p className="mt-5 text-[#574359]">A whole month in one breath? We’ll let July keep its secrets.</p>}
                    <button type="button" className={`mt-7 ${button}`} onClick={() => julyRevealed ? next() : setJulyRevealed(true)}>
                      {julyRevealed ? "Continue" : "Turn the card"}
                    </button>
                  </>
                )}
                {card.key === "journey" && (
                  <>
                    <p className="mt-6 text-slate-200">From the end of 2026, back through the year, then towards the life you want in 2027.</p>
                    <ol className="mt-5 flex flex-wrap justify-center gap-3 text-sm text-amber-100">
                      {["December", "After July", "Before July", "The beginning", "2027"].map((point, index) => (
                        <li key={point} className="motion-safe:animate-[manifest-reveal_650ms_ease-out_both]" style={{ animationDelay: `${index * 180}ms` }}>{point}</li>
                      ))}
                    </ol>
                    <button type="button" className={`mt-8 ${button}`} onClick={() => next()}>Step into 2027</button>
                  </>
                )}
                {isVoiceCard && (
                  <>
                    {isRoar && <p className="mt-5 text-[#574359]">Share what you want, why it matters, and who you’re becoming. Give yourself a moment when you’re done.</p>}
                    {"pride" in card && (
                      alternative ? <p className="mt-5 text-[#574359]">A moment of bliss, a moment that made you happy, or a moment you felt free.</p>
                        : <button type="button" className="mt-4 text-sm underline underline-offset-4" onClick={() => setAlternative(true)}>Try a different prompt</button>
                    )}
                    {typing ? (
                      <div className="mt-5 text-left">
                        <label htmlFor="priming-answer" className="sr-only">Your answer</label>
                        <textarea
                          id="priming-answer"
                          ref={answerRef}
                          rows={card.key === "name" ? 1 : isRoar ? 5 : 3}
                          maxLength={card.key === "name" ? 60 : isRoar ? 2400 : 800}
                          placeholder={card.key === "name" ? "Your name" : "Type your answer"}
                          value={draft}
                          onChange={event => setDraft(event.target.value)}
                          disabled={starting}
                          className="block w-full resize-y rounded-xl border border-[#b8a2a6] bg-white/70 px-4 py-3 text-[#30223a] placeholder:text-[#68566b] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#755d76]"
                        />
                      </div>
                    ) : draft && <blockquote className="mt-5 max-h-48 overflow-y-auto rounded-xl border border-[#d9c8c1] bg-[#efe3da] px-4 py-3 text-[#3f2d4b]">{draft}</blockquote>}
                    <div className="mt-7 flex flex-wrap justify-center gap-3">
                      {!typing && (status === "recording" ? (
                        <button type="button" className={button} onClick={stopRecording}>Stop recording</button>
                      ) : (
                        <button type="button" className={draft ? secondary : button} onClick={() => void record()} disabled={status !== "idle" || starting}>
                          {status === "requesting" ? "Waiting for microphone…" : status === "transcribing" ? "Transcribing…" : draft ? "Record again" : "Tap to record"}
                        </button>
                      ))}
                      {(typing || hasAnswer) && (
                        <button type="button" className={button} disabled={!hasAnswer || starting || status !== "idle" || (isRoar && !typing && !pauseDone)}
                          onClick={() => isRoar ? void beginCall() : next(answer)}>
                          {isRoar ? (starting ? "Opening…" : "Meet Hero") : "Continue"}
                        </button>
                      )}
                      <button type="button" className={secondary} disabled={status !== "idle" || starting} onClick={() => {
                        setFault("");
                        setTyping(!typing);
                      }}>
                        {typing ? "Record instead" : "Type instead"}
                      </button>
                    </div>
                    {isRoar && hasAnswer && <p className="mt-4 text-xs text-[#574359]">Your final vision board can be viewed by anyone with its link.</p>}
                  </>
                )}
              </>
            )}
            {(fault || error) && <p role="alert" className={`mt-5 text-sm ${calendar ? "text-rose-800" : "text-rose-200"}`}>{fault || error}</p>}
          </div>
        </div>
      </section>
    </main>
  );
}
