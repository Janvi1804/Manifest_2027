"use client";

import React, { useState } from "react";
import type { CeremonyContext } from "@/types/manifest";

const MOOD_OPTIONS = [
  "Hopeful & Dreaming",
  "Calm & Grounded",
  "Overwhelmed / Tired",
  "Determined & Fired Up",
  "At a Crossroads",
];

interface PreCallQuestionnaireProps {
  initialContext: CeremonyContext;
  onSubmitAndStart: (ctx: CeremonyContext, email: string) => void;
  onSkip: () => void;
}

export default function PreCallQuestionnaire({
  initialContext,
  onSubmitAndStart,
  onSkip,
}: PreCallQuestionnaireProps) {
  const [name, setName] = useState(initialContext.user_name || "");
  const [email, setEmail] = useState("");
  const [mood, setMood] = useState(initialContext.current_mood || "");
  const [pride2026, setPride2026] = useState(initialContext.pride2026 || "");
  const [pride2027, setPride2027] = useState(initialContext.pride2027 || "");

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSubmitAndStart({
      user_name: name.trim(),
      preferred_language: "English",
      current_mood: mood || undefined,
      pride2026: pride2026.trim(),
      pride2027: pride2027.trim(),
      characterNameIdea: "",
      coreQualities: [],
    }, email.trim());
  };

  return (
    <form
      onSubmit={handleSubmit}
      className="bg-gradient-to-br from-white/95 to-slate-50/90 border border-slate-200/90 rounded-2xl p-5 md:p-6 space-y-4 shadow-sm"
    >
      <div className="flex items-center space-x-3 border-b border-slate-200/70 pb-3.5">
        <div className="w-10 h-10 rounded-2xl bg-gradient-to-tr from-cyan-400/20 via-blue-500/20 to-purple-600/20 border border-cyan-400/30 flex items-center justify-center text-cyan-600 font-outfit text-lg shadow-inner shrink-0">
          ✦
        </div>
        <div>
          <h2 className="font-outfit text-sm font-bold text-slate-800 tracking-tight">
            Before we chat
          </h2>
          <p className="text-[11px] text-slate-500 leading-snug">
            Share anything you already have in mind, or go straight into the conversation.
          </p>
        </div>
      </div>

      <div className="space-y-3.5 text-xs">
        <div>
          <label htmlFor="pre-call-name" className="block text-slate-700 font-semibold mb-1">
            What should Hero call you?
          </label>
          <input
            type="text"
            id="pre-call-name"
            autoComplete="given-name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Your name"
            required
            className="w-full bg-white border border-slate-200 rounded-xl px-3.5 py-2.5 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/10 font-medium"
          />
        </div>

        <div>
          <label htmlFor="pre-call-email" className="block text-slate-700 font-semibold mb-1">
            Email address <span className="text-slate-500 font-normal">(optional)</span>
          </label>
          <input
            id="pre-call-email"
            type="email"
            autoComplete="email"
            maxLength={254}
            aria-describedby="pre-call-email-help"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
            className="w-full bg-white border border-slate-200 rounded-xl px-3.5 py-2.5 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/10 font-medium"
          />
          <p id="pre-call-email-help" className="mt-1.5 text-[11px] text-slate-500">
            Use your email address to open a draft of your board summary at the end.
          </p>
        </div>

        <fieldset>
          <legend className="block text-slate-700 font-semibold mb-1.5">
            How are you feeling? <span className="text-slate-500 font-normal">(optional)</span>
          </legend>
          <div className="flex flex-wrap gap-1.5">
            {MOOD_OPTIONS.map((opt) => {
              const active = mood === opt;
              return (
                <button
                  key={opt}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setMood(active ? "" : opt)}
                  className={`px-3 py-1.5 rounded-full text-[11px] font-semibold border transition cursor-pointer ${
                    active
                      ? "bg-gradient-to-r from-cyan-500 to-purple-600 text-white border-transparent shadow-xs"
                      : "bg-white text-slate-600 border-slate-200 hover:border-cyan-400/60"
                  }`}
                >
                  {opt}
                </button>
              );
            })}
          </div>
        </fieldset>

        <div>
          <label htmlFor="pre-call-2026" className="block text-slate-700 font-semibold mb-1">
            Something you&apos;re proud of from 2026{" "}
            <span className="text-slate-400 font-normal">(optional)</span>
          </label>
          <input
            type="text"
            id="pre-call-2026"
            value={pride2026}
            onChange={(e) => setPride2026(e.target.value)}
            placeholder="Big or quiet — e.g. staying strong, launching my work..."
            className="w-full bg-white border border-slate-200 rounded-xl px-3.5 py-2.5 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/10 font-medium"
          />
        </div>

        <div>
          <label htmlFor="pre-call-2027" className="block text-slate-700 font-semibold mb-1">
            Something you&apos;d like for 2027{" "}
            <span className="text-slate-400 font-normal">(optional)</span>
          </label>
          <input
            type="text"
            id="pre-call-2027"
            value={pride2027}
            onChange={(e) => setPride2027(e.target.value)}
            placeholder="e.g. Creative freedom, calm mornings, my own company..."
            className="w-full bg-white border border-slate-200 rounded-xl px-3.5 py-2.5 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/10 font-medium"
          />
        </div>
      </div>

      <div className="pt-2 flex flex-col-reverse sm:flex-row items-center justify-between gap-2">
        <button
          type="button"
          onClick={onSkip}
          className="w-full sm:w-auto text-slate-500 hover:text-slate-800 font-semibold px-4 py-2 rounded-xl text-xs transition cursor-pointer"
        >
          Skip and chat
        </button>
        <button
          type="submit"
          className="w-full sm:w-auto bg-gradient-to-r from-cyan-500 via-blue-600 to-purple-600 hover:opacity-95 text-white font-bold px-6 py-2.5 rounded-xl text-xs shadow-md shadow-blue-500/20 transition transform hover:scale-[1.01] active:scale-95 cursor-pointer"
        >
          Chat with Hero
        </button>
      </div>
    </form>
  );
}
