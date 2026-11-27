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
  onSubmitAndStart: (ctx: CeremonyContext) => void;
}

export default function PreCallQuestionnaire({
  initialContext,
  onSubmitAndStart,
}: PreCallQuestionnaireProps) {
  const [name, setName] = useState(initialContext.user_name || "");
  const [mood, setMood] = useState(
    initialContext.current_mood || "Hopeful & Dreaming"
  );
  const [pride2026, setPride2026] = useState(initialContext.pride2026 || "");
  const [pride2027, setPride2027] = useState(initialContext.pride2027 || "");
  const [characterTitle, setCharacterTitle] = useState(
    initialContext.characterNameIdea || ""
  );
  const [qualitiesText, setQualitiesText] = useState(
    initialContext.coreQualities?.join(", ") || ""
  );

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsedQualities = qualitiesText
      .split(",")
      .map((q) => q.trim())
      .filter(Boolean);

    onSubmitAndStart({
      user_name: name.trim(),
      preferred_language: "English",
      current_mood: mood,
      pride2026: pride2026.trim(),
      pride2027: pride2027.trim(),
      characterNameIdea: characterTitle.trim(),
      coreQualities: parsedQualities,
    });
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
            Pre-Call Mirror Questionnaire
          </h2>
          <p className="text-[11px] text-slate-500 leading-snug">
            Share a little context so Hero can welcome you personally and guide
            your 2027 ceremony.
          </p>
        </div>
      </div>

      <div className="space-y-3.5 text-xs">
        {/* 1. Name */}
        <div>
          <label className="block text-slate-700 font-semibold mb-1">
            1. What should Hero call you?
          </label>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Your first name (e.g. Janvi)"
            required
            className="w-full bg-white border border-slate-200 rounded-xl px-3.5 py-2 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/10 font-medium"
          />
        </div>

        {/* 2. Current Mood */}
        <div>
          <label className="block text-slate-700 font-semibold mb-1.5">
            2. How are you feeling right now?
          </label>
          <div className="flex flex-wrap gap-1.5">
            {MOOD_OPTIONS.map((opt) => {
              const active = mood === opt;
              return (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setMood(opt)}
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
        </div>

        {/* 3. 2026 Pride */}
        <div>
          <label className="block text-slate-700 font-semibold mb-1">
            3. What is one thing in 2026 you&apos;re proudest of?
          </label>
          <input
            type="text"
            value={pride2026}
            onChange={(e) => setPride2026(e.target.value)}
            placeholder="e.g. Staying resilient, launching my project, setting boundaries..."
            className="w-full bg-white border border-slate-200 rounded-xl px-3.5 py-2 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/10 font-medium"
          />
        </div>

        {/* 4. 2027 Dream */}
        <div>
          <label className="block text-slate-700 font-semibold mb-1">
            4. What is your biggest dream or shift for 2027?
          </label>
          <input
            type="text"
            value={pride2027}
            onChange={(e) => setPride2027(e.target.value)}
            placeholder="e.g. Full creative freedom, peaceful coastal studio, scaling my work..."
            className="w-full bg-white border border-slate-200 rounded-xl px-3.5 py-2 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/10 font-medium"
          />
        </div>

        {/* 5. Optional Character & Qualities */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          <div>
            <label className="block text-slate-600 font-medium mb-1">
              5. 2027 Character Title{" "}
              <span className="text-slate-400">(optional)</span>
            </label>
            <input
              type="text"
              value={characterTitle}
              onChange={(e) => setCharacterTitle(e.target.value)}
              placeholder="e.g. The Sovereign Creator"
              className="w-full bg-white border border-slate-200 rounded-xl px-3 py-2 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 font-medium"
            />
          </div>
          <div>
            <label className="block text-slate-600 font-medium mb-1">
              Core Qualities{" "}
              <span className="text-slate-400">(optional)</span>
            </label>
            <input
              type="text"
              value={qualitiesText}
              onChange={(e) => setQualitiesText(e.target.value)}
              placeholder="e.g. Calm, Bold, Consistent"
              className="w-full bg-white border border-slate-200 rounded-xl px-3 py-2 text-slate-800 placeholder-slate-400 focus:outline-none focus:border-cyan-500 font-medium"
            />
          </div>
        </div>
      </div>

      <div className="pt-2 flex items-center justify-between gap-3">
        <span className="text-[11px] text-slate-400 font-medium">
          Hero will greet you with this context
        </span>
        <button
          type="submit"
          className="bg-gradient-to-r from-cyan-500 via-blue-600 to-purple-600 hover:opacity-95 text-white font-bold px-5 py-2.5 rounded-xl text-xs shadow-md shadow-blue-500/20 transition transform hover:scale-[1.02] active:scale-95 cursor-pointer"
        >
          Begin Mirror Call ✦
        </button>
      </div>
    </form>
  );
}
