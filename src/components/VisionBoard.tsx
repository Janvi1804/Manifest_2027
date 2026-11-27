"use client";

import React, { useState } from "react";
import type { ManifestationBoardData } from "@/types/manifest";

interface ThemeVisual {
  title: string;
  subtitle: string;
  imageUrl: string;
  gradient: string;
}

const VISION_THEME_MAP: Record<string, ThemeVisual> = {
  ocean: {
    title: "Coastal Clarity",
    subtitle: "Wide horizons & unhurried breath",
    imageUrl:
      "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=700&q=80",
    gradient: "from-cyan-500/80 to-blue-700/80",
  },
  studio: {
    title: "Creative Sanctuary",
    subtitle: "Building work that feels like you",
    imageUrl:
      "https://images.unsplash.com/photo-1497366216548-37526070297c?auto=format&fit=crop&w=700&q=80",
    gradient: "from-indigo-500/80 to-purple-700/80",
  },
  mountain: {
    title: "Sovereign Heights",
    subtitle: "Perspective, freedom & resilience",
    imageUrl:
      "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=700&q=80",
    gradient: "from-slate-600/80 to-indigo-900/80",
  },
  city: {
    title: "Global Momentum",
    subtitle: "Stepping into bold scale",
    imageUrl:
      "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?auto=format&fit=crop&w=700&q=80",
    gradient: "from-blue-600/80 to-violet-800/80",
  },
  wellness: {
    title: "Quiet Stillness",
    subtitle: "Morning light & inner peace",
    imageUrl:
      "https://images.unsplash.com/photo-1506126613408-eca07ce68773?auto=format&fit=crop&w=700&q=80",
    gradient: "from-emerald-500/80 to-teal-700/80",
  },
  leadership: {
    title: "Calm Command",
    subtitle: "Steady presence in every room",
    imageUrl:
      "https://images.unsplash.com/photo-1517245386807-bb43f82c33c4?auto=format&fit=crop&w=700&q=80",
    gradient: "from-purple-600/80 to-fuchsia-800/80",
  },
  abundance: {
    title: "Golden Abundance",
    subtitle: "Warmth, ease & earned reward",
    imageUrl:
      "https://images.unsplash.com/photo-1513694203232-719a280e022f?auto=format&fit=crop&w=700&q=80",
    gradient: "from-amber-500/80 to-orange-700/80",
  },
};

function VisionImageCard({ themeKey }: { themeKey: string }) {
  const [failed, setFailed] = useState(false);
  const visual = VISION_THEME_MAP[themeKey] || VISION_THEME_MAP.studio;

  return (
    <div className="relative h-28 rounded-2xl overflow-hidden border border-white/80 shadow-sm group">
      {!failed ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={visual.imageUrl}
          alt={visual.title}
          onError={() => setFailed(true)}
          className="w-full h-full object-cover transition-transform duration-500 group-hover:scale-105"
        />
      ) : (
        <div
          className={`w-full h-full bg-gradient-to-br ${visual.gradient}`}
        />
      )}
      <div className="absolute inset-0 bg-gradient-to-t from-slate-950/75 via-slate-900/20 to-transparent flex flex-col justify-end p-2.5">
        <span className="text-[11px] font-bold text-white leading-tight">
          {visual.title}
        </span>
        <span className="text-[9px] text-white/80 font-medium">
          {visual.subtitle}
        </span>
      </div>
    </div>
  );
}

interface VisionBoardProps {
  board: ManifestationBoardData;
  userName: string;
  currentStage: number;
  onBackToCall?: () => void;
}

export default function VisionBoard({
  board,
  userName,
  currentStage,
  onBackToCall,
}: VisionBoardProps) {
  const displayName = board.user_name || userName || "Your";
  const themes =
    board.vision_themes && board.vision_themes.length > 0
      ? board.vision_themes
      : ["studio", "ocean", "wellness", "mountain"];

  const affirmations =
    board.affirmations && board.affirmations.length > 0
      ? board.affirmations
      : [
          "I am stepping into my 2027 vision with calm certainty and grace.",
          "My past diligence is living proof that I finish what I start.",
          "I honor my pace and trust the quiet strength already inside me.",
        ];

  const personalQuote =
    board.personal_quote ||
    `${
      displayName === "Your" ? "Friend" : displayName
    }, what you seek in 2027 is already recognizing you.`;

  return (
    <div className="space-y-4 text-xs pb-2">
      {/* Header Banner */}
      <div className="bg-gradient-to-br from-purple-600/10 via-blue-500/10 to-cyan-500/10 border border-purple-200/80 rounded-2xl p-4 flex items-center justify-between">
        <div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-purple-700 bg-white/90 px-2.5 py-0.5 rounded-full border border-purple-200/80">
            {currentStage >= 6 ? "✦ Manifestation Ready" : `Stage ${currentStage} / 7`}
          </span>
          <h3 className="font-outfit text-base font-extrabold text-slate-800 mt-1.5">
            {displayName === "Your"
              ? "Your 2027 Manifestation Board"
              : `${displayName}'s 2027 Manifestation Board`}
          </h3>
          <p className="text-[11px] text-slate-600 font-medium">
            {board.character_name || "Your 2027 Character"}
            {board.movie_scene ? ` • "${board.movie_scene}"` : ""}
          </p>
        </div>
        {onBackToCall && (
          <button
            type="button"
            onClick={onBackToCall}
            className="text-[11px] font-bold text-cyan-700 bg-white hover:bg-cyan-50 border border-cyan-200 px-3 py-1.5 rounded-xl transition cursor-pointer shrink-0"
          >
            ← Back to Call
          </button>
        )}
      </div>

      {/* Vision Moodboard Images */}
      <div>
        <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-2">
          Visual Moodboard
        </span>
        <div className="grid grid-cols-2 gap-2.5">
          {themes.map((t) => (
            <VisionImageCard key={t} themeKey={t} />
          ))}
        </div>
      </div>

      {/* Personalized Quote */}
      <div className="bg-gradient-to-r from-slate-900 via-indigo-950 to-purple-950 text-white rounded-2xl p-4 shadow-md relative overflow-hidden">
        <div className="text-[10px] font-bold uppercase tracking-wider text-cyan-300 mb-1">
          ✦ Personal Note for {displayName === "Your" ? "You" : displayName}
        </div>
        <p className="text-xs italic leading-relaxed text-slate-100 font-medium">
          &ldquo;{personalQuote}&rdquo;
        </p>
      </div>

      {/* Personal Affirmations */}
      <div className="bg-white/95 border border-slate-200/90 rounded-2xl p-4 shadow-xs space-y-2">
        <span className="text-[10px] font-bold uppercase tracking-wider text-purple-700 block">
          Personal Affirmations
        </span>
        <ul className="space-y-2">
          {affirmations.map((aff, idx) => (
            <li
              key={idx}
              className="flex items-start space-x-2 text-slate-700 leading-relaxed font-medium"
            >
              <span className="text-cyan-600 font-bold mt-0.5">✦</span>
              <span>{aff}</span>
            </li>
          ))}
        </ul>
      </div>

      {/* 2026 & 2027 Anchors */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        <div className="bg-white/95 border border-slate-200/90 rounded-2xl p-3.5 shadow-xs">
          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1">
            2026 Grounding Feat
          </span>
          <p className="text-slate-800 font-semibold leading-relaxed">
            {board.pride_2026 || "Shared during your ceremony..."}
          </p>
        </div>
        <div className="bg-white/95 border border-slate-200/90 rounded-2xl p-3.5 shadow-xs">
          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1">
            2027 Audacious Vision
          </span>
          <p className="text-purple-700 font-semibold leading-relaxed">
            {board.pride_2027 || "Crystallizing in your call..."}
          </p>
        </div>
      </div>

      {board.grounding_story && (
        <div className="bg-gradient-to-r from-purple-500/10 via-blue-500/10 to-cyan-500/10 border border-purple-200/80 rounded-2xl p-3.5">
          <span className="text-[10px] font-bold uppercase tracking-wider text-purple-800 block mb-1">
            Grounding Proof
          </span>
          <p className="text-slate-700 font-medium leading-relaxed">
            &ldquo;{board.grounding_story}&rdquo;
          </p>
        </div>
      )}
    </div>
  );
}
