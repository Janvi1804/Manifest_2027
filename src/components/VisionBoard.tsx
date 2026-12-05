"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import type { ManifestationBoardData, MiroBoardResult } from "@/types/manifest";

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
      "https://images.unsplash.com/photo-1522202176988-66273c2fd55f?auto=format&fit=crop&w=700&q=80",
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
  email?: string;
  currentStage: number;
  sessionId?: string;
  dashboardToken?: string | null;
  autoExport?: boolean;
  onBackToCall?: () => void;
}

const FACET_LABELS: Record<string, string> = {
  meaning_horizon: "Meaning and horizon",
  people_authority: "People and authority",
  time_energy: "Time and energy",
  thinking_habits: "Thinking habits",
  unknowns_edges: "Unknowns and edges",
  friction_reality: "Friction and reality",
};

export default function VisionBoard({
  board,
  userName,
  email,
  currentStage,
  sessionId,
  dashboardToken,
  autoExport = false,
  onBackToCall,
}: VisionBoardProps) {
  const [miroConfigured, setMiroConfigured] = useState<boolean | null>(null);
  const [showMiroSetup, setShowMiroSetup] = useState(false);
  const [customMiroToken, setCustomMiroToken] = useState("");
  const [isCreatingMiro, setIsCreatingMiro] = useState(false);
  const [miroError, setMiroError] = useState("");
  const [miroResult, setMiroResult] = useState<MiroBoardResult | null>(null);
  const autoExported = useRef(false);
  const exportInFlight = useRef(false);

  useEffect(() => {
    fetch("/api/miro/status")
      .then((r) => r.json())
      .then((d) => setMiroConfigured(Boolean(d.miro_configured)))
      .catch(() => setMiroConfigured(false));
  }, []);

  const createMiroBoard = useCallback(async (token?: string) => {
    if (exportInFlight.current || miroResult) return;
    exportInFlight.current = true;
    setIsCreatingMiro(true);
    setMiroError("");
    try {
      const resp = await fetch("/api/miro/create", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          dashboard_token: dashboardToken,
          board_data: board,
          miro_token: token,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.success) {
        setMiroError(
          data.error || "Could not create Miro board. Check your Miro token."
        );
      } else if (dashboardToken && data.sharing_status !== "public") {
        setMiroError("Miro could not confirm public view access. Check the workspace sharing settings, then try again.");
      } else {
        setMiroResult({
          board_id: data.board_id,
          view_link: data.view_link,
          embed_url: data.embed_url,
          items_created: data.items_created,
          items_expected: data.items_expected,
          public_view_only: data.public_view_only,
        });
      }
    } catch {
      setMiroError("Network error while connecting to Miro API.");
    } finally {
      exportInFlight.current = false;
      setIsCreatingMiro(false);
    }
  }, [board, dashboardToken, miroResult, sessionId]);

  const hasBoardDetails = Boolean(board.pride_2026 || board.pride_2027 || board.movie_scene || board.character_name || board.grounding_story);
  useEffect(() => {
    if (!autoExport || !hasBoardDetails || miroConfigured !== true || autoExported.current) return;
    autoExported.current = true;
    void createMiroBoard();
  }, [autoExport, createMiroBoard, hasBoardDetails, miroConfigured]);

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

  const summary = [
    board.pride_2026 && "2026 reflection: " + board.pride_2026,
    board.pride_2027 && "2027 vision: " + board.pride_2027,
    board.character_name && "Future self: " + board.character_name,
    board.movie_scene && "A moment in 2027: " + board.movie_scene,
    board.grounding_story && "What you've already done: " + board.grounding_story,
    board.blockers && "What might get in the way: " + board.blockers,
    board.requests && "What you asked for: " + board.requests,
    miroResult?.view_link && "Miro board: " + miroResult.view_link,
  ].filter(Boolean).join("\r\n\r\n");
  const emailDraft = email
    ? "mailto:" + email.split("@").map(encodeURIComponent).join("@") +
      "?subject=" + encodeURIComponent("Your Manifest 2027 vision board") +
      "&body=" + encodeURIComponent(summary)
    : null;

  return (
    <div className="space-y-4 text-xs pb-2">
      {/* Header Banner */}
      <div className="bg-gradient-to-br from-purple-600/10 via-blue-500/10 to-cyan-500/10 border border-purple-200/80 rounded-2xl p-4 flex items-center justify-between">
        <div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-purple-700 bg-white/90 px-2.5 py-0.5 rounded-full border border-purple-200/80">
            {currentStage >= 6
              ? "✦ Manifestation Ready"
              : `Stage ${currentStage} / 7`}
          </span>
          <h3 className="font-outfit text-base font-extrabold text-slate-800 mt-1.5">
            {displayName === "Your"
              ? "Your 2027 Manifestation Board"
              : `${displayName}'s 2027 Manifestation Board`}
          </h3>
          {board.partial && <p className="mt-1 text-slate-600">Partial reflection. This board includes what you shared.</p>}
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

      {emailDraft && (
        <a
          href={emailDraft}
          className="inline-flex rounded-xl border border-slate-200 bg-white px-3.5 py-2 font-semibold text-slate-700 hover:bg-slate-50"
        >
          Open board summary as an email draft
        </a>
      )}

      {Boolean(Object.keys(board.facets || {}).length || board.requests || board.emotion_words?.length) && (
        <section aria-labelledby="board-context" className="space-y-2 rounded-2xl border border-slate-200 bg-white p-4">
          <h4 id="board-context" className="font-bold text-slate-800">What came up in our conversation</h4>
          <dl className="space-y-2">
            {Object.entries(board.facets || {}).map(([key, value]) => (
              <div key={key}>
                <dt className="font-semibold text-slate-700">{FACET_LABELS[key] || key}</dt>
                <dd className="text-slate-600">{value}</dd>
              </div>
            ))}
            {board.requests && <div><dt className="font-semibold text-slate-700">What you asked for</dt><dd className="text-slate-600">{board.requests}</dd></div>}
            {Boolean(board.emotion_words?.length) && <div><dt className="font-semibold text-slate-700">How it felt</dt><dd className="text-slate-600">{board.emotion_words?.join(", ")}</dd></div>}
          </dl>
        </section>
      )}

      {/* Miro Board Export (shown cleanly when configured, or tucked behind an optional link) */}
      {(miroConfigured === true || miroResult || showMiroSetup) ? (
        <div className="bg-amber-50/70 border border-amber-200/90 rounded-2xl p-4 space-y-3 shadow-xs">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <span className="text-[10px] font-bold uppercase tracking-wider text-amber-800 block">
                Miro Board Export
              </span>
              <p role="status" className="text-[11px] text-slate-600 font-medium">
                {miroResult
                  ? miroResult.items_expected && miroResult.items_created < miroResult.items_expected
                    ? `Miro saved ${miroResult.items_created} of ${miroResult.items_expected} items. Your full summary is below.`
                    : `Live Miro board created (${miroResult.items_created} items added).`
                  : isCreatingMiro
                  ? "Creating your board in Miro…"
                  : "Save this Vision Board as an interactive Miro board."}
              </p>
              {miroResult?.public_view_only === true && (
                <p className="text-[11px] text-slate-600">Anyone with the link can view this board.</p>
              )}
              {miroResult?.public_view_only === false && (
                <p className="text-[11px] text-amber-800">Miro could not confirm public access. Check the board’s sharing settings.</p>
              )}
            </div>

            {miroResult ? (
              <a
                href={miroResult.view_link}
                target="_blank"
                rel="noopener noreferrer"
                className="bg-slate-900 hover:bg-slate-800 text-white font-bold px-3.5 py-2 rounded-xl text-xs transition shrink-0"
              >
                Open in Miro ↗
              </a>
            ) : (
              <button
                type="button"
                onClick={() => void createMiroBoard(customMiroToken.trim() || undefined)}
                disabled={isCreatingMiro}
                className="bg-gradient-to-r from-amber-500 to-orange-500 hover:opacity-95 disabled:opacity-60 text-white font-bold px-4 py-2 rounded-xl text-xs shadow-sm transition cursor-pointer shrink-0"
              >
                {isCreatingMiro ? "Creating Miro board…" : miroError ? "Try again" : "Create on Miro"}
              </button>
            )}
          </div>

          {!miroResult && miroConfigured === false && (
            <div className="space-y-1.5">
              <input
                type="password"
                value={customMiroToken}
                onChange={(e) => setCustomMiroToken(e.target.value)}
                placeholder="Paste your Miro OAuth token to export"
                className="w-full bg-white border border-amber-200 rounded-xl px-3 py-2 text-xs text-slate-800 placeholder-slate-400 focus:outline-none focus:border-amber-500"
              />
            </div>
          )}

          {miroError && (
            <p className="text-[11px] text-rose-600 font-semibold">{miroError}</p>
          )}

          {miroResult && (
            <div className="rounded-xl overflow-hidden border border-amber-200 bg-white">
              <iframe
                src={miroResult.embed_url}
                className="w-full h-72 border-0"
                allow="fullscreen; clipboard-read; clipboard-write"
                title="Miro 2027 Manifestation Board"
              />
            </div>
          )}
        </div>
      ) : (
        <div className="flex justify-end">
          <button
            type="button"
            onClick={() => setShowMiroSetup(true)}
            className="text-[11px] font-semibold text-slate-400 hover:text-amber-700 transition cursor-pointer"
          >
            Export to Miro ↗
          </button>
        </div>
      )}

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
