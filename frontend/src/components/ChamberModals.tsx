"use client";

import React, { useState } from "react";
import type {
  CeremonyContext,
  ManifestationBoardData,
  ProsodyTelemetry,
  TrajectoryRecord,
} from "@/types/manifest";

interface ManifestationModalProps {
  open: boolean;
  onClose: () => void;
  board: ManifestationBoardData;
  currentStage: number;
}

export function ManifestationModal({
  open,
  onClose,
  board,
  currentStage,
}: ManifestationModalProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 bg-slate-900/50 backdrop-blur-md z-50 flex items-center justify-center p-4">
      <div className="bg-gradient-to-br from-white via-slate-50 to-purple-50/40 rounded-3xl max-w-lg w-full p-6 md:p-8 shadow-2xl border border-purple-200/80 relative overflow-hidden">
        <div className="absolute -top-20 -right-20 w-48 h-48 bg-purple-400/20 rounded-full blur-3xl pointer-events-none" />
        <div className="absolute -bottom-20 -left-20 w-48 h-48 bg-cyan-400/20 rounded-full blur-3xl pointer-events-none" />

        <div className="flex items-center justify-between pb-4 border-b border-slate-200/80 relative z-10">
          <div className="flex items-center space-x-2.5">
            <span className="w-7 h-7 rounded-xl bg-gradient-to-tr from-cyan-500 to-purple-600 text-white flex items-center justify-center font-bold text-xs shadow-md">
              ✦
            </span>
            <div>
              <h3 className="font-outfit text-base font-bold text-slate-800">
                Manifest 2027 Board
              </h3>
              <p className="text-[11px] text-slate-400 font-medium">
                Your Projection &amp; Grounding Evidence
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-slate-700 font-bold p-1 text-sm cursor-pointer"
          >
            ✕
          </button>
        </div>

        <div className="py-5 space-y-4 text-xs relative z-10">
          <div className="bg-white/90 border border-purple-200/90 rounded-2xl p-4 shadow-sm">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[10px] font-bold uppercase tracking-wider text-purple-700 bg-purple-50 px-2 py-0.5 rounded-full border border-purple-200">
                The 2027 Character
              </span>
              {currentStage >= 6 ? (
                <span className="text-[10px] text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded-full border border-emerald-200 font-bold">
                  Manifestation Ready
                </span>
              ) : (
                <span className="text-[10px] text-cyan-700 bg-cyan-50 px-2 py-0.5 rounded-full border border-cyan-200 font-medium">
                  {currentStage > 1 ? `Stage ${currentStage} / 7` : "Crystallizing"}
                </span>
              )}
            </div>
            <h4 className="font-outfit text-base font-extrabold text-slate-800">
              {board.character_name || "The Sovereign Creator"}
            </h4>
            <p className="text-slate-600 text-xs mt-1 italic">
              {board.movie_scene
                ? `"${board.movie_scene}"`
                : '"Picture your 2027 like a scene in a film..."'}
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div className="bg-white/90 border border-slate-200/90 rounded-2xl p-3.5 shadow-sm">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1">
                2026 Grounding Feat
              </span>
              <p className="text-slate-800 font-semibold text-xs leading-relaxed">
                {board.pride_2026 || "Awaiting your reflection..."}
              </p>
            </div>
            <div className="bg-white/90 border border-slate-200/90 rounded-2xl p-3.5 shadow-sm">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-1">
                2027 Audacious Vision
              </span>
              <p className="text-purple-700 font-semibold text-xs leading-relaxed">
                {board.pride_2027 || "Awaiting your audacity..."}
              </p>
            </div>
          </div>

          <div className="bg-gradient-to-r from-purple-500/10 via-blue-500/10 to-cyan-500/10 border border-purple-200/80 rounded-2xl p-4 shadow-sm">
            <span className="text-[10px] font-bold uppercase tracking-wider text-purple-800 block mb-1">
              Grounding Proof
            </span>
            <p className="text-slate-700 text-xs leading-relaxed font-medium">
              {board.grounding_story
                ? `Evidence from your life: "${board.grounding_story}". So this is someone you already are.`
                : '"So this is someone you already are. Evidence from your own life that this character is already in you."'}
            </p>
          </div>
        </div>

        <div className="pt-3 border-t border-slate-200/80 flex items-center justify-between text-[11px] text-slate-500 relative z-10">
          <span className="flex items-center space-x-1.5">
            <span className="w-2 h-2 rounded-full bg-emerald-500" />
            <span>15-Day Surprise Ready</span>
          </span>
          <button
            type="button"
            onClick={onClose}
            className="bg-slate-900 hover:bg-slate-800 text-white font-bold px-4 py-2 rounded-xl text-xs transition cursor-pointer"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
}

interface ProfileModalProps {
  open: boolean;
  onClose: () => void;
  context: CeremonyContext;
  onSave: (updated: Partial<CeremonyContext>) => void;
}

export function ProfileModal({ open, onClose, context, onSave }: ProfileModalProps) {
  const [name, setName] = useState(context.user_name);
  const [archetype, setArchetype] = useState(
    context.characterNameIdea || "The Sovereign Creator"
  );
  const [pride2026, setPride2026] = useState(
    context.pride2026 || "Building my independent creative tech lab"
  );
  const [pride2027, setPride2027] = useState(
    context.pride2027 || "Full creative sovereignty and coastal studio peace"
  );

  if (!open) return null;

  return (
    <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-sm z-50 flex items-center justify-center p-4">
      <div className="bg-white rounded-3xl max-w-md w-full p-6 shadow-2xl border border-slate-200">
        <div className="flex items-center justify-between pb-3.5 border-b border-slate-100">
          <h3 className="font-outfit text-sm font-bold text-slate-800">
            Manifestation Profile
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-slate-700 font-bold p-1 cursor-pointer"
          >
            ✕
          </button>
        </div>
        <div className="py-4 space-y-3.5 text-xs">
          <div>
            <label className="block text-slate-500 font-medium mb-1">Your Name</label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Your name (or Hero will ask you)"
              className="w-full bg-slate-50 border border-slate-200 rounded-xl p-2.5 text-slate-800 focus:outline-none focus:border-cyan-500 focus:bg-white font-medium"
            />
          </div>
          <div>
            <label className="block text-slate-500 font-medium mb-1">
              2027 Character Archetype
            </label>
            <input
              type="text"
              value={archetype}
              onChange={(e) => setArchetype(e.target.value)}
              className="w-full bg-slate-50 border border-slate-200 rounded-xl p-2.5 text-slate-800 focus:outline-none focus:border-cyan-500 focus:bg-white font-medium"
            />
          </div>
          <div>
            <label className="block text-slate-500 font-medium mb-1">
              2026 Feat / Pride Story
            </label>
            <input
              type="text"
              value={pride2026}
              onChange={(e) => setPride2026(e.target.value)}
              className="w-full bg-slate-50 border border-slate-200 rounded-xl p-2.5 text-slate-800 focus:outline-none focus:border-cyan-500 focus:bg-white font-medium"
            />
          </div>
          <div>
            <label className="block text-slate-500 font-medium mb-1">
              2027 Audacious Vision
            </label>
            <input
              type="text"
              value={pride2027}
              onChange={(e) => setPride2027(e.target.value)}
              className="w-full bg-slate-50 border border-slate-200 rounded-xl p-2.5 text-slate-800 focus:outline-none focus:border-cyan-500 focus:bg-white font-medium"
            />
          </div>
        </div>
        <div className="pt-3 border-t border-slate-100 flex justify-end">
          <button
            type="button"
            onClick={() => {
              onSave({
                user_name: name,
                characterNameIdea: archetype,
                pride2026,
                pride2027,
              });
              onClose();
            }}
            className="bg-gradient-to-r from-cyan-500 via-blue-600 to-purple-600 text-white font-bold px-4 py-2 rounded-xl text-xs hover:opacity-95 shadow-md shadow-blue-500/20 cursor-pointer"
          >
            Save Profile
          </button>
        </div>
      </div>
    </div>
  );
}

interface TelemetryModalProps {
  open: boolean;
  onClose: () => void;
  trajectory: TrajectoryRecord[];
  prosody: ProsodyTelemetry | null;
}

export function TelemetryModal({
  open,
  onClose,
  trajectory,
  prosody,
}: TelemetryModalProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-sm z-50 flex items-center justify-center p-4">
      <div className="bg-white rounded-3xl max-w-lg w-full p-6 shadow-2xl border border-slate-200">
        <div className="flex items-center justify-between pb-3.5 border-b border-slate-100">
          <h3 className="font-outfit text-sm font-bold text-slate-800">
            Session Emotional Arc &amp; Telemetry
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-slate-700 font-bold p-1 cursor-pointer"
          >
            ✕
          </button>
        </div>
        <div className="py-4 space-y-3.5 text-xs">
          <div>
            <span className="text-slate-500 block mb-2 font-semibold">
              Emotional Progression Across Stages:
            </span>
            <div className="space-y-2 bg-slate-50 border border-slate-200/80 p-3 rounded-2xl max-h-48 overflow-y-auto">
              {trajectory.length === 0 ? (
                <div className="text-slate-400 text-[11px] italic">
                  No stages recorded yet. Speak to begin your journey.
                </div>
              ) : (
                trajectory.map((record, idx) => (
                  <div
                    key={`${record.stage}-${idx}`}
                    className="flex items-center justify-between p-2.5 rounded-xl bg-white text-[11px] border border-slate-200/80 shadow-xs"
                  >
                    <div className="flex items-center space-x-2">
                      <span
                        className="w-2.5 h-2.5 rounded-full shadow-xs"
                        style={{ backgroundColor: record.color }}
                      />
                      <span className="font-bold text-slate-800">
                        Stage {record.stage}:
                      </span>
                      <span className="text-slate-600 font-medium">
                        {record.emotion_label}
                      </span>
                    </div>
                    <span className="font-mono text-purple-700 font-semibold">
                      {record.wpm} WPM
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>

          <div className="pt-2 border-t border-slate-100 space-y-2.5">
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span className="text-slate-500 font-medium">
                Speech Pace &amp; Tempo
              </span>
              <span className="text-purple-700 font-mono font-bold">
                {prosody
                  ? `${prosody.wpm} WPM (${prosody.pace_label})`
                  : "135.0 WPM (Centered)"}
              </span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span className="text-slate-500 font-medium">
                Hesitation Disfluency Score
              </span>
              <span className="text-emerald-600 font-mono font-bold">
                {prosody
                  ? `${prosody.disfluency_score} (${prosody.tension_state})`
                  : "0.0 (Clear & Resonant)"}
              </span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span className="text-slate-500 font-medium">
                Barge-in Interruption Latency
              </span>
              <span className="text-cyan-600 font-mono font-bold">
                &lt; 10 ms (Instant Cutoff)
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
