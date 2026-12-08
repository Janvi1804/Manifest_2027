"use client";

import { useState } from "react";
import type { CeremonyContext, ManifestationBoardData } from "@/types/manifest";

const tools = {
  build: {
    title: "Prototype and test",
    url: "https://github.com/vercel/next.js/tree/canary/examples",
    prompt: "Turn this vision into a tiny prototype I can show one person. Explain the first thing I should test and what to ask afterwards.",
  },
  automate: {
    title: "Explore agent workflows",
    url: "https://github.com/n8n-io/n8n",
    prompt: "Map one repeating task in this vision. Show the human decisions, the automation steps, and where a person should review the result.",
  },
  explore: {
    title: "Learn by trying a small project",
    url: "https://skills.github.com/",
    prompt: "Help me try one small version of this idea with what I already have. Give me one way to tell if I want to keep going.",
  },
};

function localDay() {
  return new Date().toLocaleDateString("en-CA");
}

export default function CeremonyTakeaways({ board, context }: {
  board: ManifestationBoardData;
  context: CeremonyContext;
}) {
  const [door, setDoor] = useState<"voice" | "tools" | "daily">("voice");
  const [complete, setComplete] = useState(false);
  const [played, setPlayed] = useState(false);
  const [copied, setCopied] = useState(false);
  const character = board.character_name || "The person you’re becoming";
  const vision = board.pride_2027 || context.pride2027;
  const proof = board.grounding_story;
  const ritual = context.priming?.ritual;
  const recommendation = /automate|workflow|agent|repeating task/i.test(vision)
    ? tools.automate
    : /app|software|website|prototype|code/i.test(vision) ? tools.build : tools.explore;
  const cue = "Say the part of your dream that matters most. Pause. Say it once more as someone who already lives it.";
  const storageKey = "manifest-2027-daily-practice";

  function openDoor(next: typeof door) {
    setDoor(next);
    if (next === "daily") {
      try { setComplete(localStorage.getItem(storageKey) === localDay()); } catch { /* Practice remains usable without storage. */ }
    }
  }

  return (
    <section aria-labelledby="takeaway-title" className="mb-5 rounded-3xl bg-[#11182b] p-5 text-white md:p-7">
      <h2 id="takeaway-title" className="font-outfit text-2xl">{character}</h2>
      <p className="mt-2 text-sm text-slate-200">{vision}</p>
      {proof && <p className="mt-2 text-sm text-slate-300">{proof}</p>}
      <div className="mt-5 flex flex-wrap gap-2" aria-label="Choose a takeaway">
        {([["voice", "Voice coach"], ["tools", "Recommendations"], ["daily", "Daily practice"]] as const).map(([key, label]) => (
          <button key={key} type="button" aria-pressed={door === key} onClick={() => openDoor(key)}
            className={`rounded-full border px-4 py-2 text-sm ${
              door === key ? "border-amber-200 bg-amber-100 text-slate-950" : "border-white/30 hover:bg-white/10"
            }`}>
            {label}
          </button>
        ))}
      </div>
      <div className="mt-5 rounded-2xl bg-white/10 p-4 text-sm leading-relaxed">
        {door === "voice" && (
          <>
            <p>{cue}</p>
            {context.roar && <blockquote className="mt-3 border-l border-amber-200 pl-3 text-slate-200">{context.roar}</blockquote>}
            <button type="button" className="mt-3 underline underline-offset-4" onClick={() => {
              if (!("speechSynthesis" in window)) return;
              window.speechSynthesis.cancel();
              const speech = new SpeechSynthesisUtterance(cue);
              speech.lang = "en-US";
              speech.rate = 0.9;
              window.speechSynthesis.speak(speech);
              setPlayed(true);
            }}>{played ? "Replay coaching cue" : "Play coaching cue"}</button>
          </>
        )}
        {door === "tools" && (
          <>
            <a className="font-medium text-amber-100 underline underline-offset-4" href={recommendation.url} target="_blank" rel="noreferrer">{recommendation.title}</a>
            <blockquote className="mt-3 text-slate-100">{recommendation.prompt}</blockquote>
            <button type="button" className="mt-3 underline underline-offset-4" onClick={async () => {
              try {
                await navigator.clipboard.writeText(`${recommendation.prompt}\n\nMy vision: ${vision}`);
                setCopied(true);
              } catch { setCopied(false); }
            }}>{copied ? "Prompt copied" : "Copy prompt with my vision"}</button>
          </>
        )}
        {door === "daily" && (
          <>
            <ol className="list-decimal space-y-1 pl-5">
              <li>Take a minute after a ritual you already practise.</li>
              <li>Say one thing your 2027 self would notice about today.</li>
              <li>Say one small thing you did that brought that person closer.</li>
            </ol>
            {ritual && <p className="mt-3 text-slate-200">Your ritual: {ritual}</p>}
            <button type="button" className="mt-3 underline underline-offset-4 disabled:text-slate-300" disabled={complete} onClick={() => {
              try { localStorage.setItem(storageKey, localDay()); } catch { /* Keep status in this session. */ }
              setComplete(true);
            }}>{complete ? "Done for today" : "Mark today complete"}</button>
          </>
        )}
      </div>
    </section>
  );
}
