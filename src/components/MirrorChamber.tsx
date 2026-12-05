"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import EmailEntryModal from "@/components/EmailEntryModal";
import PreCallQuestionnaire from "@/components/PreCallQuestionnaire";
import VisionBoard from "@/components/VisionBoard";
import type {
  CeremonyContext,
  ChatMessage,
  CoreState,
  EmotionFeedback,
  ManifestationBoardData,
  StatusColor,
  TurnApiResponse,
} from "@/types/manifest";

const EMPTY_CEREMONY_CONTEXT: CeremonyContext = {
  user_name: "",
  preferred_language: "English",
  characterNameIdea: "",
  pride2026: "",
  pride2027: "",
  coreQualities: [],
};

// Generic domain vocabulary only, used to help pick the best speech-recognition alternative.
// Do NOT add a specific person's name here — it biases transcription of every other user's name.
const STT_DOMAIN_CORPUS = new Set([
  "sovereign",
  "calmly",
  "terrace",
  "sunlit",
  "fearlessly",
  "drained",
  "delivered",
  "stayed",
  "set",
  "boundaries",
  "quiet",
  "ocean",
  "creator",
  "architect",
  "manifest",
  "confident",
  "exhausted",
  "proud",
  "peace",
  "truth",
  "alone",
  "scratch",
  "kuch",
  "nahi",
  "independent",
  "launched",
  "freedom",
]);

const STATUS_DOT_COLORS: Record<StatusColor, string> = {
  cyan: "bg-cyan-500",
  emerald: "bg-emerald-500",
  purple: "bg-purple-500",
  amber: "bg-amber-500",
  rose: "bg-rose-500",
  slate: "bg-slate-500",
};

const VOICE_OPTIONS = [
  { value: "en-US-AndrewNeural", label: "Andrew (Warm Male)" },
  { value: "en-US-AvaNeural", label: "Ava (Warm Female)" },
  { value: "en-US-EmmaNeural", label: "Emma (Gentle Female)" },
  { value: "en-IN-NeerjaNeural", label: "Neerja (Indian Female)" },
  { value: "en-US-BrianNeural", label: "Brian (Calm Male)" },
];

interface SpeechRecognitionAlternativeLike {
  transcript: string;
  confidence?: number;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: SpeechRecognitionResultLike;
  };
}

interface SpeechRecognitionInstanceLike {
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  lang: string;
  onstart: (() => void) | null;
  onspeechstart: (() => void) | null;
  onspeechend: (() => void) | null;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

function createSessionId(): string {
  return crypto.randomUUID();
}

function pickBestAlternative(result: SpeechRecognitionResultLike): string {
  if (!result || result.length <= 1) return result[0]?.transcript || "";
  const top = result[0];
  if ((top.confidence || 1) >= 0.85) return top.transcript;
  let bestText = top.transcript;
  let bestScore = -1;
  for (let j = 0; j < result.length; j++) {
    const alt = result[j];
    const words = (alt.transcript || "").toLowerCase().match(/\b[a-z]+\b/g) || [];
    const corpusHits = words.reduce(
      (acc, w) => acc + (STT_DOMAIN_CORPUS.has(w) ? 1 : 0),
      0
    );
    const score = (alt.confidence || 0.5) + corpusHits * 0.25;
    if (score > bestScore) {
      bestScore = score;
      bestText = alt.transcript;
    }
  }
  return bestText;
}

function cleanSttTranscript(text: string): string {
  return text
    .replace(/\bsaid boundaries\b/gi, "set boundaries")
    .replace(/\bstate calm\b/gi, "stayed calm")
    .replace(/\bdeliver it on time\b/gi, "delivered it on time")
    .replace(/\bdream my energy\b/gi, "drained my energy")
    .replace(/\b(sunlet|sun let)\b/gi, "sunlit")
    .replace(/\bfelessly\b/gi, "fearlessly")
    .replace(/\bquite (rooftop|ocean|cafe|morning|studio)\b/gi, "quiet $1")
    .replace(/\bKamli\b/g, "calmly")
    .replace(/\bsaw him\b/gi, "sovereign")
    .replace(/\bhe am\b/gi, "hey I am")
    .replace(/\s+/g, " ")
    .trim();
}

function splitIntoSpeechChunks(text: string): string[] {
  const clean = text.trim();
  if (clean.length <= 125) return [clean];
  // Split after the first sentence boundary so Hero starts speaking faster
  // while remaining sentences prefetch in parallel.
  const match = clean.match(/^(.{20,}?[.!?])\s+(.{15,})$/);
  if (!match) return [clean];
  return [match[1].trim(), match[2].trim()];
}

function computeAdaptiveEndpointMs(partialText: string, spokenMs: number): number {
  // Adaptive heuristic endpointing (not full acoustic/LLM semantic endpointing):
  // extends thinking-pause tolerance on incomplete clauses/connectors and speeds up on sentence endings.
  const t = (partialText || "").trim();
  if (/(?:,|\.\.\.|\b(?:and|but|so|because|or|that|which|if|when|toh|aur|lekin|kyunki|matlab|ya|par|agar|jab|umm|uhh))$/i.test(t)) {
    return 2400;
  }
  if (/\b(?:was thinking|soch raha|soch rahi|trying to|want to|karna hai|karne wala)\s*$/i.test(t)) {
    return 2200;
  }
  if (/[.!?।]$/.test(t) && spokenMs >= 900) {
    return 1100;
  }
  return spokenMs < 1800 ? 1700 : 2100;
}

const FILLER_PHRASES = ["Hmm...", "Right...", "Mhm..."];

export default function MirrorChamber() {
  // UI State
  const [isCallActive, setIsCallActive] = useState(false);
  const [isSessionPaused, setIsSessionPaused] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [isHeroSpeaking, setIsHeroSpeaking] = useState(false);
  const [isCeremonyFinished, setIsCeremonyFinished] = useState(false);
  const [currentStage, setCurrentStage] = useState(1);
  const [selectedVoice, setSelectedVoice] = useState("en-US-AvaNeural");
  const [coreState, setCoreState] = useState<CoreState>("core-idle");
  const [statusLabel, setStatusLabel] = useState("Ready to Begin Ceremony");
  const [statusColor, setStatusColor] = useState<StatusColor>("cyan");
  const [turnError, setTurnError] = useState<string | null>(null);
  const [ringColor, setRingColor] = useState<string>("rgba(0, 210, 255, 0.35)");
  const [sessionId, setSessionId] = useState<string>("");
  const [boardData, setBoardData] = useState<ManifestationBoardData>({});
  const [boardEmail, setBoardEmail] = useState("");
  const dashboardTokenRef = useRef<string | null>(null);
  const startingCallRef = useRef(false);
  const pendingOnboardingRef = useRef<{ id: string; snapshot: string } | null>(null);
  const [onboardingError, setOnboardingError] = useState("");
  const [activeTab, setActiveTab] = useState<"call" | "board">("call");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [onboardingStep, setOnboardingStep] = useState<"email" | "questionnaire" | "conversation">("email");
  const showQuestionnaire = onboardingStep === "questionnaire";
  const [chatText, setChatText] = useState("");
  const [chatPlaceholder, setChatPlaceholder] = useState(
    "Type a thought or speak freely..."
  );

  const [context, setContext] = useState<CeremonyContext>(EMPTY_CEREMONY_CONTEXT);

  // Mutable Refs for async callbacks & Web Speech / Audio / VAD
  const isCallActiveRef = useRef(false);
  const isSessionPausedRef = useRef(false);
  const isMutedRef = useRef(false);
  const isHeroSpeakingRef = useRef(false);
  const isCeremonyFinishedRef = useRef(false);
  const isTurnInFlightRef = useRef(false);
  const lastFailedTurnRef = useRef<{
    userMessage: string;
    wasInterrupted: boolean;
    durationSec: number;
    isManualText: boolean;
  } | null>(null);
  const currentStageRef = useRef(1);
  const callStartedAtRef = useRef(0);
  const selectedVoiceRef = useRef("en-US-AvaNeural");
  const currentVoiceRateRef = useRef("+0%");
  const currentVoicePitchRef = useRef("+0Hz");
  const currentSessionIdRef = useRef<string>("");
  const contextRef = useRef<CeremonyContext>(context);

  const recognitionRef = useRef<SpeechRecognitionInstanceLike | null>(null);
  const isRecognitionRunningRef = useRef(false);
  const isRecognitionStartingRef = useRef(false);
  const recognitionStartTimestampRef = useRef(0);
  const lastHeroSpeechEndedAtRef = useRef(0);
  const restartTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const speechDebounceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const accumulatedTranscriptRef = useRef("");
  const lastInterimTranscriptRef = useRef("");
  const utteranceStartTimeRef = useRef(0);

  const currentAudioRef = useRef<HTMLAudioElement | null>(null);
  const pausedHeroAudioRef = useRef<HTMLAudioElement | null>(null);
  const sharedAudioElRef = useRef<HTMLAudioElement | null>(null);
  const audioSafetyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const isMicUnavailableRef = useRef(false);

  const currentTurnAbortControllerRef = useRef<AbortController | null>(null);
  const whisperEnabledRef = useRef(false);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const vadAudioCtxRef = useRef<(AudioContext & { _analyser?: AnalyserNode }) | null>(
    null
  );
  const vadRafIdRef = useRef<number | null>(null);
  const bargeInRafIdRef = useRef<number | null>(null);
  const vadHasSpeechRef = useRef(false);
  const vadSilenceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const whisperRecordingStartRef = useRef(0);
  const speechPlaybackTokenRef = useRef(0);
  const activeTtsControllersRef = useRef<Set<AbortController>>(new Set());
  const currentSpeakingFullTextRef = useRef("");
  const lastHeroSpokenTextRef = useRef("");
  const lastInterruptedHeardTextRef = useRef("");
  const activeRecordingSessionIdRef = useRef(0);
  const lastPlaybackStopReasonRef = useRef<string>("none");
  const fillerBlobUrlsRef = useRef<string[]>([]);
  const fillerAudioRef = useRef<HTMLAudioElement | null>(null);

  const dialogueContainerRef = useRef<HTMLDivElement | null>(null);
  const boardDataRef = useRef<ManifestationBoardData>(boardData);
  const skippedFieldsRef = useRef<string[]>([]);
  const messagesRef = useRef<ChatMessage[]>(messages);

  useEffect(() => {
    contextRef.current = context;
  }, [context]);

  useEffect(() => {
    boardDataRef.current = boardData;
  }, [boardData]);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  useEffect(() => {
    if (dialogueContainerRef.current) {
      dialogueContainerRef.current.scrollTop =
        dialogueContainerRef.current.scrollHeight;
    }
  }, [messages]);

  // dialogueContainerRef is reused for both the chat transcript and the Manifestation
  // Board (swapped by activeTab). Its scrollTop carries over from whichever was viewed
  // last -- without this, opening the Board right after a long chat (which the effect
  // above keeps scrolled to the bottom) lands already scrolled down, hiding the title
  // and Export button at the top.
  useEffect(() => {
    if (dialogueContainerRef.current) {
      dialogueContainerRef.current.scrollTop = 0;
    }
  }, [activeTab]);

  const updateStatus = useCallback((text: string, color: StatusColor) => {
    if (isMicUnavailableRef.current && text.startsWith("Hero is listening")) {
      setStatusLabel("Microphone unavailable. You can keep chatting by text.");
      setStatusColor("amber");
      return;
    }
    setStatusLabel(text);
    setStatusColor(color);
  }, []);

  const continueByText = useCallback(() => {
    isMicUnavailableRef.current = true;
    setChatPlaceholder("Type a message...");
    updateStatus("Microphone unavailable. You can keep chatting by text.", "amber");
  }, [updateStatus]);

  const appendMessage = useCallback(
    (
      speaker: "hero" | "user",
      text: string,
      wasInterrupted = false,
      stageName = ""
    ) => {
      const timeStr = new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      });
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
          speaker,
          text,
          timestamp: timeStr,
          wasInterrupted,
          stageName,
        },
      ]);
    },
    []
  );

  const stopAudio = useCallback((reason: string = "explicit_stop") => {
    speechPlaybackTokenRef.current += 1;
    lastPlaybackStopReasonRef.current = reason;
    if (process.env.NODE_ENV !== "production") {
      console.debug("[HeroVoice] stopAudio", { reason, wasSpeaking: isHeroSpeakingRef.current });
    }
    // Snapshot how much of Hero's response was actually played before interruption
    if (isHeroSpeakingRef.current && currentSpeakingFullTextRef.current) {
      const fullTxt = currentSpeakingFullTextRef.current;
      lastHeroSpokenTextRef.current = fullTxt;
      lastHeroSpeechEndedAtRef.current = Date.now();
      const el = currentAudioRef.current;
      let heardRatio = 0.25;
      if (el && Number.isFinite(el.duration) && el.duration > 0) {
        heardRatio = Math.max(0, Math.min(1, el.currentTime / el.duration));
      }
      const cutoffChars = Math.max(0, Math.floor(fullTxt.length * heardRatio));
      lastInterruptedHeardTextRef.current = fullTxt.slice(0, cutoffChars).replace(/\s+\S*$/, "").trim();
    }
    currentSpeakingFullTextRef.current = "";
    // Abort any pending/prefetching TTS requests immediately
    activeTtsControllersRef.current.forEach((ctrl) => {
      try {
        ctrl.abort(new DOMException(`Playback stopped: ${reason}`, "AbortError"));
      } catch {}
    });
    activeTtsControllersRef.current.clear();

    if (audioSafetyTimerRef.current) {
      clearTimeout(audioSafetyTimerRef.current);
      audioSafetyTimerRef.current = null;
    }
    if (fillerAudioRef.current) {
      try {
        fillerAudioRef.current.pause();
        fillerAudioRef.current.currentTime = 0;
      } catch {}
      fillerAudioRef.current = null;
    }
    if (currentAudioRef.current) {
      currentAudioRef.current.onplaying = null;
      currentAudioRef.current.onended = null;
      currentAudioRef.current.onerror = null;
      currentAudioRef.current.volume = 1.0;
      currentAudioRef.current.pause();
      currentAudioRef.current.currentTime = 0;
      currentAudioRef.current = null;
    }
    if (bargeInRafIdRef.current) {
      cancelAnimationFrame(bargeInRafIdRef.current);
      bargeInRafIdRef.current = null;
    }
    isHeroSpeakingRef.current = false;
    setIsHeroSpeaking(false);
  }, []);

  const stopRecognitionSafe = useCallback(() => {
    // Invalidate any in-flight MediaRecorder session BEFORE stopping so stale onstop callbacks never submit STT
    activeRecordingSessionIdRef.current += 1;
    if (restartTimerRef.current) {
      clearTimeout(restartTimerRef.current);
      restartTimerRef.current = null;
    }
    if (vadSilenceTimerRef.current) {
      clearTimeout(vadSilenceTimerRef.current);
      vadSilenceTimerRef.current = null;
    }
    if (vadRafIdRef.current) {
      cancelAnimationFrame(vadRafIdRef.current);
      vadRafIdRef.current = null;
    }
    vadHasSpeechRef.current = false;
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state === "recording"
    ) {
      try {
        mediaRecorderRef.current.stop();
      } catch {}
    }
    isRecognitionStartingRef.current = false;
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {}
    }
    isRecognitionRunningRef.current = false;
  }, []);

  const stopWhisperStream = useCallback(() => {
    stopRecognitionSafe();
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (vadAudioCtxRef.current) {
      try {
        vadAudioCtxRef.current.close();
      } catch {}
      vadAudioCtxRef.current = null;
    }
  }, [stopRecognitionSafe]);

  const preloadFillers = useCallback(async () => {
    for (const url of fillerBlobUrlsRef.current) {
      try {
        URL.revokeObjectURL(url);
      } catch {}
    }
    fillerBlobUrlsRef.current = [];
    const voice = selectedVoiceRef.current;
    const urls = await Promise.all(
      FILLER_PHRASES.map(async (phrase) => {
        try {
          const resp = await fetch(
            `/api/tts?text=${encodeURIComponent(phrase)}&voice=${encodeURIComponent(
              voice
            )}&rate=${encodeURIComponent("+0%")}&pitch=${encodeURIComponent("+0Hz")}`
          );
          if (!resp.ok) return null;
          const blob = await resp.blob();
          return URL.createObjectURL(blob);
        } catch {
          return null;
        }
      })
    );
    fillerBlobUrlsRef.current = urls.filter((u): u is string => Boolean(u));
  }, []);

  const playSubtleFiller = useCallback(() => {
    if (
      !isCallActiveRef.current ||
      isHeroSpeakingRef.current ||
      isMutedRef.current ||
      fillerBlobUrlsRef.current.length === 0
    ) {
      return;
    }
    const pool = fillerBlobUrlsRef.current;
    const url = pool[Math.floor(Math.random() * pool.length)];
    try {
      if (fillerAudioRef.current) {
        fillerAudioRef.current.pause();
      }
      const filler = new Audio(url);
      filler.volume = 0.55;
      fillerAudioRef.current = filler;
      filler.onended = () => {
        if (fillerAudioRef.current === filler) {
          fillerAudioRef.current = null;
        }
      };
      filler.play().catch(() => {});
    } catch {}
  }, []);

  useEffect(() => {
    if (!currentSessionIdRef.current) {
      const nextId = createSessionId();
      currentSessionIdRef.current = nextId;
      setSessionId(nextId);
    }
    fetch("/api/stt/status")
      .then((r) => r.json())
      .then((d) => {
        whisperEnabledRef.current = Boolean(d.whisper_enabled);
      })
      .catch(() => {
        whisperEnabledRef.current = false;
      });

    return () => {
      stopAudio();
      stopWhisperStream();
      for (const url of fillerBlobUrlsRef.current) {
        try {
          URL.revokeObjectURL(url);
        } catch {}
      }
      fillerBlobUrlsRef.current = [];
    };
  }, [stopAudio, stopWhisperStream]);

  // Forward declarations via refs so mutual recursion between STT, playSpeech, sendTurn stays clean
  const initSpeechRecognitionRef = useRef<() => void>(() => {});
  const startRecognitionSafeRef = useRef<() => void>(() => {});
  const startWhisperListeningRef = useRef<() => Promise<void>>(async () => {});
  const playSpeechRef = useRef<
    (
      text: string,
      onPlayCallback?: (() => void) | null,
      audioBase64?: string | null,
      directAudioUrl?: string | null
    ) => Promise<void>
  >(async () => {});

  const endCall = useCallback(() => {
    isCallActiveRef.current = false;
    isSessionPausedRef.current = false;
    setIsCallActive(false);
    setIsSessionPaused(false);
    pausedHeroAudioRef.current = null;
    isTurnInFlightRef.current = false;
    accumulatedTranscriptRef.current = "";
    lastInterimTranscriptRef.current = "";
    if (speechDebounceTimerRef.current) {
      clearTimeout(speechDebounceTimerRef.current);
      speechDebounceTimerRef.current = null;
    }
    if (currentTurnAbortControllerRef.current) {
      try {
        currentTurnAbortControllerRef.current.abort();
      } catch {}
      currentTurnAbortControllerRef.current = null;
    }
    stopAudio();
    stopWhisperStream();

    if (!isCeremonyFinishedRef.current) {
      fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: currentSessionIdRef.current }),
      }).catch(() => {});
    }

    setCoreState("core-idle");
    updateStatus(
      isCeremonyFinishedRef.current ? "Ceremony Complete ✦" : "Ceremony Closed",
      isCeremonyFinishedRef.current ? "emerald" : "slate"
    );
  }, [stopAudio, stopWhisperStream, updateStatus]);

  const applyTurnResponse = useCallback(
    (data: TurnApiResponse, skipAudio = false) => {
      if (data.session_id) {
        currentSessionIdRef.current = data.session_id;
        setSessionId(data.session_id);
      }
      currentStageRef.current = data.current_stage;
      setCurrentStage(data.current_stage);

      if (data.user_name) {
        const nextName = data.user_name;
        setContext((prev) => ({ ...prev, user_name: nextName }));
      }

      if (data.emotion) {
        const em: EmotionFeedback = data.emotion;
        document.documentElement.style.setProperty("--core-glow", em.color);
        setRingColor(em.color);
        currentVoiceRateRef.current = em.voice_rate || "+0%";
        currentVoicePitchRef.current = em.voice_pitch || "+0Hz";
      }

      if (data.manifestation_board) {
        boardDataRef.current = data.manifestation_board;
        setBoardData(data.manifestation_board);
      }
      if (Array.isArray(data.skipped_fields)) {
        skippedFieldsRef.current = data.skipped_fields;
      }

      isTurnInFlightRef.current = false;

      const stageNameForMsg = data.stage_name || "";
      let heroMessageShown = false;
      const showHeroMessage = () => {
        if (heroMessageShown) return;
        heroMessageShown = true;
        appendMessage("hero", data.hero_response, false, stageNameForMsg);
      };

      if (data.is_finished) {
        isCeremonyFinishedRef.current = true;
        setIsCeremonyFinished(true);
        setActiveTab("board");
        stopRecognitionSafe();
      }

      if (skipAudio) {
        showHeroMessage();
      } else {
        // Reveal Hero's text bubble immediately if TTS is interrupted or skipped,
        // while still syncing audio playback cleanly.
        showHeroMessage();
        playSpeechRef.current(
          data.hero_response,
          showHeroMessage,
          data.audio_base64 || null
        );
      }

    },
    [appendMessage, stopRecognitionSafe]
  );

  // Sends the /api/chat request for a turn that has already been appended to the
  // transcript. Retries transient network failures internally (without re-appending
  // the user's message) and, if every attempt fails, leaves enough state behind for
  // retryLastTurn() to resume cleanly instead of freezing the UI.
  const performTurnRequest = useCallback(
    async (
      userMessage: string,
      wasInterrupted: boolean,
      durationSec: number,
      isManualText: boolean
    ) => {
      if (currentTurnAbortControllerRef.current) {
        try {
          currentTurnAbortControllerRef.current.abort();
        } catch {}
      }
      const controller = new AbortController();
      currentTurnAbortControllerRef.current = controller;

      const MAX_ATTEMPTS = 3;
      const turnId = crypto.randomUUID();
      for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
        let timedOut = false;
        const attemptController = new AbortController();
        const onParentAbort = () => attemptController.abort();
        controller.signal.addEventListener("abort", onParentAbort, { once: true });
        const attemptTimer = setTimeout(() => {
          timedOut = true;
          attemptController.abort();
        }, 20000);
        try {
          const requestBody = JSON.stringify({
            session_id: currentSessionIdRef.current,
            turn_id: turnId,
            dashboard_token: dashboardTokenRef.current,
            user_message: userMessage,
            was_interrupted: wasInterrupted,
            interrupted_heard_text: wasInterrupted ? lastInterruptedHeardTextRef.current : "",
            current_stage: currentStageRef.current,
            voice: selectedVoiceRef.current,
            context: {
              ...contextRef.current,
              elapsed_seconds: callStartedAtRef.current ? (Date.now() - callStartedAtRef.current) / 1000 : 0,
              manifestation_board: boardDataRef.current,
              skipped_fields: skippedFieldsRef.current,
              recent_history: messagesRef.current.slice(-12).map((m) => ({
                speaker: m.speaker,
                text: m.text,
              })),
            },
            audio_duration_sec: durationSec,
          });

          let data: TurnApiResponse | null = null;
          let audibleStreamStarted = false;
          // Attempt SSE streaming first and begin audible playback on segment 0 while later segments stream
          try {
            const streamResp = await fetch("/api/chat-stream", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              signal: attemptController.signal,
              body: requestBody,
            });
            const ctype = streamResp.headers.get("content-type") || "";
            if (streamResp.ok && ctype.includes("text/event-stream") && streamResp.body) {
              const reader = streamResp.body.getReader();
              const decoder = new TextDecoder();
              let sseBuf = "";
              const segAudioPromises: Promise<{ url: string | null; text: string; pauseBeforeMs: number }>[] = [];
              let streamClosed = false;
              let playerRunning = false;
              const myStreamToken = (speechPlaybackTokenRef.current += 1);
              const streamTempUrls: string[] = [];

              const runOrderedAudioQueue = async () => {
                if (playerRunning) return;
                playerRunning = true;
                let idx = 0;
                const playedParts: string[] = [];
                try {
                  while (true) {
                    if (speechPlaybackTokenRef.current !== myStreamToken) break;
                    if (idx >= segAudioPromises.length) {
                      if (streamClosed) break;
                      await new Promise((r) => setTimeout(r, 30));
                      continue;
                    }
                    const item = await segAudioPromises[idx];
                    idx += 1;
                    if (speechPlaybackTokenRef.current !== myStreamToken) break;
                    if (!item?.url) continue;
                    if (item.pauseBeforeMs) {
                      await new Promise((resolve) => setTimeout(resolve, item.pauseBeforeMs));
                      if (speechPlaybackTokenRef.current !== myStreamToken) break;
                    }

                    const el = sharedAudioElRef.current || new Audio();
                    currentAudioRef.current = el;
                    el.volume = 1.0;
                    if (!audibleStreamStarted) {
                      audibleStreamStarted = true;
                      isHeroSpeakingRef.current = true;
                      setIsHeroSpeaking(true);
                      setCoreState("core-speaking");
                      updateStatus("Hero is speaking...", "cyan");
                      stopRecognitionSafe();
                      watchForBargeIn();
                    }
                    playedParts.push(item.text);
                    currentSpeakingFullTextRef.current = playedParts.join(" ");
                    lastHeroSpokenTextRef.current = currentSpeakingFullTextRef.current;
                    await new Promise<void>((resolve) => {
                      el.onplaying = null;
                      el.onended = () => {
                        lastPlaybackStopReasonRef.current = "segment_complete";
                        resolve();
                      };
                      el.onerror = () => {
                        lastPlaybackStopReasonRef.current = "playback_error";
                        resolve();
                      };
                      el.src = item.url!;
                      el.play().catch(() => {
                        lastPlaybackStopReasonRef.current = "playback_rejected";
                        resolve();
                      });
                    });
                  }
                } finally {
                  streamTempUrls.forEach((u) => {
                    try {
                      URL.revokeObjectURL(u);
                    } catch {}
                  });
                  if (speechPlaybackTokenRef.current === myStreamToken && audibleStreamStarted) {
                    lastPlaybackStopReasonRef.current = "playback_complete";
                    lastHeroSpeechEndedAtRef.current = Date.now();
                    isHeroSpeakingRef.current = false;
                    setIsHeroSpeaking(false);
                    currentSpeakingFullTextRef.current = "";
                    if (isCeremonyFinishedRef.current) {
                      stopRecognitionSafe();
                      setCoreState("core-idle");
                      updateStatus("Manifestation ready", "emerald");
                    } else if (isCallActiveRef.current) {
                      setCoreState("core-listening");
                      updateStatus("Hero is listening...", "emerald");
                      // 320ms speaker-tail cooldown before reopening mic recorder
                      setTimeout(() => {
                        if (
                          speechPlaybackTokenRef.current === myStreamToken &&
                          isCallActiveRef.current &&
                          !isHeroSpeakingRef.current &&
                          !isCeremonyFinishedRef.current
                        ) {
                          startRecognitionSafe();
                        }
                      }, 320);
                    }
                  }
                }
              };

              while (true) {
                const { done, value } = await reader.read();
                if (done) {
                  streamClosed = true;
                  break;
                }
                sseBuf += decoder.decode(value, { stream: true });
                let nlIdx: number;
                while ((nlIdx = sseBuf.indexOf("\n")) !== -1) {
                  const line = sseBuf.slice(0, nlIdx).trim();
                  sseBuf = sseBuf.slice(nlIdx + 1);
                  if (!line.startsWith("data:")) continue;
                  const ev = JSON.parse(line.slice(5).trim());
                  if (ev.turn_id && ev.turn_id !== turnId) continue;
                  if (ev.event === "segment" && ev.text) {
                    const segText = String(ev.text);
                    const pauseBeforeMs = Math.min(2500, Math.max(0, Number(ev.pause_before_ms) || 0));
                    const ttsCtrl = new AbortController();
                    activeTtsControllersRef.current.add(ttsCtrl);
                    const p = fetch(
                      `/api/tts?text=${encodeURIComponent(segText)}&voice=${encodeURIComponent(selectedVoiceRef.current)}`,
                      { signal: ttsCtrl.signal }
                    )
                      .then(async (r) => {
                        if (!r.ok || speechPlaybackTokenRef.current !== myStreamToken) return { url: null, text: segText, pauseBeforeMs };
                        const blob = await r.blob();
                        const objUrl = URL.createObjectURL(blob);
                        streamTempUrls.push(objUrl);
                        return { url: objUrl, text: segText, pauseBeforeMs };
                      })
                      .catch(() => ({ url: null, text: segText, pauseBeforeMs }))
                      .finally(() => activeTtsControllersRef.current.delete(ttsCtrl));
                    segAudioPromises.push(p);
                    if (segAudioPromises.length === 1) {
                      void runOrderedAudioQueue();
                    }
                  } else if (ev.event === "done") {
                    streamClosed = true;
                    data = ev as TurnApiResponse;
                  } else if (ev.event === "error") {
                    streamClosed = true;
                    throw new Error(ev.error || "Stream error");
                  }
                }
              }
            }
          } catch (streamErr) {
            if (attemptController.signal.aborted || audibleStreamStarted) throw streamErr;
            data = null;
          }

          if (!data) {
            const resp = await fetch("/api/chat", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              signal: attemptController.signal,
              body: requestBody,
            });
            if (!resp.ok) {
              throw new Error(`HTTP ${resp.status}`);
            }
            data = await resp.json();
          }

          clearTimeout(attemptTimer);
          controller.signal.removeEventListener("abort", onParentAbort);

          if (!isCallActiveRef.current && !isManualText) {
            isTurnInFlightRef.current = false;
            return;
          }
          if (currentTurnAbortControllerRef.current !== controller) {
            return;
          }

          lastInterruptedHeardTextRef.current = "";
          lastFailedTurnRef.current = null;
          setTurnError(null);
          if (data) {
            applyTurnResponse(data, audibleStreamStarted);
          }
          return;
        } catch (err: unknown) {
          clearTimeout(attemptTimer);
          controller.signal.removeEventListener("abort", onParentAbort);
          if (err instanceof Error && err.name === "AbortError" && !timedOut) {
            if (currentTurnAbortControllerRef.current === controller) {
              isTurnInFlightRef.current = false;
              setTurnError("Turn was interrupted before Hero could reply — tap retry or speak again.");
              updateStatus("Interrupted — ready to continue", "amber");
            }
            return;
          }
          if (attempt < MAX_ATTEMPTS) {
            updateStatus(
              `Connection hiccup — retrying (${attempt}/${MAX_ATTEMPTS - 1})...`,
              "amber"
            );
            await new Promise((r) => setTimeout(r, attempt * 800));
            continue;
          }
          console.error("Chat turn failed after retries:", err);
          lastFailedTurnRef.current = {
            userMessage,
            wasInterrupted,
            durationSec,
            isManualText,
          };
          setTurnError("Connection lost. Tap retry to continue.");
          updateStatus("Connection lost — tap retry", "rose");
          if (currentTurnAbortControllerRef.current === controller) {
            isTurnInFlightRef.current = false;
          }
        }
      }
    },
    [applyTurnResponse, updateStatus]
  );

  const sendTurn = useCallback(
    async (
      userMessage: string,
      wasInterrupted: boolean,
      durationSec = 0.0,
      isManualText = false
    ) => {
      if (isCeremonyFinishedRef.current && userMessage) return;
      if (isTurnInFlightRef.current && !wasInterrupted && !isManualText) return;

      isTurnInFlightRef.current = true;
      accumulatedTranscriptRef.current = "";
      lastInterimTranscriptRef.current = "";
      if (whisperEnabledRef.current) {
        stopRecognitionSafe();
      }
      if (speechDebounceTimerRef.current) {
        clearTimeout(speechDebounceTimerRef.current);
        speechDebounceTimerRef.current = null;
      }

      if (userMessage) {
        appendMessage("user", userMessage, wasInterrupted);
        if (!isManualText && userMessage.trim().split(/\s+/).length >= 10 &&
            messagesRef.current.filter((message) => message.speaker === "user").length % 4 === 2) {
          playSubtleFiller();
        }
      }

      setCoreState("core-idle");
      updateStatus("Hero is thinking...", "purple");
      setTurnError(null);

      await performTurnRequest(userMessage, wasInterrupted, durationSec, isManualText);
    },
    [appendMessage, performTurnRequest, playSubtleFiller, stopRecognitionSafe, updateStatus]
  );

  useEffect(() => {
    if (!isCallActive || isCeremonyFinished || !callStartedAtRef.current) return;
    const elapsed = Date.now() - callStartedAtRef.current;
    const remaining = Math.max(0, 540_000 - elapsed);
    const hasPendingSpeech = () => Boolean(
      (vadHasSpeechRef.current &&
        (mediaRecorderRef.current?.state === "recording" || audioChunksRef.current.length > 0)) ||
      accumulatedTranscriptRef.current.trim() || lastInterimTranscriptRef.current.trim()
    );
    const reminder = elapsed < 480_000 ? setTimeout(() => {
      if (!isTurnInFlightRef.current && !isHeroSpeakingRef.current &&
          !hasPendingSpeech() && !boardDataRef.current.grounding_story) {
        void sendTurn("", false, 0);
      }
    }, 480_000 - elapsed) : undefined;
    const finishWhenReady = () => {
      if (isCeremonyFinishedRef.current || !isCallActiveRef.current) return;
      // Let the last utterance reach the board before an empty closing turn.
      if (isTurnInFlightRef.current || isHeroSpeakingRef.current || hasPendingSpeech()) {
        timer = setTimeout(finishWhenReady, 200);
        return;
      }
      void sendTurn("", false, 0);
    };
    let timer = setTimeout(finishWhenReady, remaining);
    return () => {
      clearTimeout(timer);
      if (reminder !== undefined) clearTimeout(reminder);
    };
  }, [isCallActive, isCeremonyFinished, sendTurn, sessionId]);

  // Manual recovery path for when performTurnRequest exhausts its automatic retries.
  // Re-sends the exact same turn without calling appendMessage again, so the user's
  // message never gets duplicated in the transcript/history sent to the backend.
  const retryLastTurn = useCallback(() => {
    const pending = lastFailedTurnRef.current;
    if (!pending) return;
    lastFailedTurnRef.current = null;
    setTurnError(null);
    isTurnInFlightRef.current = true;
    updateStatus("Retrying...", "purple");
    performTurnRequest(
      pending.userMessage,
      pending.wasInterrupted,
      pending.durationSec,
      pending.isManualText
    );
  }, [performTurnRequest, updateStatus]);

  const sendVoiceTurn = useCallback(
    async (audioBlob: Blob, mimeType: string, durationSec = 0.0) => {
      if (
        isCeremonyFinishedRef.current ||
        !isCallActiveRef.current ||
        isTurnInFlightRef.current
      )
        return;

      isTurnInFlightRef.current = true;
      setCoreState("core-idle");
      updateStatus("Listening & transcribing...", "cyan");

      const sttController = new AbortController();
      const sttTimer = setTimeout(
        () => sttController.abort(new DOMException("STT request timed out", "TimeoutError")),
        15000
      );
      try {
        const sttUrl = contextRef.current.user_name
          ? `/api/stt?user_name=${encodeURIComponent(contextRef.current.user_name)}`
          : "/api/stt";
        const sttResp = await fetch(sttUrl, {
          method: "POST",
          headers: { "Content-Type": mimeType },
          signal: sttController.signal,
          body: audioBlob,
        });
        clearTimeout(sttTimer);
        if (!isCallActiveRef.current) {
          isTurnInFlightRef.current = false;
          return;
        }
        if (!sttResp.ok) {
          throw new Error(`STT HTTP ${sttResp.status}`);
        }
        const sttData: { success?: boolean; text?: string } = await sttResp.json();
        const transcript = cleanSttTranscript(sttData.text || "");
        if (
          !transcript ||
          transcript.length < 2 ||
          !/[a-zA-Z\u0900-\u097F]/.test(transcript)
        ) {
          isTurnInFlightRef.current = false;
          if (
            isCallActiveRef.current &&
            !isHeroSpeakingRef.current &&
            !isCeremonyFinishedRef.current
          ) {
            startWhisperListeningRef.current();
          }
          return;
        }

        // Reject assistant playback echo: short transcript arriving right after Hero spoke with >=65% word overlap
        const msSinceHeroSpoke = Date.now() - lastHeroSpeechEndedAtRef.current;
        const heroWords = new Set(
          (lastHeroSpokenTextRef.current || "")
            .toLowerCase()
            .replace(/[^a-z0-9\s]/g, "")
            .split(/\s+/)
            .filter((w) => w.length >= 3)
        );
        const userWords = transcript
          .toLowerCase()
          .replace(/[^a-z0-9\s]/g, "")
          .split(/\s+/)
          .filter((w) => w.length >= 3);
        const overlapCount = userWords.filter((w) => heroWords.has(w)).length;
        const isProbableEcho =
          msSinceHeroSpoke < 3500 &&
          userWords.length >= 2 &&
          userWords.length <= 12 &&
          overlapCount / userWords.length >= 0.65;
        if (isProbableEcho) {
          if (process.env.NODE_ENV !== "production") {
            console.debug("[HeroVoice] rejected probable assistant echo:", transcript);
          }
          isTurnInFlightRef.current = false;
          if (
            isCallActiveRef.current &&
            !isHeroSpeakingRef.current &&
            !isCeremonyFinishedRef.current
          ) {
            startWhisperListeningRef.current();
          }
          return;
        }

        // Release lock so sendTurn immediately renders the user's
        // transcript bubble and sends /api/chat without waiting on STT+LLM together.
        isTurnInFlightRef.current = false;
        await sendTurn(transcript, false, durationSec, false);
      } catch (err: unknown) {
        clearTimeout(sttTimer);
        isTurnInFlightRef.current = false;
        const isAbort =
          err instanceof Error && (err.name === "AbortError" || err.name === "TimeoutError");
        if (isAbort) {
          updateStatus("Listening again...", "cyan");
        } else {
          console.warn("Voice STT turn error:", err);
        }
        if (
          isCallActiveRef.current &&
          !isHeroSpeakingRef.current &&
          !isCeremonyFinishedRef.current
        ) {
          startWhisperListeningRef.current();
        }
      }
    },
    [sendTurn, updateStatus]
  );

  const initWhisperVAD = useCallback(async (): Promise<boolean> => {
    if (isMicUnavailableRef.current) return false;
    if (mediaStreamRef.current) return true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: 16000,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
        },
      });
      if (process.env.NODE_ENV !== "production") {
        const trackSettings = stream.getAudioTracks()[0]?.getSettings?.();
        console.debug("[HeroVoice] mic track settings:", trackSettings);
      }
      mediaStreamRef.current = stream;
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      const ctx = new AudioCtx() as AudioContext & { _analyser?: AnalyserNode };
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);
      ctx._analyser = analyser;
      vadAudioCtxRef.current = ctx;
      return true;
    } catch (e) {
      if (
        !navigator.mediaDevices?.getUserMedia ||
        (e instanceof DOMException && ["NotAllowedError", "NotFoundError", "SecurityError"].includes(e.name))
      ) {
        continueByText();
        return false;
      }
      whisperEnabledRef.current = false;
      return false;
    }
  }, [continueByText]);

  const initSpeechRecognition = useCallback(() => {
    if (isMicUnavailableRef.current) return;
    const win = window as unknown as {
      SpeechRecognition?: new () => SpeechRecognitionInstanceLike;
      webkitSpeechRecognition?: new () => SpeechRecognitionInstanceLike;
    };
    const SpeechRecognition =
      win.SpeechRecognition || win.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      continueByText();
      return;
    }

    if (recognitionRef.current) return;

    const rec = new SpeechRecognition();
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 3;
    rec.lang = "en-IN";

    rec.onstart = () => {
      isRecognitionStartingRef.current = false;
      isRecognitionRunningRef.current = true;
      if (!isHeroSpeakingRef.current) {
        setCoreState("core-listening");
        updateStatus("Hero is listening... (Speak freely)", "emerald");
      }
      utteranceStartTimeRef.current = Date.now();
    };

    rec.onspeechstart = () => {
      if (isHeroSpeakingRef.current) return;
      setCoreState("core-listening");
      updateStatus("Hearing your voice...", "cyan");
      if (speechDebounceTimerRef.current) {
        clearTimeout(speechDebounceTimerRef.current);
        speechDebounceTimerRef.current = null;
      }
    };

    rec.onspeechend = () => {
      if (
        isHeroSpeakingRef.current ||
        isTurnInFlightRef.current ||
        isCeremonyFinishedRef.current ||
        !isCallActiveRef.current
      )
        return;
      if (speechDebounceTimerRef.current) {
        clearTimeout(speechDebounceTimerRef.current);
      }
      speechDebounceTimerRef.current = setTimeout(() => {
        if (
          isHeroSpeakingRef.current ||
          isTurnInFlightRef.current ||
          isCeremonyFinishedRef.current ||
          !isCallActiveRef.current
        )
          return;
        const textToSend = cleanSttTranscript(
          `${accumulatedTranscriptRef.current} ${lastInterimTranscriptRef.current}`
        );
        if (textToSend.length > 0 && /[a-zA-Z\u0900-\u097F]{2,}/.test(textToSend)) {
          const durationSec = Math.max(
            0.5,
            (Date.now() - utteranceStartTimeRef.current) / 1000
          );
          accumulatedTranscriptRef.current = "";
          lastInterimTranscriptRef.current = "";
          setChatPlaceholder("Type a thought or speak freely...");
          sendTurn(textToSend, false, durationSec);
          utteranceStartTimeRef.current = Date.now();
        }
      }, computeAdaptiveEndpointMs(`${accumulatedTranscriptRef.current} ${lastInterimTranscriptRef.current}`, Date.now() - utteranceStartTimeRef.current));
    };

    rec.onresult = (event: SpeechRecognitionEventLike) => {
      if (
        isHeroSpeakingRef.current ||
        isTurnInFlightRef.current ||
        isCeremonyFinishedRef.current ||
        !isCallActiveRef.current
      )
        return;
      if (Date.now() - lastHeroSpeechEndedAtRef.current < 500) return;

      let interimTranscript = "";
      let finalTranscript = "";

      for (let i = event.resultIndex; i < event.results.length; ++i) {
        const item = event.results[i];
        if (item.isFinal) {
          finalTranscript += ` ${pickBestAlternative(item)}`;
        } else {
          interimTranscript += ` ${item[0].transcript}`;
        }
      }

      if (finalTranscript.trim()) {
        accumulatedTranscriptRef.current =
          `${accumulatedTranscriptRef.current} ${finalTranscript}`.trim();
      }
      lastInterimTranscriptRef.current = interimTranscript.trim();

      const currentText =
        `${accumulatedTranscriptRef.current} ${interimTranscript}`.trim();
      if (currentText) {
        setChatPlaceholder(`Listening: "${currentText}"...`);
        updateStatus(`Hearing: "${currentText.slice(0, 30)}..."`, "cyan");
      }

      if (currentText.length > 0) {
        if (speechDebounceTimerRef.current) {
          clearTimeout(speechDebounceTimerRef.current);
        }
        speechDebounceTimerRef.current = setTimeout(() => {
          if (
            isHeroSpeakingRef.current ||
            isTurnInFlightRef.current ||
            isCeremonyFinishedRef.current ||
            !isCallActiveRef.current
          )
            return;
          const textToSend = cleanSttTranscript(
            `${accumulatedTranscriptRef.current} ${lastInterimTranscriptRef.current}`
          );
          if (textToSend.length > 0 && /[a-zA-Z\u0900-\u097F]{2,}/.test(textToSend)) {
            const durationSec = Math.max(
              0.5,
              (Date.now() - utteranceStartTimeRef.current) / 1000
            );
            accumulatedTranscriptRef.current = "";
            lastInterimTranscriptRef.current = "";
            setChatPlaceholder("Type a thought or speak freely...");
            sendTurn(textToSend, false, durationSec);
            utteranceStartTimeRef.current = Date.now();
          }
        }, computeAdaptiveEndpointMs(currentText, Date.now() - utteranceStartTimeRef.current));
      }
    };

    rec.onerror = (event: { error: string }) => {
      isRecognitionStartingRef.current = false;
      if (event.error === "no-speech" || event.error === "aborted") return;
      if (["not-allowed", "service-not-allowed", "audio-capture"].includes(event.error)) {
        isRecognitionRunningRef.current = false;
        continueByText();
      }
    };

    rec.onend = () => {
      isRecognitionRunningRef.current = false;
      isRecognitionStartingRef.current = false;
      if (
        isCallActiveRef.current &&
        !isMicUnavailableRef.current &&
        !isMutedRef.current &&
        !isHeroSpeakingRef.current &&
        !isTurnInFlightRef.current &&
        !isCeremonyFinishedRef.current
      ) {
        if (restartTimerRef.current) clearTimeout(restartTimerRef.current);
        restartTimerRef.current = setTimeout(() => {
          if (
            isCallActiveRef.current &&
            !isMutedRef.current &&
            !isHeroSpeakingRef.current &&
            !isTurnInFlightRef.current &&
            !isCeremonyFinishedRef.current
          ) {
            recognitionRef.current = null;
            initSpeechRecognitionRef.current();
            startRecognitionSafeRef.current();
          }
        }, 250);
      }
    };

    recognitionRef.current = rec;
  }, [continueByText, sendTurn, updateStatus]);

  const startWhisperListening = useCallback(async () => {
    if (
      !isCallActiveRef.current ||
      isMicUnavailableRef.current ||
      isMutedRef.current ||
      isHeroSpeakingRef.current ||
      isTurnInFlightRef.current ||
      isCeremonyFinishedRef.current
    )
      return;

    const ok = await initWhisperVAD();
    if (!ok) {
      initSpeechRecognition();
      startRecognitionSafeRef.current();
      return;
    }

    const ctx = vadAudioCtxRef.current;
    if (ctx && ctx.state === "suspended") {
      try {
        await ctx.resume();
      } catch {}
    }

    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state === "recording"
    ) {
      vadHasSpeechRef.current = false;
      try {
        mediaRecorderRef.current.stop();
      } catch {}
    }

    audioChunksRef.current = [];
    vadHasSpeechRef.current = false;
    whisperRecordingStartRef.current = Date.now();

    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : MediaRecorder.isTypeSupported("audio/mp4")
      ? "audio/mp4"
      : "audio/webm";

    let recorder: MediaRecorder;
    try {
      recorder = new MediaRecorder(mediaStreamRef.current!, {
        mimeType,
        audioBitsPerSecond: 12000,
      });
    } catch {
      recorder = new MediaRecorder(mediaStreamRef.current!, { mimeType });
    }
    const myRecSessionId = ++activeRecordingSessionIdRef.current;
    mediaRecorderRef.current = recorder;

    recorder.ondataavailable = (e) => {
      if (myRecSessionId !== activeRecordingSessionIdRef.current) return;
      if (!e.data || e.data.size === 0) return;
      if (vadHasSpeechRef.current) {
        audioChunksRef.current.push(e.data);
        return;
      }
      // Before speech starts, keep the container header chunk[0] plus up to 3
      // recent pre-roll chunks (~750ms) so the start of speech is never clipped.
      if (audioChunksRef.current.length === 0) {
        audioChunksRef.current.push(e.data);
      } else {
        const header = audioChunksRef.current[0];
        const preRoll = audioChunksRef.current.slice(1).slice(-2);
        audioChunksRef.current = [header, ...preRoll, e.data];
      }
    };

    recorder.onstop = async () => {
      if (
        myRecSessionId !== activeRecordingSessionIdRef.current ||
        isHeroSpeakingRef.current ||
        !isCallActiveRef.current ||
        isCeremonyFinishedRef.current ||
        !vadHasSpeechRef.current ||
        audioChunksRef.current.length === 0
      ) {
        audioChunksRef.current = [];
        return;
      }
      const blob = new Blob(audioChunksRef.current, { type: mimeType });
      audioChunksRef.current = [];
      const rawDurationSec =
        (Date.now() - whisperRecordingStartRef.current) / 1000;
      // Too small/short a clip is almost always a noise blip rather than real
      // speech, even if the VAD briefly latched on — drop it and keep listening.
      if (blob.size < 400 || rawDurationSec < 0.15) {
        if (
          isCallActiveRef.current &&
          !isHeroSpeakingRef.current &&
          !isTurnInFlightRef.current &&
          !isCeremonyFinishedRef.current
        ) {
          startWhisperListeningRef.current();
        }
        return;
      }
      const durationSec = Math.max(0.5, rawDurationSec);
      await sendVoiceTurn(blob, mimeType, durationSec);
    };

    recorder.start(120);
    setCoreState("core-listening");
    updateStatus("Hero is listening (Whisper HD)... (Speak freely)", "emerald");

    const analyser = ctx?._analyser;
    if (!analyser) return;
    const buf = new Uint8Array(analyser.fftSize);
    let speechCandidateStart = 0;

    // Rolling ambient noise floor, sampled only while we're not mid-utterance,
    // so distant chatter/room hum doesn't get mistaken for the user speaking.
    // Seeded a little above true silence so a near-silent room doesn't make
    // the floor (and therefore the speech threshold) collapse to ~0.
    let ambientRms = 0.01;
    let ambientSampleCount = 0;
    const MIN_SPEECH_RMS = 0.014;
    const AMBIENT_MULTIPLIER = 1.75;
    const SPEECH_SUSTAIN_MS = 90;
    const vadCalibrateUntil = Date.now() + 120;

    const monitorVolume = () => {
      if (
        !isCallActiveRef.current ||
        isMutedRef.current ||
        isHeroSpeakingRef.current ||
        isTurnInFlightRef.current ||
        isCeremonyFinishedRef.current ||
        !mediaRecorderRef.current ||
        mediaRecorderRef.current.state !== "recording"
      ) {
        return;
      }

      analyser.getByteTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) {
        const v = (buf[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / buf.length);
      // Hysteresis: higher threshold to enter speech, gentler threshold to stay in speech
      // so quieter mid-sentence syllables aren't dropped as silence.
      const speechThreshold = vadHasSpeechRef.current
        ? Math.max(0.009, ambientRms * 1.35)
        : Math.max(MIN_SPEECH_RMS, ambientRms * AMBIENT_MULTIPLIER);

      // During the brief 120ms settle window, cap calibration sample so immediate speech never raises the noise floor.
      if (Date.now() < vadCalibrateUntil) {
        ambientSampleCount += 1;
        ambientRms += (Math.min(rms, 0.025) - ambientRms) / Math.min(ambientSampleCount, 20);
        vadRafIdRef.current = requestAnimationFrame(monitorVolume);
        return;
      }

      if (rms > speechThreshold) {
        if (!speechCandidateStart) speechCandidateStart = Date.now();
        if (
          !vadHasSpeechRef.current &&
          Date.now() - speechCandidateStart >= SPEECH_SUSTAIN_MS
        ) {
          vadHasSpeechRef.current = true;
          utteranceStartTimeRef.current = Date.now();
          updateStatus("Hearing your voice (Whisper HD)...", "cyan");
        }
        // Cap a single utterance at 18s so continuous room noise never locks the mic forever.
        if (
          vadHasSpeechRef.current &&
          Date.now() - utteranceStartTimeRef.current >= 18000 &&
          mediaRecorderRef.current?.state === "recording"
        ) {
          mediaRecorderRef.current.stop();
          return;
        }
        if (vadSilenceTimerRef.current) {
          clearTimeout(vadSilenceTimerRef.current);
          vadSilenceTimerRef.current = null;
        }
      } else {
        speechCandidateStart = 0;
        // Only let quiet frames update the noise floor while we're not
        // already mid-utterance, otherwise a pause between words would drag
        // the floor (and threshold) down and make the VAD over-trigger.
        if (!vadHasSpeechRef.current) {
          ambientSampleCount += 1;
          ambientRms +=
            (rms - ambientRms) / Math.min(ambientSampleCount, 50);
        }
        if (vadHasSpeechRef.current && !vadSilenceTimerRef.current) {
          const spokenMs = Date.now() - utteranceStartTimeRef.current;
          // Give natural breathing/thinking room so mid-sentence pauses aren't cut off.
          const pauseMs = spokenMs < 2000 ? 1600 : 2200;
          vadSilenceTimerRef.current = setTimeout(() => {
            vadSilenceTimerRef.current = null;
            if (
              mediaRecorderRef.current &&
              mediaRecorderRef.current.state === "recording"
            ) {
              mediaRecorderRef.current.stop();
            }
          }, pauseMs);
        }
      }
      vadRafIdRef.current = requestAnimationFrame(monitorVolume);
    };
    vadRafIdRef.current = requestAnimationFrame(monitorVolume);
  }, [
    initSpeechRecognition,
    initWhisperVAD,
    sendVoiceTurn,
    updateStatus,
  ]);

  const startRecognitionSafe = useCallback(() => {
    if (
      !isCallActiveRef.current ||
      isMicUnavailableRef.current ||
      isMutedRef.current ||
      isHeroSpeakingRef.current ||
      isCeremonyFinishedRef.current
    )
      return;

    if (whisperEnabledRef.current) {
      startWhisperListening();
      return;
    }

    if (
      isRecognitionStartingRef.current &&
      Date.now() - recognitionStartTimestampRef.current > 2500
    ) {
      isRecognitionStartingRef.current = false;
    }
    if (isRecognitionRunningRef.current || isRecognitionStartingRef.current)
      return;
    if (!recognitionRef.current) initSpeechRecognition();
    if (!recognitionRef.current) return;

    isRecognitionStartingRef.current = true;
    recognitionStartTimestampRef.current = Date.now();
    try {
      recognitionRef.current.start();
    } catch (err: unknown) {
      isRecognitionStartingRef.current = false;
      if (err instanceof Error && err.name === "InvalidStateError") {
        setTimeout(() => {
          if (
            isCallActiveRef.current &&
            !isMutedRef.current &&
            !isCeremonyFinishedRef.current &&
            !isRecognitionRunningRef.current &&
            !isRecognitionStartingRef.current
          ) {
            recognitionRef.current = null;
            initSpeechRecognitionRef.current();
            startRecognitionSafeRef.current();
          }
        }, 300);
      }
    }
  }, [initSpeechRecognition, startWhisperListening]);

  const stopBargeInWatch = useCallback(() => {
    if (bargeInRafIdRef.current) {
      cancelAnimationFrame(bargeInRafIdRef.current);
      bargeInRafIdRef.current = null;
    }
  }, []);

  // Real voice-triggered barge-in: while Hero's audio is playing, keep a lightweight mic-volume
  // watch running. The instant the user actually starts talking (not background noise), cut
  // Hero's playback and immediately start listening — capturing what they're already saying,
  // instead of requiring a manual click to interrupt.
  const watchForBargeIn = useCallback(async () => {
    if (isMutedRef.current || !isCallActiveRef.current) return;
    const ok = await initWhisperVAD();
    if (!ok) return; // Mic unavailable (denied/unsupported) — falls back to manual click-to-interrupt only.

    const ctx = vadAudioCtxRef.current;
    const analyser = ctx?._analyser;
    if (!analyser) return;

    stopBargeInWatch();
    const buf = new Uint8Array(analyser.fftSize);
    let candidateStart = 0;
    let ambientRms = 0.02;
    const watchStartedAt = Date.now();
    // Require deliberate, sustained close-mic speech so background noise, taps, or Hero's own speaker bleed never interrupt.
    const BARGE_IN_MIN_RMS = 0.075;
    const BARGE_IN_STAGE1_MS = 180;
    const BARGE_IN_SUSTAIN_MS = 420;
    const BARGE_IN_GRACE_MS = 500;
    let duckedForCandidate = false;

    const tick = () => {
      if (
        !isHeroSpeakingRef.current ||
        isMutedRef.current ||
        !isCallActiveRef.current ||
        isCeremonyFinishedRef.current
      ) {
        if (currentAudioRef.current) currentAudioRef.current.volume = 1.0;
        bargeInRafIdRef.current = null;
        return;
      }

      analyser.getByteTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) {
        const v = (buf[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / buf.length);

      if (Date.now() - watchStartedAt < BARGE_IN_GRACE_MS) {
        ambientRms = ambientRms * 0.85 + rms * 0.15;
        bargeInRafIdRef.current = requestAnimationFrame(tick);
        return;
      }

      const dynamicThreshold = Math.max(BARGE_IN_MIN_RMS, ambientRms * 2.6);
      if (rms <= dynamicThreshold) {
        ambientRms = ambientRms * 0.96 + rms * 0.04;
      }

      if (rms > dynamicThreshold) {
        if (!candidateStart) candidateStart = Date.now();
        const elapsed = Date.now() - candidateStart;
        // Stage 1: Probable human speech — duck playback instead of immediately hard-killing it
        if (!duckedForCandidate && elapsed >= BARGE_IN_STAGE1_MS) {
          duckedForCandidate = true;
          if (currentAudioRef.current) currentAudioRef.current.volume = 0.25;
        }
        // Stage 2: Confirmed sustained interruption
        if (elapsed >= BARGE_IN_SUSTAIN_MS) {
          bargeInRafIdRef.current = null;
          stopAudio("user_interruption");
          setCoreState("core-interrupted");
          updateStatus("Got it — go ahead...", "cyan");
          if (whisperEnabledRef.current) {
            startWhisperListening();
          } else {
            initSpeechRecognition();
            startRecognitionSafe();
          }
          return;
        }
      } else {
        // Brief backchannel ("hmm", "yeah") or noise spike dropped before confirmation: resume cleanly
        if (duckedForCandidate && currentAudioRef.current) {
          currentAudioRef.current.volume = 1.0;
        }
        duckedForCandidate = false;
        candidateStart = 0;
      }
      bargeInRafIdRef.current = requestAnimationFrame(tick);
    };
    bargeInRafIdRef.current = requestAnimationFrame(tick);
  }, [
    initSpeechRecognition,
    initWhisperVAD,
    startRecognitionSafe,
    startWhisperListening,
    stopAudio,
    stopBargeInWatch,
    updateStatus,
  ]);

  const playSpeech = useCallback(
    async (
      text: string,
      onPlayCallback: (() => void) | null = null,
      audioBase64: string | null = null,
      directAudioUrl: string | null = null
    ) => {
      stopAudio();
      stopRecognitionSafe();
      const myToken = ++speechPlaybackTokenRef.current;
      isHeroSpeakingRef.current = true;
      setIsHeroSpeaking(true);
      setCoreState("core-speaking");
      updateStatus("Hero is speaking...", "purple");

      let messageRendered = false;
      const revealMessage = () => {
        if (!messageRendered && onPlayCallback) {
          messageRendered = true;
          onPlayCallback();
        }
      };

      const buildTtsUrl = (chunkText: string) =>
        `/api/tts?text=${encodeURIComponent(
          chunkText
        )}&voice=${encodeURIComponent(
          selectedVoiceRef.current
        )}&rate=${encodeURIComponent(
          currentVoiceRateRef.current
        )}&pitch=${encodeURIComponent(currentVoicePitchRef.current)}`;

      const tempObjectUrls: string[] = [];
      const cleanupTempUrls = () => {
        for (const u of tempObjectUrls) {
          try {
            URL.revokeObjectURL(u);
          } catch {}
        }
        tempObjectUrls.length = 0;
      };

      const finishHeroTurn = () => {
        cleanupTempUrls();
        if (audioSafetyTimerRef.current) {
          clearTimeout(audioSafetyTimerRef.current);
          audioSafetyTimerRef.current = null;
        }
        revealMessage();
        isHeroSpeakingRef.current = false;
        setIsHeroSpeaking(false);
        isTurnInFlightRef.current = false;
        lastHeroSpeechEndedAtRef.current = Date.now();
        accumulatedTranscriptRef.current = "";
        lastInterimTranscriptRef.current = "";
        if (speechDebounceTimerRef.current) {
          clearTimeout(speechDebounceTimerRef.current);
          speechDebounceTimerRef.current = null;
        }

        if (isCeremonyFinishedRef.current) {
          endCall();
        } else if (isCallActiveRef.current) {
          setCoreState("core-listening");
          updateStatus("Hero is listening... (Speak freely)", "emerald");
          utteranceStartTimeRef.current = Date.now();
          setTimeout(
            () => {
              if (
                isCallActiveRef.current &&
                !isMutedRef.current &&
                !isHeroSpeakingRef.current &&
                !isTurnInFlightRef.current &&
                !isCeremonyFinishedRef.current
              ) {
                if (whisperEnabledRef.current) {
                  startWhisperListening();
                } else {
                  recognitionRef.current = null;
                  initSpeechRecognition();
                  startRecognitionSafe();
                }
              }
            },
            whisperEnabledRef.current ? 180 : 150
          );
        } else {
          setCoreState("core-idle");
          updateStatus("Ready", "slate");
        }
      };

      try {
        currentSpeakingFullTextRef.current = text;
        lastHeroSpokenTextRef.current = text;
        const chunks =
          directAudioUrl || audioBase64 ? [text] : splitIntoSpeechChunks(text);

        const firstUrl = directAudioUrl
          ? directAudioUrl
          : audioBase64
          ? `data:audio/mpeg;base64,${audioBase64}`
          : buildTtsUrl(chunks[0]);

        // Prefetch the rest of the reply in parallel (with a 6s timeout so a slow
        // second TTS chunk can never freeze the UI on "Hero is speaking...").
        const secondChunkPromise: Promise<string | null> =
          chunks.length > 1
            ? (() => {
                const c2Controller = new AbortController();
                activeTtsControllersRef.current.add(c2Controller);
                const c2Timer = setTimeout(() => c2Controller.abort(), 6000);
                return fetch(buildTtsUrl(chunks[1]), { signal: c2Controller.signal })
                  .then(async (r) => {
                    clearTimeout(c2Timer);
                    activeTtsControllersRef.current.delete(c2Controller);
                    if (!r.ok || speechPlaybackTokenRef.current !== myToken) return null;
                    const blob = await r.blob();
                    const objUrl = URL.createObjectURL(blob);
                    tempObjectUrls.push(objUrl);
                    return objUrl;
                  })
                  .catch(() => {
                    clearTimeout(c2Timer);
                    activeTtsControllersRef.current.delete(c2Controller);
                    return null;
                  });
              })()
            : Promise.resolve(null);

        const audio = sharedAudioElRef.current || new Audio();
        currentAudioRef.current = audio;

        let startWatchdog: ReturnType<typeof setTimeout> | null = setTimeout(() => {
          if (!messageRendered && isHeroSpeakingRef.current && speechPlaybackTokenRef.current === myToken) {
            finishHeroTurn();
          }
        }, 8000);

        const clearStartWatchdog = () => {
          if (startWatchdog) {
            clearTimeout(startWatchdog);
            startWatchdog = null;
          }
        };

        const playChunk = async (url: string, isFinalChunk: boolean) => {
          if (speechPlaybackTokenRef.current !== myToken) {
            clearStartWatchdog();
            cleanupTempUrls();
            return;
          }
          audio.src = url;
          audio.preservesPitch = true;
          audio.playbackRate = 1.0;
          audio.onplaying = () => {
            clearStartWatchdog();
            revealMessage();
            watchForBargeIn();
          };
          audio.onerror = () => {
            clearStartWatchdog();
            finishHeroTurn();
          };
          audio.onended = async () => {
            try {
              if (speechPlaybackTokenRef.current !== myToken) {
                cleanupTempUrls();
                return;
              }
              if (!isFinalChunk) {
                const nextUrl = await secondChunkPromise;
                if (nextUrl && speechPlaybackTokenRef.current === myToken) {
                  await playChunk(nextUrl, true);
                  return;
                }
              }
              finishHeroTurn();
            } catch {
              finishHeroTurn();
            }
          };
          await audio.play();
        };

        const safetyTimeoutMs = Math.min(25000, Math.max(10000, text.length * 75));
        audioSafetyTimerRef.current = setTimeout(() => {
          clearStartWatchdog();
          if (isHeroSpeakingRef.current && speechPlaybackTokenRef.current === myToken) {
            finishHeroTurn();
          }
        }, safetyTimeoutMs);

        await playChunk(firstUrl, chunks.length === 1);
      } catch {
        cleanupTempUrls();
        revealMessage();
        isHeroSpeakingRef.current = false;
        setIsHeroSpeaking(false);
        isTurnInFlightRef.current = false;
        if (isCallActiveRef.current) {
          setCoreState("core-listening");
          updateStatus("Hero is listening... (Speak freely)", "emerald");
          if (whisperEnabledRef.current) {
            startWhisperListening();
          } else {
            startRecognitionSafe();
          }
        } else {
          setCoreState("core-idle");
          updateStatus("Ready", "slate");
        }
      }
    },
    [
      endCall,
      initSpeechRecognition,
      startRecognitionSafe,
      startWhisperListening,
      stopAudio,
      stopRecognitionSafe,
      updateStatus,
      watchForBargeIn,
    ]
  );

  useEffect(() => {
    initSpeechRecognitionRef.current = initSpeechRecognition;
    startRecognitionSafeRef.current = startRecognitionSafe;
    startWhisperListeningRef.current = startWhisperListening;
    playSpeechRef.current = playSpeech;
  }, [initSpeechRecognition, playSpeech, startRecognitionSafe, startWhisperListening]);

  const unlockSharedAudio = () => {
    if (!sharedAudioElRef.current) {
      sharedAudioElRef.current = new Audio();
    }
    try {
      sharedAudioElRef.current.src =
        "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";
      sharedAudioElRef.current
        .play()
        .then(() => {
          sharedAudioElRef.current?.pause();
        })
        .catch(() => {});
    } catch {}
  };

  const triggerBargeIn = () => {
    stopAudio();
    setCoreState("core-interrupted");
    updateStatus("Got it — go ahead...", "cyan");
    if (!isTurnInFlightRef.current) {
      startRecognitionSafe();
    }
  };

  const startCall = async (activeCtx: CeremonyContext) => {
    if (startingCallRef.current || !showQuestionnaire || !boardEmail || isCallActiveRef.current ||
        !activeCtx.user_name || !activeCtx.current_mood || !activeCtx.pride2026 || !activeCtx.pride2027) {
      return;
    }

    startingCallRef.current = true;
    setOnboardingError("");
    unlockSharedAudio();
    const snapshot = JSON.stringify({ email: boardEmail, answers: activeCtx });
    if (pendingOnboardingRef.current?.snapshot !== snapshot) {
      pendingOnboardingRef.current = { id: createSessionId(), snapshot };
    }
    const nextId = pendingOnboardingRef.current.id;
    try {
      const response = await fetch("/api/dashboard/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: nextId, email: boardEmail, answers: activeCtx }),
      });
      if (!response.ok) throw new Error("Session save failed");
      dashboardTokenRef.current = (await response.json()).token;
      pendingOnboardingRef.current = null;
    } catch {
      setOnboardingError("Could not save this session. Please try starting the call again.");
      return;
    } finally {
      startingCallRef.current = false;
    }
    contextRef.current = activeCtx;
    setContext(activeCtx);

    callStartedAtRef.current = Date.now();
    currentSessionIdRef.current = nextId;
    setSessionId(nextId);
    currentStageRef.current = 1;
    setCurrentStage(1);
    setActiveTab("call");
    const initialBoard = {
      user_name: activeCtx.user_name,
      pride_2026: activeCtx.pride2026,
      pride_2027: activeCtx.pride2027,
      character_name: activeCtx.characterNameIdea,
    };
    boardDataRef.current = initialBoard;
    setBoardData(initialBoard);
    messagesRef.current = [];
    setMessages([]);
    setOnboardingStep("conversation");
    skippedFieldsRef.current = [];
    isCeremonyFinishedRef.current = false;
    setIsCeremonyFinished(false);
    isSessionPausedRef.current = false;
    setIsSessionPaused(false);
    pausedHeroAudioRef.current = null;

    isCallActiveRef.current = true;
    setIsCallActive(true);
    setCoreState("core-idle");
    updateStatus("Connecting to Hero...", "purple");
    // Let the greeting start while the browser handles microphone access.
    await sendTurn("", false, 0.0, false);
    if (currentSessionIdRef.current === nextId && !isCeremonyFinishedRef.current) {
      void preloadFillers();
    }
  };

  const updateDashboardStatus = (status: "active" | "interrupted") => {
    if (!dashboardTokenRef.current) return;
    void fetch("/api/dashboard/status", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      keepalive: true,
      body: JSON.stringify({
        session_id: currentSessionIdRef.current,
        dashboard_token: dashboardTokenRef.current,
        status,
      }),
    }).catch(() => {});
  };

  const pauseCall = () => {
    updateDashboardStatus("interrupted");
    isCallActiveRef.current = false;
    setIsCallActive(false);
    isSessionPausedRef.current = true;
    setIsSessionPaused(true);
    isTurnInFlightRef.current = false;
    accumulatedTranscriptRef.current = "";
    lastInterimTranscriptRef.current = "";

    if (speechDebounceTimerRef.current) {
      clearTimeout(speechDebounceTimerRef.current);
      speechDebounceTimerRef.current = null;
    }
    if (currentTurnAbortControllerRef.current) {
      try {
        currentTurnAbortControllerRef.current.abort();
      } catch {}
      currentTurnAbortControllerRef.current = null;
    }

    const audio = currentAudioRef.current;
    if (audio && !audio.paused && !audio.ended) {
      if (audioSafetyTimerRef.current) {
        clearTimeout(audioSafetyTimerRef.current);
        audioSafetyTimerRef.current = null;
      }
      audio.pause();
      pausedHeroAudioRef.current = audio;
      isHeroSpeakingRef.current = false;
      setIsHeroSpeaking(false);
    } else {
      pausedHeroAudioRef.current = null;
      stopAudio();
    }
    stopWhisperStream();

    setCoreState("core-idle");
    updateStatus("Ceremony Paused", "slate");
  };

  const resumeCall = () => {
    updateDashboardStatus("active");
    isCallActiveRef.current = true;
    setIsCallActive(true);
    isSessionPausedRef.current = false;
    setIsSessionPaused(false);

    if (pausedHeroAudioRef.current) {
      const audioToResume = pausedHeroAudioRef.current;
      pausedHeroAudioRef.current = null;
      currentAudioRef.current = audioToResume;
      isHeroSpeakingRef.current = true;
      setIsHeroSpeaking(true);
      setCoreState("core-speaking");
      updateStatus("Hero is speaking...", "purple");
      audioToResume.play().catch(() => {
        isHeroSpeakingRef.current = false;
        setIsHeroSpeaking(false);
        setCoreState("core-listening");
        updateStatus("Hero is listening... (Speak freely)", "emerald");
        initSpeechRecognition();
        startRecognitionSafe();
      });
      return;
    }

    setCoreState("core-listening");
    updateStatus("Hero is listening... (Speak freely)", "emerald");
    utteranceStartTimeRef.current = Date.now();
    initSpeechRecognition();
    startRecognitionSafe();
  };

  const openOnboarding = () => {
    if (showQuestionnaire) {
      document.getElementById("pre-call-name")?.focus();
      return;
    }
    setActiveTab("call");
    setBoardEmail("");
    setOnboardingStep("email");
  };

  const toggleCall = () => {
    if (isCallActive) {
      pauseCall();
    } else if (isSessionPaused && !isCeremonyFinished) {
      resumeCall();
    } else {
      openOnboarding();
    }
  };

  const toggleMute = () => {
    const nextMuted = !isMuted;
    isMutedRef.current = nextMuted;
    setIsMuted(nextMuted);
    if (nextMuted) {
      stopRecognitionSafe();
    } else if (isCallActiveRef.current && !isHeroSpeakingRef.current) {
      startRecognitionSafe();
    }
  };

  const handleOrbClick = () => {
    if (!isCallActive) {
      if (isSessionPaused && !isCeremonyFinished) resumeCall();
      else openOnboarding();
    } else if (isHeroSpeaking) {
      triggerBargeIn();
    }
  };

  const handleVoiceSelectChange = (newVoice: string) => {
    const voice = newVoice || "en-US-AvaNeural";
    selectedVoiceRef.current = voice;
    setSelectedVoice(voice);
  };

  const handleSkip = () => {
    if (
      !isCallActiveRef.current ||
      isCeremonyFinishedRef.current ||
      isHeroSpeakingRef.current
    )
      return;
    stopRecognitionSafe();
    sendTurn("skip", false, 0, true);
  };

  const handleSendText = (e: React.FormEvent) => {
    e.preventDefault();
    const val = chatText.trim();
    if (!val || onboardingStep !== "conversation" || isCeremonyFinishedRef.current) return;
    setChatText("");

    if (isHeroSpeakingRef.current) {
      stopAudio();
    }

    if (!isCallActiveRef.current && !isSessionPausedRef.current) {
      openOnboarding();
      return;
    }

    sendTurn(val, false, 0.0, true);
  };

  return (
    <>
      {/* TOP AMBIENT STATUS & TELEMETRY BAR */}
      <header className="h-16 border-b border-slate-200/80 bg-white/75 backdrop-blur-xl px-6 flex items-center justify-between z-30 shadow-sm shrink-0">
        {/* Brand */}
        <div className="flex items-center space-x-3.5">
          <div className="w-9 h-9 rounded-2xl bg-gradient-to-tr from-cyan-400 via-blue-500 to-purple-600 p-[1.5px] shadow-md shadow-cyan-500/15">
            <div className="w-full h-full bg-white rounded-[14px] flex items-center justify-center">
              <span className="font-outfit text-transparent bg-clip-text bg-gradient-to-tr from-blue-600 to-purple-600 font-extrabold text-sm">
                M
              </span>
            </div>
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="font-outfit text-sm font-bold tracking-tight text-slate-800">
                MANIFEST 2027
              </h1>
              <span className="text-[10px] font-semibold uppercase tracking-wider text-cyan-700 bg-cyan-50 px-2.5 py-0.5 rounded-full border border-cyan-200/60">
                2027 Reflection Space
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-medium">
              Hero • Conscious Human Mirror
            </p>
          </div>
        </div>

        {/* Header Manifestation Line */}
        <div className="hidden sm:flex items-center space-x-2 bg-gradient-to-r from-purple-500/10 via-blue-500/10 to-cyan-500/10 border border-purple-200/70 px-4 py-1.5 rounded-full shadow-2xs">
          <span className="text-purple-600 text-xs">✦</span>
          <span className="text-xs font-medium italic text-slate-600 tracking-tight">
            &ldquo;What you seek in 2027 is already alive within you.&rdquo;
          </span>
        </div>
      </header>

      {/* MAIN BESPOKE WORKSPACE */}
      <main className="flex-1 min-h-0 flex flex-col md:flex-row overflow-hidden relative p-3 md:p-6 gap-3 md:gap-6">
        {/* LEFT: ETHEREAL HOLO CORE CHAMBER */}
        <section className="w-full md:w-[48%] lg:w-[45%] min-h-0 flex flex-col items-center justify-between glass-card rounded-3xl p-4 md:p-8 relative overflow-y-auto md:overflow-hidden shadow-xl">
          {/* Chamber Top Header Pill */}
          <div className="flex items-center space-x-2.5 bg-white/90 border border-slate-200 px-4 py-1.5 rounded-full text-xs shadow-xs">
            <span
              className={`w-2.5 h-2.5 rounded-full ${STATUS_DOT_COLORS[statusColor]} animate-pulse`}
            />
            <span className="text-slate-700 tracking-tight font-semibold">
              {statusLabel}
            </span>
            {turnError && (
              <button
                type="button"
                onClick={retryLastTurn}
                className="ml-1 text-rose-600 font-bold underline hover:text-rose-700"
              >
                Retry
              </button>
            )}
          </div>

          {/* Living Holographic Core Centerpiece */}
          <div className="mirror-core-container my-auto">
            <div className="aurora-halo halo-1" />
            <div className="aurora-halo halo-2" />

            <div
              className="orbital-ring orbital-ring-1"
              style={{ borderColor: ringColor }}
            />
            <div className="orbital-ring orbital-ring-2" />

            <div
              onClick={handleOrbClick}
              className={`celestial-core ${coreState}`}
              title="Click to speak or interrupt"
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") handleOrbClick();
              }}
            />

            <div className="absolute inset-0 flex items-center justify-center pointer-events-none opacity-40 transition-opacity">
              <div className="flex items-center space-x-1.5">
                <div className="wave-bar h-4" />
                <div className="wave-bar h-8" />
                <div className="wave-bar h-14" />
                <div className="wave-bar h-6" />
                <div className="wave-bar h-12" />
                <div className="wave-bar h-16" />
                <div className="wave-bar h-7" />
              </div>
            </div>
          </div>

          {/* Integrated Tactile Controls Pill */}
          <div className="w-full max-w-sm shrink-0 flex items-center justify-between bg-white/95 border border-slate-200/90 px-4 py-3 rounded-2xl shadow-md">
            <button
              type="button"
              onClick={toggleMute}
              className="flex items-center space-x-1.5 text-slate-600 hover:text-slate-900 transition px-2.5 py-1.5 rounded-xl hover:bg-slate-100/80 text-xs font-semibold cursor-pointer"
            >
              <svg
                className={`w-4 h-4 ${
                  isMuted ? "text-rose-500" : "text-cyan-600"
                }`}
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z"
                />
              </svg>
              <span>{isMuted ? "Unmute" : "Mute"}</span>
            </button>

            {isCallActive && !isCeremonyFinished && (
              <button
                type="button"
                onClick={handleSkip}
                title="Skip this topic"
                className="flex items-center space-x-1.5 text-slate-600 hover:text-slate-900 transition px-2.5 py-1.5 rounded-xl hover:bg-slate-100/80 text-xs font-semibold cursor-pointer"
              >
                <svg
                  className="w-4 h-4 text-indigo-500"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M13 5l7 7-7 7M5 5l7 7-7 7"
                  />
                </svg>
                <span>Skip</span>
              </button>
            )}

            <div className="flex items-center space-x-1.5">
              <button
                type="button"
                onClick={toggleCall}
                className={`flex items-center space-x-2 ${
                  isCallActive
                    ? "bg-gradient-to-r from-amber-500 to-orange-500 shadow-amber-500/25"
                    : "bg-gradient-to-r from-cyan-500 via-blue-600 to-purple-600 shadow-blue-500/25"
                } hover:opacity-95 text-white px-4 py-2.5 rounded-xl font-bold text-xs shadow-lg transition transform hover:scale-[1.02] active:scale-95 focus:outline-none cursor-pointer`}
              >
                <svg
                  className="w-4 h-4"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  {isCallActive ? (
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2.5}
                      d="M10 9v6m4-6v6"
                    />
                  ) : isSessionPaused && !isCeremonyFinished ? (
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2.2}
                      d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z"
                    />
                  ) : (
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2.2}
                      d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z"
                    />
                  )}
                </svg>
                <span>
                  {isCallActive
                    ? "Pause"
                    : isSessionPaused && !isCeremonyFinished
                    ? "Resume Voice Mirror"
                    : "Start Voice Mirror"}
                </span>
              </button>

              {(isCallActive || isSessionPaused) && (
                <button
                  type="button"
                  onClick={endCall}
                  title="Close & Reset Ceremony"
                  className="flex items-center justify-center bg-rose-50 hover:bg-rose-100 text-rose-600 border border-rose-200 p-2.5 rounded-xl transition focus:outline-none cursor-pointer"
                >
                  <svg
                    className="w-4 h-4"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2.3}
                      d="M6 18L18 6M6 6l12 12"
                    />
                  </svg>
                </button>
              )}
            </div>
          </div>

          {/* Voice Selector Dropdown */}
          <div className="w-full max-w-sm shrink-0 flex items-center justify-between bg-white/85 border border-slate-200/80 px-3.5 py-2 rounded-xl mt-2.5 shadow-xs text-xs">
            <span className="text-slate-500 font-semibold flex items-center space-x-1.5">
              <span>🎙️</span>
              <span>Hero Voice:</span>
            </span>
            <select
              value={selectedVoice}
              onChange={(e) => handleVoiceSelectChange(e.target.value)}
              className="bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1 text-slate-700 font-semibold text-xs focus:outline-none focus:ring-2 focus:ring-purple-400/40 cursor-pointer"
            >
              {VOICE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </section>

        {/* RIGHT: THE LIVING REFLECTION STREAM */}
        <section className="w-full md:w-[52%] lg:w-[55%] min-h-0 flex flex-col justify-between glass-card rounded-3xl overflow-hidden shadow-xl border border-white/80">
          {(isCallActive || isSessionPaused || messages.length > 0 || isCeremonyFinished) && (
            <div className="px-5 pt-3.5 pb-2 border-b border-slate-200/60 bg-white/60 flex items-center justify-between shrink-0">
              <div className="inline-flex bg-slate-100/90 p-1 rounded-xl border border-slate-200/70">
                <span className="px-3.5 py-1.5 rounded-lg text-xs font-bold bg-white text-slate-800 shadow-xs">
                  {activeTab === "board" ? "Vision Board" : "Mirror Call"}
                </span>
              </div>
              {isCeremonyFinished && activeTab === "call" ? (
                <button
                  type="button"
                  onClick={() => setActiveTab("board")}
                  className="rounded-lg bg-white px-3 py-1.5 text-xs font-bold text-cyan-800 shadow-xs"
                >
                  View your vision board
                </button>
              ) : context.user_name && (
                <span className="text-[11px] font-semibold text-slate-500 hidden sm:inline">
                  For {context.user_name}
                </span>
              )}
            </div>
          )}

          {onboardingStep === "conversation" && isCeremonyFinished && (
            <div className={activeTab === "board" ? "flex-1 min-h-0 overflow-y-auto p-5 md:p-6" : "hidden"}>
              <VisionBoard
                key={sessionId}
                board={boardData}
                userName={context.user_name || ""}
                email={boardEmail}
                currentStage={currentStage}
                sessionId={sessionId}
                dashboardToken={dashboardTokenRef.current}
                autoExport
                onBackToCall={() => setActiveTab("call")}
              />
            </div>
          )}
          {activeTab === "call" && <>
          <div
            ref={dialogueContainerRef}
            className="flex-1 min-h-0 overflow-y-auto p-5 md:p-6 space-y-4"
          >
            {showQuestionnaire && (
              <>
                <PreCallQuestionnaire
                  initialContext={EMPTY_CEREMONY_CONTEXT}
                  onSubmitAndStart={(details) => void startCall(details)}
                />
                {onboardingError && <p role="alert" className="text-sm text-rose-700">{onboardingError}</p>}
              </>
            )}
            {onboardingStep === "conversation" && messages.length === 0 && (
              <div className="h-full min-h-[220px] flex flex-col items-center justify-center text-center px-6 py-10 space-y-2">
                <div className="w-10 h-10 rounded-2xl bg-gradient-to-br from-cyan-500/15 to-purple-500/15 border border-cyan-200/60 flex items-center justify-center text-lg">
                  ✨
                </div>
                <p className="font-outfit text-sm font-bold text-slate-800">
                  Hero is ready to listen
                </p>
                <p className="text-xs text-slate-500 max-w-xs leading-relaxed">
                  You can also type a message below.
                </p>
              </div>
            )}

            {onboardingStep === "conversation" && messages.map((msg) =>
              msg.speaker === "hero" ? (
                <div key={msg.id} className="transition duration-300 select-text">
                  <div className="bg-white/95 border border-slate-200/90 rounded-2xl p-4 shadow-sm space-y-2 select-text">
                    <div className="flex items-center justify-between text-[11px]">
                      <div className="flex items-center space-x-2">
                        <span className="w-2 h-2 rounded-full bg-gradient-to-r from-cyan-500 to-purple-600" />
                        <span className="font-outfit text-slate-800 font-bold tracking-tight">
                          HERO
                        </span>
                      </div>
                      <span className="text-slate-400 font-mono text-[10px]">
                        {msg.timestamp}
                      </span>
                    </div>
                    <p className="text-xs text-slate-700 leading-relaxed font-normal select-text">
                      {msg.text}
                    </p>
                  </div>
                </div>
              ) : (
                <div
                  key={msg.id}
                  className="flex flex-col items-end space-y-1 select-text"
                >
                  <div className="flex items-center space-x-2 text-[11px] text-slate-400">
                    <span className="font-mono text-[10px]">
                      {msg.timestamp}
                    </span>
                    {msg.wasInterrupted && (
                      <span className="bg-amber-100 text-amber-800 border border-amber-300 text-[10px] px-2 py-0.5 rounded-full font-bold">
                        ⚡ Interrupted Hero
                      </span>
                    )}
                    <span className="font-semibold text-slate-700">You</span>
                  </div>
                  <div className="bg-gradient-to-br from-cyan-500 via-blue-600 to-purple-600 text-white rounded-2xl rounded-tr-xs p-3.5 text-xs shadow-md shadow-blue-500/10 max-w-[85%] font-medium leading-relaxed select-text">
                    {msg.text}
                  </div>
                </div>
              )
            )}
          </div>

          {/* Message Input Capsule */}
          {onboardingStep === "conversation" && !isCeremonyFinished && <div className="p-4 md:p-5 border-t border-slate-200/70 bg-white/70 backdrop-blur-md">
            <form
              onSubmit={handleSendText}
              className="relative flex items-center bg-white border border-slate-200/90 focus-within:border-cyan-500/80 focus-within:ring-2 focus-within:ring-cyan-500/10 rounded-2xl p-1.5 shadow-sm transition-all"
            >
              <input
                type="text"
                value={chatText}
                onChange={(e) => setChatText(e.target.value)}
                placeholder={chatPlaceholder}
                className="flex-1 bg-transparent px-4 py-2.5 text-xs text-slate-800 placeholder-slate-400 focus:outline-none font-medium"
                autoComplete="off"
              />
              <button
                type="submit"
                className="w-9 h-9 rounded-xl bg-gradient-to-tr from-cyan-500 via-blue-600 to-purple-600 hover:opacity-95 text-white flex items-center justify-center transition transform hover:scale-105 active:scale-95 shadow-md shadow-blue-500/20 cursor-pointer"
              >
                <svg
                  className="w-4 h-4 translate-x-0.5"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2.4}
                    d="M14 5l7 7m0 0l-7 7m7-7H3"
                  />
                </svg>
              </button>
            </form>
          </div>}
          </>}
        </section>
      </main>
      {onboardingStep === "email" && (
        <EmailEntryModal
          onContinue={(email) => {
            if (!email) return;
            setBoardEmail(email);
            setOnboardingStep("questionnaire");
          }}
        />
      )}
    </>
  );
}
