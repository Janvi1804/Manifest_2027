export interface EmotionFeedback {
  label: string;
  color: string;
  voice_rate?: string;
  voice_pitch?: string;
}

export interface ProsodyTelemetry {
  wpm: number;
  pace_label: string;
  disfluency_score: number;
  tension_state: string;
}

export interface TrajectoryRecord {
  stage: number;
  emotion_label: string;
  color: string;
  wpm: number;
}

export interface ManifestationBoardData {
  user_name?: string;
  character_name?: string;
  movie_scene?: string;
  pride_2026?: string;
  pride_2027?: string;
  grounding_story?: string;
  partial?: boolean;
  revision?: number;
  blockers?: string;
  requests?: string;
  emotion_words?: string[];
  facets?: Record<string, string>;
  affirmations?: string[];
  personal_quote?: string;
  vision_themes?: string[];
}

export interface CeremonyContext {
  user_name: string;
  preferred_language: string;
  current_mood?: string;
  characterNameIdea: string;
  pride2026: string;
  pride2027: string;
  coreQualities: string[];
  priming?: Record<string, string>;
  roar?: string;
}

export interface ChatMessage {
  id: string;
  speaker: "hero" | "user";
  text: string;
  timestamp: string;
  wasInterrupted?: boolean;
  stageName?: string;
}

export interface TurnApiResponse {
  session_id?: string;
  current_stage: number;
  stage_name?: string;
  user_name?: string;
  user_transcript?: string;
  empty_speech?: boolean;
  hero_response: string;
  audio_base64?: string | null;
  emotion?: EmotionFeedback;
  prosody?: ProsodyTelemetry;
  trajectory?: TrajectoryRecord[];
  manifestation_board?: ManifestationBoardData;
  skipped_fields?: string[];
  is_finished?: boolean;
}

export interface MiroBoardResult {
  board_id: string;
  view_link: string;
  embed_url: string;
  items_created: number;
  items_expected?: number;
  public_view_only?: boolean;
}

export type StatusColor = "cyan" | "emerald" | "purple" | "amber" | "rose" | "slate";
export type CoreState = "core-idle" | "core-listening" | "core-speaking" | "core-interrupted";
