/** Shapes returned by the backend API (mirror backend/app/schemas.py). */

export type Health = {
  status: "ok" | "degraded";
  version: string;
  database: "ok" | "error";
  migration: string | null;
};

export type ImageStatus = "unlabeled" | "in_progress" | "done";
export const IMAGE_STATUSES: ImageStatus[] = ["unlabeled", "in_progress", "done"];

export type StatusCounts = Record<ImageStatus, number>;

export type AnnotationMode = "assisted" | "manual";

export type Project = {
  id: number;
  name: string;
  description: string | null;
  annotation_mode: AnnotationMode;
  auto_retrain: boolean;
  created_at: string;
  updated_at: string;
  image_count: number;
  label_count: number;
  status_counts: StatusCounts;
};

export type Label = {
  id: number;
  project_id: number;
  name: string;
  color: string;
  position: number;
  synonyms: string[]; // extra auto-label text prompts
};

export type LabelImportResult = { created: Label[]; skipped: string[] };

export type ImageInfo = {
  id: number;
  project_id: number;
  original_filename: string;
  width: number;
  height: number;
  file_size: number;
  original_format: string;
  original_mode: string;
  exif_orientation: number;
  status: ImageStatus;
  annotation_revision: number;
  file_version: string;
  created_at: string;
  updated_at: string;
};

export type ImagePage = { items: ImageInfo[]; total: number; counts: StatusCounts };

export type ImageNeighbors = { prev_id: number | null; next_id: number | null; index: number; total: number };

export type UploadFileResult = {
  filename: string;
  status: "created" | "duplicate" | "error";
  image_id: number | null;
  message: string | null;
};

export type UploadResponse = {
  results: UploadFileResult[];
  created: number;
  duplicates: number;
  errors: number;
};

export type ModeSummary = {
  mode: AnnotationMode;
  sessions: number;
  images: number;
  active_s: number;
  annotations: number;
  clicks: number;
  key_presses: number;
  s_per_image: number | null;
  s_per_annotation: number | null;
  actions_per_annotation: number | null;
};

export type EffortSummary = { modes: ModeSummary[]; mixed_images: number };

export type ProjectModelStatus = {
  state: "none" | "training" | "ready" | "failed";
  epoch: number | null;
  epochs: number | null;
  images: number | null;
  names: string[] | null;
  map50: number | null;
  map50_95: number | null;
  error: string | null;
  started: number | null;
  finished: number | null;
  done_images: number;
  min_images: number;
  labels_changed: boolean;
  trigger: "manual" | "auto" | null; // what started the last training run
  auto_retrain: boolean; // project setting: retrain by itself as images are marked done
  next_auto_at: number | null; // finished-image count at which automatic training starts next
};

// ----- smart tools (backend app/api/assist.py) -----

export type LabelGuess = { label_id: number; probability: number };
export type SuggestLabelOut = { suggestions: LabelGuess[]; examples: number; mode: "names" | "both" | "examples" };

export type NextImage = {
  image_id: number | null;
  remaining: number;
  diversity: number | null;
  uncertainty: number | null;
  model_used: boolean;
  random_pick: boolean;
  reason: string;
};

export type IssueKind = "missed" | "wrong_label" | "loose_box";
export type Issue = {
  image_id: number;
  kind: IssueKind;
  score: number;
  annotation_id: string | null;
  label_id: number | null;
  suggested_label_id: number;
  box: [number, number, number, number];
  iou: number | null;
  in_training: boolean;
};
export type CheckResult = {
  issues: Issue[];
  checked_images: number;
  checked_labels: number[];
  model_images: number | null;
  min_score: number;
};

export type SearchResult = { query: string; hits: { image: ImageInfo; score: number }[]; images: number };
export type DuplicatesResult = {
  pairs: { a: ImageInfo; b: ImageInfo; similarity: number }[];
  threshold: number;
  images: number;
};
