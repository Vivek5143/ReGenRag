/** Types for the isolated RAGAS Evaluation Framework & Admin Dashboard API. */

export type EvaluationCategory =
  | "FACTUAL_EXTRACTION"
  | "CONCEPTUAL"
  | "TECHNICAL"
  | "MULTI_SECTION"
  | "NUMERICAL"
  | "COMPARISON"
  | "COMPLETENESS"
  | "REASONING"
  | "UNANSWERABLE";

export type DatasetGenerationStatus =
  | "NONE"
  | "GENERATING"
  | "COMPLETED"
  | "PARTIAL"
  | "FAILED";

export type QuestionGenerationStatus = "MANUAL" | "GENERATED" | "FAILED";

export type QuestionReviewStatus =
  | "PENDING_REVIEW"
  | "APPROVED"
  | "REJECTED"
  | "NEEDS_CORRECTION";

export interface SupportingEvidenceItem {
  chunk_id: string;
  page_number: number | null;
  section: string | null;
  excerpt: string;
}

export interface EvaluationReviewSummary {
  total: number;
  pending_review: number;
  approved: number;
  rejected: number;
  needs_correction: number;
}

export interface AvailableDocument {
  document_id: string;
  session_id: string;
  filename: string;
  status: string;
  file_size: number;
  chunk_count: number;
  created_at: string;
  processed_at: string | null;
}

export interface QaPdfImportSummary {
  filename: string;
  page_count: number;
  total_extracted: number;
  complete_pairs: number;
  flagged_entries: number;
  warnings: string[];
}

export interface QaPdfImportResponse extends EvaluationDatasetDetail {
  import_summary: QaPdfImportSummary;
}

export type EvaluationRunStatus =
  | "PENDING"
  | "RUNNING"
  | "COMPLETED"
  | "PARTIAL"
  | "FAILED";

export type EvaluationResultStatus =
  | "PENDING"
  | "COMPLETED"
  | "PARTIAL"
  | "FAILED"
  | "SKIPPED";

export interface EvaluationMetricsSummary {
  context_precision: number | null;
  context_recall: number | null;
  faithfulness: number | null;
  answer_relevancy: number | null;
}

export interface EvaluationDataset {
  id: string;
  name: string;
  description: string | null;
  document_id: string | null;
  session_id: string | null;
  source_filename?: string | null;
  review_summary?: EvaluationReviewSummary;
  question_count: number;
  run_count: number;
  created_at: string;
  updated_at: string;
}

export interface EvaluationQuestion {
  id: string;
  dataset_id: string;
  question: string;
  reference_answer: string | null;
  reference_contexts: string[] | null;
  document_id: string | null;
  session_id: string | null;
  source_pages: number[] | null;
  expected_key_facts: string[] | null;
  category: EvaluationCategory;
  difficulty: string | null;
  supporting_evidence?: SupportingEvidenceItem[] | null;
  is_ai_generated?: boolean;
  generation_status?: QuestionGenerationStatus;
  review_status?: QuestionReviewStatus;
  reviewer_notes?: string | null;
  metadata: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface EvaluationDatasetDetail extends EvaluationDataset {
  questions: EvaluationQuestion[];
}

export interface EvaluationRetrievedContext {
  chunk_id: string;
  document_id: string;
  chunk_index: number;
  page_number: number | null;
  section: string | null;
  section_heading: string | null;
  score: number | null;
  content: string;
}

export interface EvaluationCitation {
  document_id: string;
  chunk_id: string;
  page_number: number | null;
  section: string | null;
  score: number | null;
}

export interface EvaluationResult {
  id: string;
  run_id: string;
  question_id: string;
  question: string;
  reference_answer: string | null;
  category: string | null;
  generated_answer: string | null;
  retrieved_contexts: EvaluationRetrievedContext[] | null;
  citations: EvaluationCitation[] | null;
  context_precision: number | null;
  context_recall: number | null;
  faithfulness: number | null;
  answer_relevancy: number | null;
  rag_grounding_score: number | null;
  rag_answer_quality_score: number | null;
  rag_retrieval_decision: string | null;
  rag_attempts: number | null;
  status: EvaluationResultStatus;
  metric_errors: Record<string, string> | null;
  error_message: string | null;
  duration_ms: number | null;
  created_at: string;
}

export interface EvaluationRun {
  id: string;
  dataset_id: string;
  dataset_name: string | null;
  session_id: string | null;
  document_id: string | null;
  status: EvaluationRunStatus;
  provider: string;
  model: string;
  embedding_model: string;
  rag_config: Record<string, unknown> | null;
  total_questions: number;
  completed_questions: number;
  processed_questions?: number;
  succeeded_questions: number;
  failed_questions: number;
  skipped_questions?: number;
  pending_questions?: number;
  rate_limited?: boolean;
  can_resume?: boolean;
  metrics: EvaluationMetricsSummary;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
}

export interface EvaluationRunDetail extends EvaluationRun {
  results: EvaluationResult[];
}

export interface EvaluationOverview {
  total_datasets: number;
  total_runs: number;
  total_questions_evaluated: number;
  succeeded_evaluations: number;
  failed_evaluations: number;
  skipped_evaluations?: number;
  pending_evaluations?: number;
  latest_run: EvaluationRun | null;
  latest_metrics: EvaluationMetricsSummary;
}

export interface EvaluationQuestionDelta {
  question_id: string;
  question: string;
  baseline_status: string | null;
  candidate_status: string | null;
  context_precision_delta: number | null;
  context_recall_delta: number | null;
  faithfulness_delta: number | null;
  answer_relevancy_delta: number | null;
}

export interface EvaluationRunComparison {
  baseline_run: EvaluationRun;
  candidate_run: EvaluationRun;
  metric_deltas: EvaluationMetricsSummary;
  per_question: EvaluationQuestionDelta[];
}
