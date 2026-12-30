/** API client for the isolated RAGAS evaluation endpoints (/api/v1/evaluation). */

import type {
  AvailableDocument,
  EvaluationCategory,
  EvaluationDataset,
  EvaluationDatasetDetail,
  EvaluationOverview,
  EvaluationQuestion,
  EvaluationRun,
  EvaluationRunComparison,
  EvaluationRunDetail,
  QaPdfImportResponse,
  QuestionReviewStatus,
} from "../types/evaluation";
import { ApiError } from "./api";

import { API_ORIGIN, apiFetch } from "./transport";
const EVAL_BASE = `${API_ORIGIN}/api/v1/evaluation`;

async function handle<T>(response: Response): Promise<T> {
  if (response.status === 204) return undefined as T;
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      detail = body?.error?.detail ?? body?.error?.message ?? body?.detail ?? detail;
    } catch {
      detail = `${detail}: ${response.statusText}`;
    }
    throw new ApiError(response.status, String(detail));
  }
  return response.json() as Promise<T>;
}

export async function fetchEvalOverview(): Promise<EvaluationOverview> {
  return handle(await apiFetch(`${EVAL_BASE}/overview`));
}

export async function listEvalDatasets(): Promise<EvaluationDataset[]> {
  return handle(await apiFetch(`${EVAL_BASE}/datasets`));
}

export async function getEvalDataset(id: string): Promise<EvaluationDatasetDetail> {
  return handle(await apiFetch(`${EVAL_BASE}/datasets/${id}`));
}

export async function createEvalDataset(payload: {
  name: string;
  description?: string;
  session_id?: string | null;
  document_id?: string | null;
}): Promise<EvaluationDataset> {
  return handle(
    await apiFetch(`${EVAL_BASE}/datasets`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  );
}

export async function deleteEvalDataset(id: string): Promise<void> {
  return handle(await apiFetch(`${EVAL_BASE}/datasets/${id}`, { method: "DELETE" }));
}

export async function addEvalQuestion(
  datasetId: string,
  payload: {
    question: string;
    reference_answer?: string | null;
    reference_contexts?: string[] | null;
    source_pages?: number[] | null;
    expected_key_facts?: string[] | null;
    category: EvaluationCategory;
    difficulty?: string | null;
  },
): Promise<EvaluationQuestion> {
  return handle(
    await apiFetch(`${EVAL_BASE}/datasets/${datasetId}/questions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  );
}

export async function deleteEvalQuestion(questionId: string): Promise<void> {
  return handle(await apiFetch(`${EVAL_BASE}/questions/${questionId}`, { method: "DELETE" }));
}

export async function listAvailableDocuments(): Promise<AvailableDocument[]> {
  return handle(await apiFetch(`${EVAL_BASE}/documents`));
}

export async function importQaPdf(
  file: File,
  options?: {
    name?: string;
    description?: string;
    target_session_id?: string | null;
    target_document_id?: string | null;
  },
): Promise<QaPdfImportResponse> {
  const form = new FormData();
  form.append("file", file);
  if (options?.name) form.append("name", options.name);
  if (options?.description) form.append("description", options.description);
  if (options?.target_session_id) form.append("target_session_id", options.target_session_id);
  if (options?.target_document_id) form.append("target_document_id", options.target_document_id);
  return handle(
    await apiFetch(`${EVAL_BASE}/datasets/import-qa-pdf`, {
      method: "POST",
      body: form,
    }),
  );
}

export async function reviewEvalQuestion(
  questionId: string,
  payload: {
    review_status: QuestionReviewStatus;
    question?: string;
    reference_answer?: string | null;
    expected_key_facts?: string[] | null;
    source_pages?: number[] | null;
    category?: EvaluationCategory;
    difficulty?: string | null;
    reviewer_notes?: string | null;
  },
): Promise<EvaluationQuestion> {
  return handle(
    await apiFetch(`${EVAL_BASE}/questions/${questionId}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  );
}

export async function bulkReviewEvalQuestions(
  datasetId: string,
  payload: {
    question_ids: string[];
    review_status: QuestionReviewStatus;
    reviewer_notes?: string | null;
  },
): Promise<{ updated: number; review_status: QuestionReviewStatus }> {
  return handle(
    await apiFetch(`${EVAL_BASE}/datasets/${datasetId}/questions/bulk-review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  );
}

export async function startEvalRun(payload: {
  dataset_id: string;
  session_id?: string | null;
  document_id?: string | null;
  approved_only?: boolean;
  stop_on_rate_limit?: boolean;
}): Promise<EvaluationRunDetail> {
  return handle(
    await apiFetch(`${EVAL_BASE}/runs?background=true`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  );
}

export async function listEvalRuns(datasetId?: string): Promise<EvaluationRun[]> {
  const qs = datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : "";
  return handle(await apiFetch(`${EVAL_BASE}/runs${qs}`));
}

export async function getEvalRun(runId: string): Promise<EvaluationRunDetail> {
  return handle(await apiFetch(`${EVAL_BASE}/runs/${runId}`));
}

export async function resumeEvalRun(
  runId: string,
  payload?: {
    session_id?: string | null;
    document_id?: string | null;
    question_ids?: string[];
    stop_on_rate_limit?: boolean;
  },
): Promise<EvaluationRunDetail> {
  return handle(
    await apiFetch(`${EVAL_BASE}/runs/${runId}/resume?background=true`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload ?? { stop_on_rate_limit: true }),
    }),
  );
}

export async function compareEvalRuns(
  baselineRunId: string,
  candidateRunId: string,
): Promise<EvaluationRunComparison> {
  const qs = new URLSearchParams({
    baseline_run_id: baselineRunId,
    candidate_run_id: candidateRunId,
  });
  return handle(await apiFetch(`${EVAL_BASE}/runs/compare?${qs.toString()}`));
}

export function getExportUrl(runId: string, format: "json" | "csv"): string {
  return `${EVAL_BASE}/runs/${runId}/export?format=${format}`;
}
