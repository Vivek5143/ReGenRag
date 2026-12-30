import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity, ArrowLeftRight, BarChart3, CheckCircle2, Database, Download,
  FileUp, LoaderCircle, Pencil, Play, Plus, RefreshCw, RotateCcw,
  Trash2, X, XCircle,
} from "lucide-react";
import {
  addEvalQuestion, bulkReviewEvalQuestions, compareEvalRuns, createEvalDataset,
  deleteEvalDataset, deleteEvalQuestion, fetchEvalOverview, getEvalDataset,
  getEvalRun, getExportUrl, importQaPdf, listAvailableDocuments,
  listEvalDatasets, listEvalRuns, resumeEvalRun, reviewEvalQuestion, startEvalRun,
} from "../services/evaluationApi";
import type {
  AvailableDocument, EvaluationCategory, EvaluationDataset, EvaluationDatasetDetail,
  EvaluationMetricsSummary, EvaluationOverview, EvaluationQuestion, EvaluationResult,
  EvaluationRun, EvaluationRunComparison, EvaluationRunDetail, QaPdfImportSummary,
  QuestionReviewStatus,
} from "../types/evaluation";

const ALL_CATEGORIES: EvaluationCategory[] = [
  "FACTUAL_EXTRACTION",
  "CONCEPTUAL",
  "TECHNICAL",
  "MULTI_SECTION",
  "NUMERICAL",
  "COMPARISON",
  "COMPLETENESS",
  "REASONING",
  "UNANSWERABLE",
];

const REVIEW_LABELS: Record<QuestionReviewStatus, string> = {
  PENDING_REVIEW: "Pending Review",
  APPROVED: "Approved",
  REJECTED: "Rejected",
  NEEDS_CORRECTION: "Needs Correction",
};

function fmtScore(value: number | null | undefined): string {
  return value == null ? "—" : value.toFixed(3);
}

function fmtDelta(value: number | null | undefined): string {
  if (value == null) return "—";
  return `${value >= 0 ? "+" : ""}${value.toFixed(3)}`;
}

function MetricBar({ label, value }: { label: string; value: number | null }) {
  const pct = value == null ? 0 : Math.max(0, Math.min(100, Math.round(value * 100)));
  return (
    <div className="eval-metric-row">
      <div className="eval-metric-meta">
        <span>{label}</span>
        <strong>{value == null ? "N/A" : value.toFixed(3)}</strong>
      </div>
      <div className="eval-bar-track" aria-label={`${label}: ${value == null ? "not available" : `${pct}%`}`}>
        <div
          className={`eval-bar-fill ${value == null ? "empty" : value >= 0.7 ? "good" : value >= 0.4 ? "warn" : "low"}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function MetricsCard({ title, metrics }: { title: string; metrics: EvaluationMetricsSummary }) {
  return (
    <section className="eval-card">
      <h3><BarChart3 size={16} /> {title}</h3>
      <div className="eval-metrics-grid">
        <MetricBar label="Context Precision" value={metrics.context_precision} />
        <MetricBar label="Context Recall" value={metrics.context_recall} />
        <MetricBar label="Faithfulness" value={metrics.faithfulness} />
        <MetricBar label="Answer Relevancy" value={metrics.answer_relevancy} />
      </div>
    </section>
  );
}

interface Props {
  activeSessionId?: string | null;
}

function savedTarget(
  docs: AvailableDocument[], target: Pick<EvaluationDataset, "document_id" | "session_id">,
) {
  return docs.find(doc => doc.document_id === target.document_id &&
    (!target.session_id || doc.session_id === target.session_id))?.document_id ?? "";
}

export default function EvaluationDashboard({ activeSessionId }: Props) {
  const [overview, setOverview] = useState<EvaluationOverview | null>(null);
  const [datasets, setDatasets] = useState<EvaluationDataset[]>([]);
  const [availableDocs, setAvailableDocs] = useState<AvailableDocument[]>([]);
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<EvaluationDatasetDetail | null>(null);
  const [selectedRun, setSelectedRun] = useState<EvaluationRunDetail | null>(null);
  const [inspectedResult, setInspectedResult] = useState<EvaluationResult | null>(null);
  const [comparison, setComparison] = useState<EvaluationRunComparison | null>(null);

  // Q&A PDF import (zero LLM calls)
  const pdfInputRef = useRef<HTMLInputElement>(null);
  const [importName, setImportName] = useState("");
  const [importSummary, setImportSummary] = useState<QaPdfImportSummary | null>(null);
  const [selectedDocId, setSelectedDocId] = useState("");

  // Manual dataset / question state
  const [newDatasetName, setNewDatasetName] = useState("");
  const [newQuestion, setNewQuestion] = useState("");
  const [newRefAnswer, setNewRefAnswer] = useState("");
  const [newPages, setNewPages] = useState("");
  const [newCategory, setNewCategory] = useState<EvaluationCategory>("FACTUAL_EXTRACTION");

  // Review & edit state
  const [checkedIds, setCheckedIds] = useState<string[]>([]);
  const [editingQuestion, setEditingQuestion] = useState<EvaluationQuestion | null>(null);
  const [editQText, setEditQText] = useState("");
  const [editRefText, setEditRefText] = useState("");
  const [editCategory, setEditCategory] = useState<EvaluationCategory>("FACTUAL_EXTRACTION");
  const [editPages, setEditPages] = useState("");
  const [editNotes, setEditNotes] = useState("");

  // Run & compare state
  const [baselineId, setBaselineId] = useState("");
  const [candidateId, setCandidateId] = useState("");
  const targetDoc = availableDocs.find(doc => doc.document_id === selectedDocId);
  const missingTarget = selectedDataset?.document_id && !savedTarget(availableDocs, selectedDataset);

  const [loading, setLoading] = useState(false);
  const [importing, setImporting] = useState(false);
  const [submitting, setRunning] = useState(false);
  const activeRunId = selectedRun?.status === "RUNNING" ? selectedRun.id : null;
  const running = submitting || !!activeRunId;
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const refresh = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [ov, ds, rs, docs] = await Promise.all([
        fetchEvalOverview(),
        listEvalDatasets(),
        listEvalRuns(),
        listAvailableDocuments(),
      ]);
      setOverview(ov);
      setDatasets(ds);
      setRuns(rs);
      setAvailableDocs(docs);
      if (!docs.some(doc => doc.document_id === selectedDocId)) setSelectedDocId("");
      if (ds.length && !selectedDataset) {
        const detail = await getEvalDataset(ds[0].id);
        setSelectedDataset(detail);
        setSelectedDocId(savedTarget(docs, detail));
      }
      const run = rs.find(item => item.id === selectedRun?.id) ?? rs[0];
      if (run) setSelectedRun(await getEvalRun(run.id));
      if (rs.length >= 2 && !baselineId && !candidateId) {
        setBaselineId(rs[1].id);
        setCandidateId(rs[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation dashboard.");
    } finally {
      setLoading(false);
    }
  }, [baselineId, candidateId, selectedDataset, selectedDocId, selectedRun]);

  useEffect(() => {
    void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!activeRunId) return;
    let cancelled = false;
    let timer: number;
    const poll = async () => {
      try {
        const current = await getEvalRun(activeRunId);
        if (cancelled) return;
        setSelectedRun(current);
        setRuns(previous => previous.map(run => run.id === current.id ? current : run));
        if (current.status !== "RUNNING") {
          setError(current.error_message ?? "");
          setNotice(current.error_message ? "" :
            `Run ${current.status}. ${current.succeeded_questions} of ${current.total_questions} questions succeeded.`);
          void fetchEvalOverview().then(setOverview).catch(() => {});
          return;
        }
        setNotice("Evaluation is running in the background. You can return through Evaluation History.");
        timer = window.setTimeout(poll, 5000);
      } catch {
        if (cancelled) return;
        setNotice("Waiting to reconnect. Your saved results are safe.");
        timer = window.setTimeout(poll, 15000);
      }
    };
    timer = window.setTimeout(poll, 3000);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [activeRunId]);

  async function selectDataset(id: string) {
    setCheckedIds([]);
    setImportSummary(null);
    const detail = await getEvalDataset(id);
    setSelectedDataset(detail);
    setSelectedDocId(savedTarget(availableDocs, detail));
  }

  async function selectRun(run: EvaluationRun) {
    if (running) return;
    try {
      if (run.dataset_id !== selectedDataset?.id) await selectDataset(run.dataset_id);
      setSelectedRun(await getEvalRun(run.id));
      setSelectedDocId(savedTarget(availableDocs, run));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load the evaluation run.");
    }
  }

  async function handleImportQaPdf(file: File | undefined) {
    if (!file) return;
    setImporting(true);
    setError("");
    setNotice("");
    setImportSummary(null);
    try {
      const imported = await importQaPdf(file, {
        name: importName.trim() || undefined,
        target_session_id: targetDoc?.session_id ?? null,
        target_document_id: targetDoc?.document_id ?? null,
      });
      setImportName("");
      setImportSummary(imported.import_summary);
      setSelectedDataset(imported);
      const [ds, ov] = await Promise.all([listEvalDatasets(), fetchEvalOverview()]);
      setDatasets(ds);
      setOverview(ov);
      const s = imported.import_summary;
      setNotice(
        `Extracted ${s.total_extracted} Q&A item(s) from "${s.filename}" (${s.complete_pairs} complete, ${s.flagged_entries} flagged for correction). Zero LLM calls used.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Q&A PDF import failed.");
    } finally {
      setImporting(false);
    }
  }

  async function handleReview(qid: string, status: QuestionReviewStatus) {
    if (!selectedDataset) return;
    setError("");
    try {
      await reviewEvalQuestion(qid, { review_status: status });
      setSelectedDataset(await getEvalDataset(selectedDataset.id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update review status.");
    }
  }

  async function handleBulkReview(status: QuestionReviewStatus) {
    if (!selectedDataset || !checkedIds.length) return;
    setError("");
    try {
      await bulkReviewEvalQuestions(selectedDataset.id, {
        question_ids: checkedIds,
        review_status: status,
      });
      setCheckedIds([]);
      setSelectedDataset(await getEvalDataset(selectedDataset.id));
      setNotice(`Updated ${checkedIds.length} entry(s) to ${REVIEW_LABELS[status]}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Bulk review failed.");
    }
  }

  function openEditModal(q: EvaluationQuestion) {
    setEditingQuestion(q);
    setEditQText(q.question);
    setEditRefText(q.reference_answer ?? "");
    setEditCategory(q.category);
    setEditPages((q.source_pages ?? []).join(", "));
    setEditNotes(q.reviewer_notes ?? "");
  }

  async function saveEdit(status: QuestionReviewStatus) {
    if (!editingQuestion || !selectedDataset) return;
    setError("");
    try {
      const pages = editPages
        .split(",")
        .map(s => Number(s.trim()))
        .filter(n => Number.isInteger(n) && n > 0);
      await reviewEvalQuestion(editingQuestion.id, {
        review_status: status,
        question: editQText.trim(),
        reference_answer: editRefText.trim() || null,
        source_pages: pages.length ? pages : null,
        category: editCategory,
        reviewer_notes: editNotes.trim() || null,
      });
      setSelectedDataset(await getEvalDataset(selectedDataset.id));
      setEditingQuestion(null);
      setNotice(`Saved entry as ${REVIEW_LABELS[status]}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save edits.");
    }
  }

  async function handleCreateDataset(e: React.FormEvent) {
    e.preventDefault();
    if (!newDatasetName.trim()) return;
    setError("");
    try {
      const created = await createEvalDataset({
        name: newDatasetName.trim(),
        document_id: targetDoc?.document_id ?? null,
        session_id: targetDoc?.session_id ?? null,
      });
      setNewDatasetName("");
      setSelectedDataset(await getEvalDataset(created.id));
      setDatasets(await listEvalDatasets());
      setOverview(await fetchEvalOverview());
      setNotice(`Dataset "${created.name}" created.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create dataset.");
    }
  }

  async function handleDeleteDataset(id: string) {
    try {
      await deleteEvalDataset(id);
      const next = await listEvalDatasets();
      setDatasets(next);
      setSelectedDataset(next.length ? await getEvalDataset(next[0].id) : null);
      setOverview(await fetchEvalOverview());
      setRuns(await listEvalRuns());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete dataset.");
    }
  }

  async function handleAddQuestion(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedDataset || !newQuestion.trim()) return;
    try {
      const pages = newPages
        .split(",")
        .map(s => Number(s.trim()))
        .filter(n => Number.isInteger(n) && n > 0);
      await addEvalQuestion(selectedDataset.id, {
        question: newQuestion.trim(),
        reference_answer: newRefAnswer.trim() || null,
        source_pages: pages.length ? pages : null,
        category: newCategory,
      });
      setNewQuestion("");
      setNewRefAnswer("");
      setNewPages("");
      setSelectedDataset(await getEvalDataset(selectedDataset.id));
      setDatasets(await listEvalDatasets());
      setNotice("Question added (Approved).");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not add question.");
    }
  }

  async function handleDeleteQuestion(qid: string) {
    if (!selectedDataset) return;
    await deleteEvalQuestion(qid);
    setSelectedDataset(await getEvalDataset(selectedDataset.id));
    setDatasets(await listEvalDatasets());
  }

  async function handleRunEvaluation() {
    if (!selectedDataset || !targetDoc) return;
    setRunning(true);
    setError("");
    setNotice("");
    try {
      const result = await startEvalRun({
        dataset_id: selectedDataset.id,
        session_id: targetDoc.session_id,
        document_id: targetDoc.document_id,
        approved_only: true,
        stop_on_rate_limit: true,
      });
      setSelectedRun(result);
      if (result.status === "RUNNING") {
        setRuns(previous => [result, ...previous.filter(run => run.id !== result.id)]);
        setNotice("Evaluation started. Progress updates automatically.");
        return;
      }
      const [ov, rs] = await Promise.all([fetchEvalOverview(), listEvalRuns()]);
      setOverview(ov);
      setRuns(rs);
      if (result.error_message) setError(result.error_message);
      else setNotice(`Run ${result.status}: ${result.succeeded_questions}/${result.total_questions} approved question(s) evaluated.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation run failed.");
    } finally {
      setRunning(false);
    }
  }

  async function handleResumeRun(runId: string, questionId?: string) {
    const needsSource = selectedRun?.results.some(row =>
      (!questionId || row.question_id === questionId) && !row.generated_answer &&
      ["FAILED", "SKIPPED", "PENDING"].includes(row.status)
    );
    if (needsSource && (!targetDoc || selectedDataset?.id !== selectedRun?.dataset_id)) {
      setError("Select this run in Evaluation History, then choose its source PDF under Target Document and retry.");
      return;
    }
    setRunning(true);
    setError("");
    setNotice("");
    try {
      const updated = await resumeEvalRun(runId, {
        session_id: needsSource ? targetDoc?.session_id : undefined,
        document_id: needsSource ? targetDoc?.document_id : undefined,
        question_ids: questionId ? [questionId] : undefined,
        stop_on_rate_limit: true,
      });
      setSelectedRun(updated);
      if (updated.status === "RUNNING") {
        setNotice("Retry started. Previously saved scores are preserved.");
        return;
      }
      const [ov, rs] = await Promise.all([fetchEvalOverview(), listEvalRuns()]);
      setOverview(ov);
      setRuns(rs);
      if (updated.error_message) setError(updated.error_message);
      else setNotice(
        `Resumed run ${updated.id.slice(0, 8)} → ${updated.status} (${updated.succeeded_questions}/${updated.total_questions} succeeded, ${updated.failed_questions} failed, ${updated.skipped_questions ?? 0} skipped).`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not resume evaluation run.");
    } finally {
      setRunning(false);
    }
  }

  async function handleCompare() {
    if (!baselineId || !candidateId) return;
    try {
      setComparison(await compareEvalRuns(baselineId, candidateId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not compare runs.");
    }
  }

  const reviewSummary = selectedDataset?.review_summary;
  const approvedCount = reviewSummary?.approved ?? 0;

  return (
    <div className="eval-shell">
      <div className="eval-header">
        <div>
          <h1><Activity size={22} /> RAGAS Evaluation Dashboard</h1>
          <p>Upload a PDF containing your questions and reference answers, review them, then evaluate ReGenRAG against your ground truth.</p>
        </div>
        <button className="secondary" onClick={() => void refresh()} disabled={loading}>
          {loading ? <LoaderCircle size={15} className="spin" /> : <RefreshCw size={15} />} Refresh
        </button>
      </div>

      {(error || notice) && (
        <div className={`banner eval-banner ${error ? "alert" : ""}`} role={error ? "alert" : "status"}>
          <span>{error || notice}</span>
          <button aria-label="Dismiss" onClick={() => { setError(""); setNotice(""); }}><X size={15} /></button>
        </div>
      )}

      {/* Overview KPIs */}
      <section className="eval-kpi-grid" aria-label="Evaluation overview">
        <div className="eval-kpi"><small>Total runs</small><strong>{overview?.total_runs ?? 0}</strong></div>
        <div className="eval-kpi"><small>Processed</small><strong>{overview?.total_questions_evaluated ?? 0}</strong></div>
        <div className="eval-kpi"><small>Succeeded</small><strong className="processed">{overview?.succeeded_evaluations ?? 0}</strong></div>
        <div className="eval-kpi"><small>Failed</small><strong className="failed">{overview?.failed_evaluations ?? 0}</strong></div>
        <div className="eval-kpi"><small>Skipped</small><strong>{overview?.skipped_evaluations ?? 0}</strong></div>
        <div className="eval-kpi"><small>Pending</small><strong>{overview?.pending_evaluations ?? 0}</strong></div>
        <div className="eval-kpi"><small>Latest status</small><strong>{overview?.latest_run?.status ?? "NONE"}</strong></div>
      </section>

      {/* A. Upload Q&A PDF & B. Target Document / Run Evaluation */}
      <section className="eval-grid-two">
        <div className="eval-card">
          <h3><FileUp size={16} /> A. Import Q&amp;A Dataset PDF</h3>
          <div className="eval-form">
            <input
              placeholder="Dataset name (optional, defaults to PDF filename)"
              value={importName}
              onChange={e => setImportName(e.target.value)}
            />
            <input
              hidden
              type="file"
              accept=".pdf,application/pdf"
              ref={pdfInputRef}
              onChange={e => { void handleImportQaPdf(e.target.files?.[0]); e.target.value = ""; }}
            />
            <button className="primary" disabled={importing} onClick={() => pdfInputRef.current?.click()}>
              {importing ? <LoaderCircle size={15} className="spin" /> : <FileUp size={15} />}
              {importing ? "Extracting Q&A pairs…" : "Upload Q&A PDF"}
            </button>
            <small>
              Deterministically extracts <code>Q:/A:</code>, <code>Question:/Reference Answer:</code>, or numbered pairs.
              Zero LLM calls; reference answers are preserved verbatim.
            </small>
          </div>
          {importSummary && (
            <div className="eval-gen-stats">
              <strong>Imported {importSummary.filename} ({importSummary.page_count} page(s))</strong>
              <p>
                Extracted: {importSummary.total_extracted} · Complete pairs: {importSummary.complete_pairs} ·{" "}
                Flagged for correction: {importSummary.flagged_entries}
              </p>
              {importSummary.warnings.map((w, i) => (
                <small key={i} className="failed">{w}</small>
              ))}
            </div>
          )}
        </div>

        <div className="eval-card">
          <h3><Play size={16} /> B. Target Document &amp; Run Evaluation</h3>
          <div className="eval-form">
            <label>
              <span>Target processed document</span>
              <select
                disabled={running || loading}
                value={targetDoc?.document_id ?? ""}
                onChange={e => {
                  setSelectedDocId(e.target.value);
                  setError("");
                }}
              >
                <option value="">Select processed PDF…</option>
                {availableDocs.map(doc => (
                  <option key={doc.document_id} value={doc.document_id}>
                    {doc.filename} ({doc.chunk_count} chunks · {doc.session_id === activeSessionId ? "current workspace" : doc.session_id.slice(0, 8)})
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Target session UUID</span>
              <input
                placeholder="Select a processed PDF above"
                value={targetDoc?.session_id ?? ""}
                readOnly
              />
            </label>
            {!loading && !targetDoc && (
              <small role="status" className={missingTarget ? "failed" : "eval-empty"}>
                {missingTarget && "The original PDF is no longer available. Its session may have expired. "}
                Select the source PDF above. If it is missing, upload it in the workspace, then refresh this dashboard.
                Your benchmark questions are saved.
              </small>
            )}
            {targetDoc && missingTarget && (
              <small>Using the selected replacement PDF for this run. The saved dataset stays unchanged.</small>
            )}
            <button
              className="primary"
              disabled={!selectedDataset || !targetDoc || approvedCount === 0 || running || loading}
              onClick={() => void handleRunEvaluation()}
            >
              {running ? <LoaderCircle size={15} className="spin" /> : <Play size={15} />}
              {running ? "Running RAGAS evaluation…" : `Run Approved Questions (${approvedCount})`}
            </button>
            <small>Evaluates approved questions using the existing ReGenRAG pipeline and your supplied reference answers.</small>
          </div>
        </div>
      </section>

      {/* Datasets Selector & Manual Entry */}
      <section className="eval-grid-two">
        <div className="eval-card">
          <h3><Database size={16} /> Datasets</h3>
          <form className="eval-form" onSubmit={e => void handleCreateDataset(e)}>
            <div className="eval-inline">
              <input
                placeholder="New manual dataset name"
                value={newDatasetName}
                onChange={e => setNewDatasetName(e.target.value)}
              />
              <button type="submit" className="secondary"><Plus size={14} /> Create</button>
            </div>
          </form>
          {!datasets.length && <p className="eval-empty">No datasets yet. Upload a Q&amp;A PDF or create one manually.</p>}
          <ul className="eval-list">
            {datasets.map(ds => (
              <li key={ds.id} className={selectedDataset?.id === ds.id ? "active" : ""}>
                <button className="eval-list-select" onClick={() => void selectDataset(ds.id)}>
                  <strong>{ds.name}</strong>
                  <small>{ds.question_count} questions · {ds.run_count} runs{ds.source_filename ? ` · ${ds.source_filename}` : ""}</small>
                </button>
                <button className="icon-button" aria-label={`Delete ${ds.name}`} onClick={() => void handleDeleteDataset(ds.id)}>
                  <Trash2 size={15} />
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div className="eval-card">
          <h3><Plus size={16} /> Add Manual Question &amp; Reference</h3>
          {!selectedDataset ? (
            <p className="eval-empty">Select or create a dataset to add questions manually.</p>
          ) : (
            <form className="eval-form" onSubmit={e => void handleAddQuestion(e)}>
              <textarea rows={2} placeholder="Question" value={newQuestion} onChange={e => setNewQuestion(e.target.value)} />
              <textarea rows={2} placeholder="Exact reference answer" value={newRefAnswer} onChange={e => setNewRefAnswer(e.target.value)} />
              <div className="eval-inline">
                <select value={newCategory} onChange={e => setNewCategory(e.target.value as EvaluationCategory)}>
                  {ALL_CATEGORIES.map(c => <option key={c} value={c}>{c.replace(/_/g, " ")}</option>)}
                </select>
                <input placeholder="Pages (e.g. 1,2)" value={newPages} onChange={e => setNewPages(e.target.value)} />
              </div>
              <button type="submit" className="secondary"><Plus size={14} /> Add question</button>
            </form>
          )}
        </div>
      </section>

      {/* C. Extracted Q&A Preview & Review */}
      {selectedDataset && (
        <section className="eval-card">
          <div className="eval-card-head">
            <div>
              <h3>C. Review Dataset — {selectedDataset.name}</h3>
              {reviewSummary && (
                <small>
                  {reviewSummary.total} total · {reviewSummary.pending_review} pending ·{" "}
                  {reviewSummary.approved} approved · {reviewSummary.rejected} rejected ·{" "}
                  {reviewSummary.needs_correction} needs correction
                </small>
              )}
            </div>
            <div className="eval-export-actions">
              <button className="secondary" disabled={!checkedIds.length} onClick={() => void handleBulkReview("APPROVED")}>
                <CheckCircle2 size={14} /> Approve ({checkedIds.length})
              </button>
              <button className="secondary" disabled={!checkedIds.length} onClick={() => void handleBulkReview("REJECTED")}>
                <XCircle size={14} /> Reject ({checkedIds.length})
              </button>
            </div>
          </div>
          {!selectedDataset.questions.length ? (
            <p className="eval-empty">No questions yet. Upload a Q&amp;A PDF or add questions manually.</p>
          ) : (
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th style={{ width: 28 }}>
                      <input
                        type="checkbox"
                        aria-label="Select all questions"
                        checked={checkedIds.length === selectedDataset.questions.length}
                        onChange={e =>
                          setCheckedIds(
                            e.target.checked ? selectedDataset.questions.map(q => q.id) : [],
                          )
                        }
                      />
                    </th>
                    <th>Question &amp; Reference Answer (verbatim)</th>
                    <th>Category / Pages</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {selectedDataset.questions.map(q => (
                    <tr key={q.id}>
                      <td>
                        <input
                          type="checkbox"
                          checked={checkedIds.includes(q.id)}
                          onChange={e =>
                            setCheckedIds(prev =>
                              e.target.checked ? [...prev, q.id] : prev.filter(id => id !== q.id),
                            )
                          }
                        />
                      </td>
                      <td>
                        <strong>{q.question}</strong>
                        <p className="eval-ref-preview">{q.reference_answer ?? "Missing reference answer — please edit"}</p>
                        {q.reviewer_notes && <small className="failed">{q.reviewer_notes}</small>}
                      </td>
                      <td>
                        <span className="eval-badge">{q.category}</span>
                        <small style={{ display: "block", marginTop: 4 }}>
                          Pages {q.source_pages?.join(", ") ?? "—"}
                        </small>
                      </td>
                      <td>
                        <span className={`eval-status ${(q.review_status ?? "APPROVED").toLowerCase()}`}>
                          {REVIEW_LABELS[q.review_status ?? "APPROVED"]}
                        </span>
                      </td>
                      <td>
                        <div className="eval-row-actions">
                          <button className="icon-button" title="Edit" onClick={() => openEditModal(q)}><Pencil size={14} /></button>
                          <button className="icon-button" title="Approve" onClick={() => void handleReview(q.id, "APPROVED")}><CheckCircle2 size={14} /></button>
                          <button className="icon-button" title="Reject" onClick={() => void handleReview(q.id, "REJECTED")}><XCircle size={14} /></button>
                          <button className="icon-button" title="Delete" onClick={() => void handleDeleteQuestion(q.id)}><Trash2 size={14} /></button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Run Progress, Resume & RAGAS Metrics */}
      {selectedRun && (
        <section className="eval-card">
          <div className="eval-card-head">
            <div>
              <h3>Run {selectedRun.id.slice(0, 8)} — <span className={`eval-status ${selectedRun.status.toLowerCase()}`}>{selectedRun.status}</span></h3>
              <small>
                Total: {selectedRun.total_questions} · Processed: {selectedRun.processed_questions ?? selectedRun.completed_questions} ·{" "}
                Succeeded: {selectedRun.succeeded_questions} · Failed: {selectedRun.failed_questions} ·{" "}
                Skipped: {selectedRun.skipped_questions ?? 0} · Pending: {selectedRun.pending_questions ?? 0}
              </small>
            </div>
            {selectedRun.can_resume && (
              <button className="primary" disabled={running} onClick={() => void handleResumeRun(selectedRun.id)}>
                {running ? <LoaderCircle size={14} className="spin" /> : <RotateCcw size={14} />}
                Resume Evaluation
              </button>
            )}
          </div>
          <div className="eval-bar-track" style={{ marginBottom: 10 }} aria-label="Evaluation progress">
            <div
              className={`eval-bar-fill ${selectedRun.status === "COMPLETED" ? "good" : selectedRun.status === "FAILED" ? "low" : "warn"}`}
              style={{
                width: `${selectedRun.total_questions > 0
                  ? Math.round(((selectedRun.processed_questions ?? selectedRun.completed_questions) / selectedRun.total_questions) * 100)
                  : 0}%`,
              }}
            />
          </div>
          {selectedRun.rate_limited && (
            <p className="failed" style={{ fontSize: 13 }}>
              The provider returned HTTP 429. Once quota resets, retry one question below or select <strong>Resume Evaluation</strong> to finish all remaining work.
            </p>
          )}
          {selectedRun.error_message && !selectedRun.rate_limited && (
            <p className="failed" style={{ fontSize: 13 }}>{selectedRun.error_message}</p>
          )}
        </section>
      )}

      <MetricsCard
        title={selectedRun ? `Metrics — Run ${selectedRun.id.slice(0, 8)} (${selectedRun.status})` : "Latest Metrics"}
        metrics={selectedRun?.metrics ?? overview?.latest_metrics ?? {
          context_precision: null, context_recall: null, faithfulness: null, answer_relevancy: null,
        }}
      />

      {/* Question-Level Evaluation Results */}
      <section className="eval-card">
        <div className="eval-card-head">
          <h3>Question-Level Evaluation</h3>
          {selectedRun && (
            <div className="eval-export-actions">
              <a className="secondary eval-link-btn" href={getExportUrl(selectedRun.id, "json")} download><Download size={14} /> JSON</a>
              <a className="secondary eval-link-btn" href={getExportUrl(selectedRun.id, "csv")} download><Download size={14} /> CSV</a>
            </div>
          )}
        </div>
        {!selectedRun || !selectedRun.results.length ? (
          <p className="eval-empty">Select or run an evaluation to inspect per-question RAGAS metrics.</p>
        ) : (
          <div className="eval-table-wrap">
            <table className="eval-table">
              <thead>
                <tr><th>Question</th><th>Reference</th><th>Generated</th><th>CP</th><th>CR</th><th>Faith.</th><th>Rel.</th><th>Status</th></tr>
              </thead>
              <tbody>
                {selectedRun.results.map(r => (
                  <tr key={r.id} onClick={() => setInspectedResult(r)} className="clickable">
                    <td>{r.question}</td>
                    <td>{r.reference_answer ? r.reference_answer.slice(0, 80) : "—"}</td>
                    <td>{r.generated_answer ? r.generated_answer.slice(0, 80) : "—"}</td>
                    <td>{fmtScore(r.context_precision)}</td>
                    <td>{fmtScore(r.context_recall)}</td>
                    <td>{fmtScore(r.faithfulness)}</td>
                    <td>{fmtScore(r.answer_relevancy)}</td>
                    <td>
                      <span className={`eval-status ${r.status.toLowerCase()}`}>{r.status}</span>
                      {selectedRun.can_resume && (
                        ["FAILED", "SKIPPED", "PENDING"].includes(r.status) ||
                        (r.status === "PARTIAL" && Object.values(r.metric_errors ?? {}).some(
                          message => !message.startsWith("Skipped:")
                        ))
                      ) && (
                        <button
                          className="secondary"
                          disabled={running}
                          aria-label={`Retry question ${r.question}`}
                          onClick={event => {
                            event.stopPropagation();
                            void handleResumeRun(selectedRun.id, r.question_id);
                          }}
                        >
                          <RotateCcw size={14} /> Retry
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Evaluation History */}
      <section className="eval-card">
        <h3>Evaluation History</h3>
        {!runs.length ? (
          <p className="eval-empty">No evaluation runs recorded yet.</p>
        ) : (
          <div className="eval-table-wrap">
            <table className="eval-table">
              <thead>
                <tr><th>Run</th><th>Dataset</th><th>Model</th><th>Status</th><th>OK / Fail / Skip / Pend</th><th>CP</th><th>CR</th><th>Faith.</th><th>Rel.</th></tr>
              </thead>
              <tbody>
                {runs.map(run => (
                  <tr
                    key={run.id}
                    className={`clickable ${selectedRun?.id === run.id ? "selected" : ""}`}
                    onClick={() => void selectRun(run)}
                  >
                    <td>{run.id.slice(0, 8)}</td>
                    <td>{run.dataset_name ?? run.dataset_id.slice(0, 8)}</td>
                    <td>{run.model || run.provider || "—"}</td>
                    <td><span className={`eval-status ${run.status.toLowerCase()}`}>{run.status}</span></td>
                    <td>{run.succeeded_questions} / {run.failed_questions} / {run.skipped_questions ?? 0} / {run.pending_questions ?? 0}</td>
                    <td>{fmtScore(run.metrics.context_precision)}</td>
                    <td>{fmtScore(run.metrics.context_recall)}</td>
                    <td>{fmtScore(run.metrics.faithfulness)}</td>
                    <td>{fmtScore(run.metrics.answer_relevancy)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Run Comparison */}
      <section className="eval-card">
        <h3><ArrowLeftRight size={16} /> Compare Runs</h3>
        <div className="eval-inline">
          <select value={baselineId} onChange={e => setBaselineId(e.target.value)}>
            <option value="">Select baseline run…</option>
            {runs.map(r => <option key={r.id} value={r.id}>{r.id.slice(0, 8)} · {r.dataset_name ?? "dataset"}</option>)}
          </select>
          <select value={candidateId} onChange={e => setCandidateId(e.target.value)}>
            <option value="">Select candidate run…</option>
            {runs.map(r => <option key={r.id} value={r.id}>{r.id.slice(0, 8)} · {r.dataset_name ?? "dataset"}</option>)}
          </select>
          <button className="secondary" disabled={!baselineId || !candidateId} onClick={() => void handleCompare()}>Compare</button>
        </div>
        {comparison && (
          <div className="eval-compare-grid">
            <div className="eval-kpi"><small>Context Precision Δ</small><strong>{fmtDelta(comparison.metric_deltas.context_precision)}</strong></div>
            <div className="eval-kpi"><small>Context Recall Δ</small><strong>{fmtDelta(comparison.metric_deltas.context_recall)}</strong></div>
            <div className="eval-kpi"><small>Faithfulness Δ</small><strong>{fmtDelta(comparison.metric_deltas.faithfulness)}</strong></div>
            <div className="eval-kpi"><small>Answer Relevancy Δ</small><strong>{fmtDelta(comparison.metric_deltas.answer_relevancy)}</strong></div>
          </div>
        )}
      </section>

      {/* Edit Question & Reference Modal */}
      {editingQuestion && (
        <dialog open className="modal eval-detail-modal" aria-label="Edit question and reference answer">
          <button className="icon-button dismiss" aria-label="Close" onClick={() => setEditingQuestion(null)}><X /></button>
          <h2>Edit Question &amp; Reference</h2>
          <div className="eval-form" style={{ marginTop: 12 }}>
            <label><span>Question</span><textarea rows={2} value={editQText} onChange={e => setEditQText(e.target.value)} /></label>
            <label><span>Reference answer</span><textarea rows={4} value={editRefText} onChange={e => setEditRefText(e.target.value)} /></label>
            <div className="eval-inline">
              <label>
                <span>Category</span>
                <select value={editCategory} onChange={e => setEditCategory(e.target.value as EvaluationCategory)}>
                  {ALL_CATEGORIES.map(c => <option key={c} value={c}>{c.replace(/_/g, " ")}</option>)}
                </select>
              </label>
              <label>
                <span>Pages</span>
                <input value={editPages} onChange={e => setEditPages(e.target.value)} placeholder="1, 2" />
              </label>
            </div>
            <label><span>Reviewer notes</span><textarea rows={2} value={editNotes} onChange={e => setEditNotes(e.target.value)} /></label>
            <div className="actions">
              <button className="secondary" onClick={() => void saveEdit("NEEDS_CORRECTION")}>Needs Correction</button>
              <button className="secondary" onClick={() => void saveEdit("REJECTED")}>Reject</button>
              <button className="primary" onClick={() => void saveEdit("APPROVED")}>Approve</button>
            </div>
          </div>
        </dialog>
      )}

      {/* Evaluation Result Detail Modal */}
      {inspectedResult && (
        <dialog open className="modal eval-detail-modal" aria-label="Result details">
          <button className="icon-button dismiss" aria-label="Close" onClick={() => setInspectedResult(null)}><X /></button>
          <h2>{inspectedResult.question}</h2>
          <p><strong>Status:</strong> {inspectedResult.status} · <strong>RAG Decision:</strong> {inspectedResult.rag_retrieval_decision ?? "—"}</p>
          <p><strong>Reference answer:</strong> {inspectedResult.reference_answer ?? "None"}</p>
          <p><strong>Generated answer:</strong> {inspectedResult.generated_answer ?? "None"}</p>
          {inspectedResult.error_message && <p className="failed"><strong>Error:</strong> {inspectedResult.error_message}</p>}
          {inspectedResult.metric_errors && (
            <div>
              <strong>Metric notes / errors:</strong>
              <ul>
                {Object.entries(inspectedResult.metric_errors).map(([k, v]) => (
                  <li key={k}><strong>{k}:</strong> {v}</li>
                ))}
              </ul>
            </div>
          )}
          {inspectedResult.retrieved_contexts && inspectedResult.retrieved_contexts.length > 0 && (
            <div>
              <strong>Retrieved contexts ({inspectedResult.retrieved_contexts.length}):</strong>
              <ul className="eval-ctx-list">
                {inspectedResult.retrieved_contexts.map(ctx => (
                  <li key={ctx.chunk_id}>
                    <small>Page {ctx.page_number ?? "—"} · {ctx.section ?? "UNKNOWN"} · score {ctx.score?.toFixed(3) ?? "—"}</small>
                    <p>{ctx.content}</p>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </dialog>
      )}
    </div>
  );
}
