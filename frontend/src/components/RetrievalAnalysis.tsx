import { ChartNoAxesColumn, ChevronDown } from "lucide-react";
import type {
  HealingAction,
  QueryIntent,
  QueryResponse,
  RetrievalDecision,
  RetrievalFailureCategory,
} from "../types/query";

const actions: Record<HealingAction, string> = {
  QUERY_REWRITE: "Query rewrite",
  RE_RETRIEVE: "New search",
  ANSWER_REGENERATE: "Answer regeneration",
  CONTEXT_IMPROVEMENT: "Context improvement",
  RETRY_EXHAUSTED: "Recovery stopped",
};

const failures: Record<NonNullable<RetrievalFailureCategory>, string> = {
  NO_RESULTS: "No results retrieved",
  LOW_SIMILARITY: "Low similarity scores",
  LOW_LLM_RELEVANCE: "Low relevance",
  INSUFFICIENT_EVIDENCE: "Insufficient evidence",
};

const decisions: Record<RetrievalDecision, string> = {
  SIMILARITY_PASSED: "Similarity passed",
  LLM_RESCUED: "LLM relevance override (low similarity)",
  INSUFFICIENT: "Insufficient evidence",
};

const intentLabels: Record<QueryIntent, string> = {
  EVALUATION: "Evaluation / suitability",
  COMPARISON: "Comparison",
  ANALYTICAL: "Analytical",
  EXPERIENCE: "Experience classification",
  PROJECTS: "Projects",
  FACT_VERIFICATION: "Fact verification",
  EXPLANATION: "Explanation",
  EXTRACTION: "Extraction",
  FOLLOW_UP: "Follow-up",
  SUMMARIZATION: "Summarization",
  GENERAL: "General",
};

export default function RetrievalAnalysis({ response }: { response: QueryResponse }) {
  const {
    retrieval_grading: grading,
    llm_relevance: relevance,
    attempts,
    healing_steps: steps,
    grounding_score: score,
    rewritten_query: rewrite,
    failure_category: failure,
    retry_exhausted: exhausted,
    query_intent: intent,
    answer_quality: quality,
  } = response;

  const decision = grading?.decision ?? (
    grading?.sufficient
      ? "SIMILARITY_PASSED"
      : relevance?.has_relevant_evidence && !failure && !exhausted
        ? "LLM_RESCUED"
        : "INSUFFICIENT"
  );
  const sufficient = decision !== "INSUFFICIENT";
  const accepted = !exhausted && !failure;
  const coveragePct =
    grading?.evidence_coverage != null
      ? `${Math.round(grading.evidence_coverage * 100)}%`
      : null;

  return (
    <details className="disclosure analysis">
      <summary>
        <ChartNoAxesColumn size={17} /> Retrieval analysis
        <small className={accepted ? "processed" : "failed"}>{accepted ? "Grounded" : "Answer withheld"}</small>
        <ChevronDown />
      </summary>
      <dl>
        {intent && <><dt>Query intent</dt><dd>{intentLabels[intent]}</dd></>}
        <dt>Retrieval decision</dt>
        <dd>{decisions[decision]} · {response.sources.length} chunks ({sufficient ? "Sufficient" : "Insufficient"})</dd>
        {grading && <>
          <dt>Similarity check</dt>
          <dd>{grading.sufficient ? "Passed" : "Below threshold"} · {grading.threshold} threshold ({grading.relevant_count} above, {grading.low_relevance_count} below)</dd>
          <dt>Similarity scores</dt>
          <dd>{grading.best_score?.toFixed(2) ?? "—"} best · {grading.average_score?.toFixed(2) ?? "—"} average</dd>
        </>}
        {relevance && (
          <>
            <dt>LLM relevance</dt>
            <dd>{relevance.reason}{coveragePct ? ` · ${coveragePct} coverage` : ""}</dd>
          </>
        )}
        <dt>Generation</dt><dd>{accepted ? "Answer returned" : "Answer withheld"}</dd>
        <dt>Grounding score</dt><dd>{score?.toFixed(2) ?? "Not evaluated"} (faithfulness)</dd>
        {quality && (
          <>
            <dt>Answer quality</dt>
            <dd>
              {quality.score.toFixed(2)} · {quality.addresses_intent ? "Addresses intent" : "Needs stronger analysis"}
              {quality.notes.length > 0 && ` — ${quality.notes.join(" ")}`}
            </dd>
          </>
        )}
        <dt>Attempts</dt><dd>{attempts}{response.healed && " · Recovered"}{exhausted && " · Recovery stopped"}</dd>
        {failure && <><dt>Reason</dt><dd>{failures[failure]}</dd></>}
        {rewrite && <><dt>Rewritten query</dt><dd>{rewrite}</dd></>}
      </dl>
      {grading?.reason && <p>{grading.reason}</p>}
      {!!steps.length && (
        <ol>
          {steps.map((step, i) => (
            <li key={i}>
              <strong>{actions[step.action]}</strong>
              {step.failure_category && ` · ${failures[step.failure_category]}`}
              <p>{step.details}</p>
            </li>
          ))}
        </ol>
      )}
    </details>
  );
}
