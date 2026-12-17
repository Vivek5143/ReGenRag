import { ChartNoAxesColumn, ChevronDown } from "lucide-react";
import type { HealingAction, QueryResponse, RetrievalFailureCategory } from "../types/query";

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
  HIGH_RELEVANCE_LOW_SIMILARITY: "Relevant evidence with low similarity",
};

export default function RetrievalAnalysis({ response }: { response: QueryResponse }) {
  const {
    retrieval_grading: grading, llm_relevance: relevance, attempts, healing_steps: steps,
    grounding_score: score, rewritten_query: rewrite, failure_category: failure, retry_exhausted: exhausted,
  } = response;
  const sufficient = grading?.sufficient || relevance?.has_relevant_evidence;
  const accepted = !exhausted && !failure;

  return (
    <details className="disclosure analysis">
      <summary>
        <ChartNoAxesColumn size={17} /> Retrieval analysis
        <small className={accepted ? "processed" : "failed"}>{accepted ? "Grounded" : "Answer withheld"}</small>
        <ChevronDown />
      </summary>
      <dl>
        <dt>Retrieval</dt><dd>{response.sources.length} chunks · {sufficient ? "Sufficient" : "Insufficient"}</dd>
        {grading && <>
          <dt>Similarity check</dt><dd>{grading.sufficient ? "Passed" : "Below threshold"} · {grading.threshold} threshold</dd>
          <dt>Chunk relevance</dt><dd>{grading.relevant_count} relevant · {grading.low_relevance_count} low relevance</dd>
          <dt>Similarity scores</dt><dd>{grading.best_score?.toFixed(2) ?? "—"} best · {grading.average_score?.toFixed(2) ?? "—"} average</dd>
        </>}
        {relevance && <><dt>LLM relevance</dt><dd>{relevance.reason}</dd></>}
        <dt>Generation</dt><dd>{accepted ? "Answer returned" : "Answer withheld"}</dd>
        <dt>Grounding score</dt><dd>{score?.toFixed(2) ?? "Not evaluated"}</dd>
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
