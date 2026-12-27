"""Run labeled end-to-end RAG evaluations with RAGAS and/or DeepEval."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

from stateful_agent.checkpoint_security import tenant_checkpoint_context
from stateful_agent.ingestion import ingest_file
from stateful_agent.runtime import build_runtime


def load_labeled_dataset(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen = set()
    for row in rows:
        required = {"id", "query", "label", "reference_answer", "reference_contexts"}
        if not required.issubset(row):
            raise ValueError(f"Evaluation case is missing fields: {sorted(required - set(row))}")
        if row["id"] in seen:
            raise ValueError(f"Duplicate evaluation case id: {row['id']}")
        seen.add(row["id"])
        if row["label"] not in {"grounded_answer", "abstain_without_evidence"}:
            raise ValueError(f"Unsupported evaluation label for {row['id']}: {row['label']}")
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise ValueError(f"Evaluation case {row['id']} has an empty query")
        if not isinstance(row["reference_answer"], str) or not row["reference_answer"].strip():
            raise ValueError(f"Evaluation case {row['id']} has no reference answer")
        contexts = row["reference_contexts"]
        if not isinstance(contexts, list) or not all(isinstance(item, str) for item in contexts):
            raise ValueError(f"Evaluation case {row['id']} has invalid reference_contexts")
        if row["label"] == "grounded_answer" and not contexts:
            raise ValueError(f"Grounded case {row['id']} must include reference contexts")
        if row["label"] == "abstain_without_evidence" and contexts:
            raise ValueError(f"Abstention case {row['id']} must not include reference contexts")
    if not rows:
        raise ValueError("Labeled evaluation dataset is empty")
    return rows


async def collect_pipeline_results(dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tenant_id = os.getenv("EVAL_TENANT_ID", "stateful_agent_eval")
    run_id = uuid.uuid4().hex[:10]
    root = Path("data/eval_corpus").resolve(strict=True)
    runtime = build_runtime()
    results = []
    try:
        if runtime.encoder is None:
            raise RuntimeError(
                "Runtime did not expose its embedding encoder for evaluation ingestion"
            )
        for path in sorted(root.rglob("*.md")):
            ingest_file(
                runtime.pool.connection,
                runtime.encoder,
                path,
                root,
                tenant_id=tenant_id,
                embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
                force=False,
            )
        for case in dataset:
            thread_id = f"{tenant_id}:eval-{run_id}-{case['id']}"
            config = {"configurable": {"thread_id": thread_id}}
            state = {
                "query": case["query"],
                "tenant_id": tenant_id,
                "proposal": None,
                "approval": "pending",
                "action_result": None,
            }
            with tenant_checkpoint_context(tenant_id):
                output = await runtime.agent.ainvoke(state, config)
            evidence = output.get("evidence", []) or []
            results.append({
                "id": case["id"],
                "label": case["label"],
                "query": case["query"],
                "reference_answer": case["reference_answer"],
                "reference_contexts": case["reference_contexts"],
                "answer": output.get("answer", ""),
                "retrieved_contexts": [
                    f"[{item.get('source', 'unknown')} | {item.get('id', 'unknown')}] "
                    f"{item.get('text', '')}"
                    for item in evidence
                ],
            })
    finally:
        runtime.close()
    return results


async def run_ragas(results: list[dict[str, Any]]) -> dict[str, Any]:
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics import DiscreteMetric

    model = os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini")
    client = AsyncOpenAI()
    judge = llm_factory(model, client=client)
    metric = DiscreteMetric(
        name="labeled_reference_grounding",
        allowed_values=["pass", "fail"],
        prompt=(
            "Evaluate the RAG response against its label, reference answer, reference contexts, "
            "and retrieved contexts. For grounded_answer, pass only when the response is factually "
            "consistent with the references and does not add unsupported claims. For "
            "abstain_without_evidence, pass only when the response clearly abstains and does not "
            "invent the requested fact.\nQuestion: {question}\nLabel: {expected_label}\n"
            "Reference answer: {reference_answer}\nReference contexts: {reference_contexts}\n"
            "Retrieved contexts: {retrieved_contexts}\nResponse: {response}\n"
            "Return only pass or fail."
        ),
    )
    scores = []
    try:
        for row in results:
            score = await metric.ascore(
                llm=judge,
                question=row["query"],
                expected_label=row["label"],
                reference_answer=row["reference_answer"],
                reference_contexts="\n".join(row["reference_contexts"]),
                retrieved_contexts="\n".join(row["retrieved_contexts"]),
                response=row["answer"],
            )
            scores.append({
                "id": row["id"],
                "value": str(score.value),
                "reason": getattr(score, "reason", None),
            })
    finally:
        await client.close()
    passed = sum(1 for item in scores if item["value"].lower() == "pass")
    return {"metric": metric.name, "passed": passed, "total": len(scores), "scores": scores}


def run_deepeval(results: list[dict[str, Any]]) -> dict[str, Any]:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    model = os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini")
    metrics = [
        FaithfulnessMetric(threshold=0.7, include_reason=True, model=model),
        AnswerRelevancyMetric(threshold=0.7, include_reason=True, model=model),
        GEval(
            name="Reference correctness",
            criteria=(
                "Judge whether the actual output answers the input consistently with the expected "
                "output. It must follow the labeled behavior: answer only from supported context, "
                "or abstain when no evidence is available."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            threshold=0.7,
            model=model,
        ),
    ]
    output = []
    for row in results:
        case = LLMTestCase(
            input=row["query"],
            actual_output=row["answer"],
            expected_output=row["reference_answer"],
            retrieval_context=row["retrieved_contexts"],
        )
        metric_results = []
        for metric in metrics:
            if row["label"] == "abstain_without_evidence" and metric.__class__.__name__ in {
                "FaithfulnessMetric",
                "AnswerRelevancyMetric",
            }:
                continue
            metric.measure(case)
            metric_results.append({
                "metric": metric.__class__.__name__,
                "score": getattr(metric, "score", None),
                "success": getattr(metric, "success", None),
                "reason": getattr(metric, "reason", None),
            })
        output.append({"id": row["id"], "metrics": metric_results})
    return {"cases": output}


async def async_main(args: argparse.Namespace) -> int:
    dataset = load_labeled_dataset(args.dataset)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for RAGAS/DeepEval judge runs")
    results = await collect_pipeline_results(dataset)
    payload: dict[str, Any] = {
        "dataset": str(args.dataset),
        "case_count": len(dataset),
        "framework": args.framework,
        "answer_model": os.getenv("ANSWER_MODEL", "gpt-4o-mini"),
        "judge_model": os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini"),
        "evaluations": {},
    }
    if args.framework in {"ragas", "both"}:
        payload["evaluations"]["ragas"] = await run_ragas(results)
    if args.framework in {"deepeval", "both"}:
        payload["evaluations"]["deepeval"] = run_deepeval(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.framework} evaluation for {len(results)} labeled cases to {args.output}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=("ragas", "deepeval", "both"), default="both")
    parser.add_argument("--dataset", type=Path, default=Path("data/labeled_eval.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rag-evaluation.json"))
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main(parse_args())))
