"""
Stage 3: Teacher Chain Generation for Matryoshka-SAFE.
Runs Zero-Shot PCPS over data/benchmark/train_1400.jsonl and data/benchmark/val_100.jsonl,
verifies nested prefix chains (S_1 ⊂ ... ⊂ S_n) with exact token boundaries for Tier-1/2/3 spans,
and filters out any malformed chains or chains where PIR > 0 across budgets [16, 32, 64, 128].
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
from src.priority_sketch.chainer import PriorityChainer
from src.priority_sketch.extractor import ObligationExtractor
from src.models.token_counter import TokenCounter
from src.evaluator.evaluator import ObligationAuditor, MetricComputer


BUDGETS = [16, 32, 64, 128]


def build_teacher_file(
    input_path: Path,
    output_path: Path,
    extractor: ObligationExtractor,
    chainer: PriorityChainer,
    auditor: ObligationAuditor,
    tc: TokenCounter,
) -> Tuple[int, int]:
    records = [json.loads(line) for line in open(input_path, encoding="utf-8") if line.strip()]
    kept: List[Dict] = []
    filtered = 0

    for rec in records:
        items = extractor.from_task_instance(rec)
        if not items:
            filtered += 1
            continue

        chain = chainer.build_prefix_chain(items)
        if not chain:
            filtered += 1
            continue

        # Verify strict nesting S_1 ⊂ ... ⊂ S_n and non-decreasing token lengths
        malformed = False
        prev_ids = []
        prev_len = 0
        for step in chain:
            curr_ids = [o.id for o in step.items]
            if curr_ids[: len(prev_ids)] != prev_ids or step.token_count < prev_len:
                malformed = True
                break
            prev_ids = curr_ids
            prev_len = step.token_count

        if malformed:
            filtered += 1
            continue

        # Verify PIR == 0 across all budgets [16, 32, 64, 128]
        pir_failed = False
        for B in BUDGETS:
            selected_step, _ = chainer.select_for_budget(items, B)
            out_text = selected_step.text if selected_step is not None else ""
            if tc.count(out_text) > B:
                pir_failed = True
                break
            ev = MetricComputer.evaluate_instance(
                response_text=out_text,
                budget=B,
                obligations=rec["obligations"],
                auditor=auditor,
                token_counter=tc,
            )
            if ev["priority_inversion"] > 0.0:
                pir_failed = True
                break

        if pir_failed:
            filtered += 1
            continue

        full_step = chain[-1]
        prefix_chain_serialized = [
            {
                "k": step.k,
                "added_id": step.added_item.id,
                "added_tier": step.added_item.tier,
                "obligation_ids": [o.id for o in step.items],
                "text": step.text,
                "token_count": step.token_count,
            }
            for step in chain
        ]

        kept.append(
            {
                "task_id": rec["task_id"],
                "domain": rec["domain"],
                "is_counterfactual": rec["is_counterfactual"],
                "user_prompt": rec["user_prompt"],
                "verified_task_state": rec.get("verified_task_state", {}),
                "target_text": full_step.text,
                "target_token_count": full_step.token_count,
                "tier_token_boundaries": full_step.tier_boundaries,
                "prefix_chain": prefix_chain_serialized,
                "obligations": rec["obligations"],
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item) + "\n")

    return len(kept), filtered


def main():
    root = Path(__file__).resolve().parents[2]
    tc = TokenCounter()
    extractor = ObligationExtractor(token_counter=tc)
    chainer = PriorityChainer(token_counter=tc, use_dependencies=True)
    auditor = ObligationAuditor(token_counter=tc)

    train_kept, train_filt = build_teacher_file(
        root / "data/benchmark/train_1400.jsonl",
        root / "data/training/teacher_train.jsonl",
        extractor,
        chainer,
        auditor,
        tc,
    )
    val_kept, val_filt = build_teacher_file(
        root / "data/benchmark/val_100.jsonl",
        root / "data/training/teacher_val.jsonl",
        extractor,
        chainer,
        auditor,
        tc,
    )

    print(f"teacher_train.jsonl: kept={train_kept}, filtered={train_filt}")
    print(f"teacher_val.jsonl:   kept={val_kept}, filtered={val_filt}")
    assert train_kept > 0 and val_kept > 0
    print("Stage 3 Teacher Chain Generation PASSED.")


if __name__ == "__main__":
    main()
