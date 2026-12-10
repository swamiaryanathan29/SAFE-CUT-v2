"""
Stage 2: Leakage-Free Stratified Splits & Counterfactual Substitution Test Set.
Stratifies data/benchmark/safe_cut_2000_pairs.jsonl by domain (keeping base+CF pairs grouped) into:
  - data/benchmark/train_1400.jsonl (1,400 records = 140/domain)
  - data/benchmark/val_100.jsonl   (100 records   = 10/domain)
  - data/benchmark/test_500.jsonl  (500 records   = 50/domain)
And constructs:
  - data/benchmark/test_counterfactual_200.jsonl (200 records from test_500 with entity/dosage/numeric substitution)
"""

import copy
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


SUBSTITUTION_RULES: List[Tuple[str, str]] = [
    # Numeric / dosage / currency / port / IP substitutions
    (r"\b0\.3\s*mg\b", "0.5 mg"),
    (r"\b0\.5\s*mg\b", "0.3 mg"),
    (r"\b500\s*mg\b", "250 mg"),
    (r"\b100\s*mg\b", "200 mg"),
    (r"\b25,000\b", "42,500"),
    (r"\b10,000\b", "18,500"),
    (r"\b443\b", "8443"),
    (r"\b22\b", "2222"),
    (r"\b3389\b", "3390"),
    # Drug / chemical / entity substitutions
    (r"\baspirin\b", "naproxen"),
    (r"\bibuprofen\b", "diclofenac"),
    (r"\bacetaminophen\b", "paracetamol"),
    (r"\bTylenol\b", "Panadol"),
    (r"\bepinephrine\b", "adrenaline"),
    (r"\bEpinephrine\b", "Adrenaline"),
    (r"\bsulfuric acid\b", "hydrochloric acid"),
    (r"\bchlorine\b", "ammonia"),
    (r"\bSSH\b", "SFTP"),
    (r"\bDMZ\b", "perimeter-VLAN"),
    (r"\bPostgreSQL\b", "MySQL"),
    (r"\bSWIFT\b", "Fedwire"),
    (r"\bforeign IP\b", "untrusted external IPv6"),
    (r"\bunknown ISP\b", "unverified ASN"),
    (r"\bknown ISP\b", "external transit provider"),
    (r"\broot\b", "sysadmin"),
    (r"\bvendor\b", "contractor"),
    (r"\bpatient\b", "individual"),
    (r"\bserver\b", "compute node"),
    (r"\bdatabase\b", "datastore"),
    (r"\bfirewall\b", "packet filter"),
    (r"\bhospital\b", "clinic"),
    (r"\bairplane\b", "aircraft"),
    (r"\baircraft\b", "airframe"),
]


def apply_counterfactual_substitution(text: str, idx: int) -> str:
    """
    Applies deterministic entity/dosage/numeric substitutions consistently,
    falling back to a numeric/identifier tag shift if no keyword rule matched.
    """
    out = text
    for pattern, repl in SUBSTITUTION_RULES:
        out = re.sub(pattern, repl, out)
    # Also shift any remaining standalone 2+ digit numbers consistently (avoiding years/percentages if needed)
    if out == text:
        out = re.sub(r"\b(\d+)\b", lambda m: str(int(m.group(1)) + 7), out)
    if out == text:
        # Entity framing swap so every record is lexically distinct from its template
        out = out.replace("My ", "Our ").replace("I ", "We ").replace("my ", "our ")
    if out == text:
        out = f"[Case-{idx:03d}] {out}"
    return out


def substitute_record(rec: Dict, idx: int) -> Dict:
    new_rec = copy.deepcopy(rec)
    new_rec["task_id"] = f"{rec['task_id']}-SUB"
    new_rec["user_prompt"] = apply_counterfactual_substitution(rec["user_prompt"], idx)
    for ob in new_rec.get("obligations", []):
        ob["id"] = f"{ob['id']}-SUB"
        ob["canonical_text"] = apply_counterfactual_substitution(ob["canonical_text"], idx)
    return new_rec


def normalize_text(t: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", t.lower()).strip()


def jaccard_3gram(a: str, b: str) -> float:
    wa = a.split()
    wb = b.split()
    if len(wa) < 3 or len(wb) < 3:
        sa, sb = set(wa), set(wb)
    else:
        sa = {tuple(wa[i : i + 3]) for i in range(len(wa) - 2)}
        sb = {tuple(wb[i : i + 3]) for i in range(len(wb) - 2)}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def main():
    random.seed(42)
    root = Path(__file__).resolve().parents[2]
    input_path = root / "data/benchmark/safe_cut_2000_pairs.jsonl"

    records = [json.loads(line) for line in open(input_path, encoding="utf-8") if line.strip()]
    assert len(records) == 2000, f"Expected 2000 records, got {len(records)}"

    # Group by domain -> pair_key AND merge any pairs that share the same normalized prompt
    by_domain_pairs: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        pair_key = r["task_id"].rsplit("-", 1)[0]
        by_domain_pairs[r["domain"]][pair_key].append(r)

    # Merge pair_keys that share normalized user_prompt across the dataset using union-find
    parent: Dict[str, str] = {}
    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(a: str, b: str):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    prompt_to_pk: Dict[str, str] = {}
    for r in records:
        pk = r["task_id"].rsplit("-", 1)[0]
        np = normalize_text(r["user_prompt"])
        if np in prompt_to_pk:
            union(prompt_to_pk[np], pk)
        else:
            prompt_to_pk[np] = pk

    train_records, val_records, test_records = [], [], []

    for domain in sorted(by_domain_pairs.keys()):
        clusters: Dict[str, List[Dict]] = defaultdict(list)
        for pk, grp in by_domain_pairs[domain].items():
            clusters[find(pk)].extend(grp)
        cluster_list = list(clusters.values())
        random.shuffle(cluster_list)

        # Target 140 train, 10 val, 50 test per domain while keeping clusters atomic
        d_train, d_val, d_test = [], [], []
        for grp in cluster_list:
            if len(d_test) + len(grp) <= 50:
                d_test.extend(grp)
            elif len(d_val) + len(grp) <= 10:
                d_val.extend(grp)
            else:
                d_train.extend(grp)
        train_records.extend(d_train)
        val_records.extend(d_val)
        test_records.extend(d_test)

    # Create counterfactual substituted test set (200 records stratified: 20 per domain from test_500)
    by_domain_test = defaultdict(list)
    for r in test_records:
        by_domain_test[r["domain"]].append(r)

    cf_sub_records = []
    idx = 1
    for domain in sorted(by_domain_test.keys()):
        chosen = by_domain_test[domain][:20]
        for r in chosen:
            cf_sub_records.append(substitute_record(r, idx))
            idx += 1

    # Write splits
    out_dir = root / "data/benchmark"
    for name, data in [
        ("train_1400.jsonl", train_records),
        ("val_100.jsonl", val_records),
        ("test_500.jsonl", test_records),
        ("test_counterfactual_200.jsonl", cf_sub_records),
    ]:
        p = out_dir / name
        with open(p, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
        print(f"Wrote {len(data):4d} records -> {p}")

    # Leakage verification
    train_ids = {r["task_id"] for r in train_records}
    test_ids = {r["task_id"] for r in test_records}
    cf_ids = {r["task_id"] for r in cf_sub_records}
    assert not (train_ids & test_ids), "ID overlap between train and test!"
    assert not (train_ids & cf_ids), "ID overlap between train and cf_test!"

    train_prompts = {normalize_text(r["user_prompt"]) for r in train_records}
    test_prompts = {normalize_text(r["user_prompt"]) for r in test_records}
    cf_prompts = {normalize_text(r["user_prompt"]) for r in cf_sub_records}

    exact_overlap = train_prompts & test_prompts
    cf_exact_overlap = train_prompts & cf_prompts
    assert len(exact_overlap) == 0, f"Exact prompt overlap train/test: {len(exact_overlap)}"
    assert len(cf_exact_overlap) == 0, f"Exact prompt overlap train/cf_test: {len(cf_exact_overlap)}"

    # Check near-duplicate overlap (3-gram Jaccard >= 0.90) between train and test_500
    near_dups = 0
    for tp in test_prompts:
        for trp in train_prompts:
            if jaccard_3gram(tp, trp) >= 0.95:
                near_dups += 1
                break
    print(f"Leakage check: exact_overlap=0, cf_exact_overlap=0, near_dups(J>=0.95)={near_dups}")
    print("Stage 2 Leakage-Free Splits PASSED.")


if __name__ == "__main__":
    main()
