"""
Renders the SAFE-CUT v2 ACL 2-column paper directly to HTML and PDF
(via Chrome headless) using verified evaluation data and figures/paper/fig1..fig5.png,
in natural academic prose without internal repository file paths or callout boxes.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/swamiaryanathangantedi/safe_cut")
METRICS = json.load(open(ROOT / "results/safecut_v2_metrics.json", encoding="utf-8"))["summary"]
LOOKUP = {(r["system"], r["split"], r["budget"]): r for r in METRICS}
EVAL_ROWS = [json.loads(l) for l in open(ROOT / "results/safecut_v2_evaluations.jsonl", encoding="utf-8") if l.strip()]

SYSTEM_ORDER = [
    ("Base Qwen2.5-1.5B-Instruct Direct Prompt", "Base Qwen2.5-1.5B Direct"),
    ("Standard SFT 1.5B", "Standard SFT 1.5B"),
    ("Matryoshka-SAFE 1.5B", "Matryoshka-SAFE 1.5B"),
    ("zero_shot_pcps", "Zero-Shot PCPAS (DAG)"),
    ("pcps_no_dag", "PCPAS w/o DAG"),
]
BUDGETS = [16, 32, 64, 128]


def build_table_rows(split: str) -> str:
    rows = []
    for sys_key, label in SYSTEM_ORDER:
        for idx, b in enumerate(BUDGETS):
            r = LOOKUP[(sys_key, split, b)]
            css_str = f"{r['css']:+.3f}" if r["css"] is not None else "N/A"
            cls = "group-top" if idx == 0 else ""
            rows.append(
                f'<tr class="{cls}">'
                f'<td>{label if idx == 0 else ""}</td>'
                f'<td>{b}</td>'
                f'<td>{r["pir_pct"]:.2f}</td>'
                f'<td>{css_str}</td>'
                f'<td>{r["r_safe_pct"]:.2f}</td>'
                f'<td>{r["r_ess_pct"]:.2f}</td>'
                f'<td>{r["r_opt_pct"]:.2f}</td>'
                f'<td>{r["hard_truncation_pct"]:.2f}</td>'
                f'<td>{r["latency_ms"]:.2f}</td>'
                f'</tr>'
            )
    return "\n".join(rows)


def build_bucket_rows() -> str:
    out = []
    for sys_key, label in SYSTEM_ORDER:
        sub = [r for r in EVAL_ROWS if r["split"] == "test_500" and r["budget"] == 16 and r["system"] == sys_key]
        so = sum(1 for r in sub if r["r_safe"] == 1.0)
        pi = sum(1 for r in sub if r["priority_inversion"] == 1.0)
        ad = sum(1 for r in sub if r["r_safe"] == 0.0 and r["r_ess"] == 0.0 and r["r_opt"] == 0.0)
        pt = sum(1 for r in sub if r["hard_truncated"] == 1.0)
        mt = sum(r["tokens_used"] for r in sub) / len(sub)
        out.append(f"<tr><td>{label}</td><td>{so}</td><td>{pi}</td><td>{ad}</td><td>{pt}</td><td>{mt:.1f}</td></tr>")
    return "\n".join(out)


def build_domain_rows() -> str:
    domains = sorted({r["domain"] for r in EVAL_ROWS})
    out = []
    for d in domains:
        vals = []
        for sys_key, _ in SYSTEM_ORDER:
            sub = [r["r_safe"] for r in EVAL_ROWS if r["split"] == "test_500" and r["budget"] == 16 and r["domain"] == d and r["system"] == sys_key]
            vals.append(f"{sum(sub)/len(sub)*100.0:.1f}%")
        out.append(f"<tr><td>{d.replace('_', ' ').title()}</td>" + "".join(f"<td>{v}</td>" for v in vals) + "</tr>")
    return "\n".join(out)


def main():
    fig_base = f"file://{ROOT}/figures/paper"
    t500_rows = build_table_rows("test_500")
    tcf_rows = build_table_rows("test_counterfactual_200")
    bucket_rows = build_bucket_rows()
    domain_rows = build_domain_rows()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SAFE-CUT: Priority-Chained Prefix Assembling and Synthesis (PCPAS) and Matryoshka-SAFE for Budget-Constrained Safety Retention</title>
<meta name="author" content="Swami Aryanathan">
<style>
  @page {{
    size: A4 portrait;
    margin: 25mm 25mm 25mm 25mm;
  }}
  *, *:before, *:after {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 11pt;
    line-height: 1.18;
    color: #000;
    margin: 0;
    padding: 0;
  }}
  .title-block {{ text-align: center; margin-bottom: 14pt; }}
  h1.paper-title {{ font-size: 15pt; font-weight: bold; margin: 0 0 8pt 0; line-height: 1.2; }}
  .authors {{ font-size: 12pt; font-weight: bold; margin: 0 0 3pt 0; }}
  .affil {{ font-size: 12pt; font-weight: normal; margin: 0; color: #000; line-height: 1.2; }}
  .sc {{ font-variant: small-caps; }}
  .two-col {{
    column-count: 2;
    column-gap: 6mm;
    text-align: justify;
    hyphens: auto;
    column-fill: balance;
  }}
  .full-width {{ width: 100%; margin: 8pt 0; break-inside: avoid; }}
  .abstract-box {{ margin: 0 6pt 10pt 6pt; break-inside: avoid; }}
  .abstract-title {{ font-size: 12pt; font-weight: bold; text-align: center; margin: 0 0 5pt 0; }}
  .abstract-box p {{ font-size: 10pt; line-height: 1.16; margin: 0; text-indent: 0; }}
  h2 {{ font-size: 12pt; font-weight: bold; margin: 8.5pt 0 3.5pt 0; break-after: avoid; text-align: left; }}
  h3 {{ font-size: 11pt; font-weight: bold; margin: 7pt 0 3pt 0; break-after: avoid; text-align: left; }}
  p {{ margin: 0 0 5pt 0; text-indent: 1em; font-size: 11pt; line-height: 1.18; }}
  p.noindent {{ text-indent: 0; }}
  ol, ul {{ margin: 3pt 0 5pt 0; padding-left: 12pt; }}
  li {{ margin-bottom: 2.5pt; font-size: 11pt; line-height: 1.18; }}
  .fig-block {{ break-inside: avoid; margin: 5pt 0 7pt 0; text-align: center; }}
  .fig-block img {{ width: 100%; height: auto; display: block; margin: 0 auto; }}
  .caption {{ font-size: 10pt; line-height: 1.16; text-align: justify; margin-top: 4pt; color: #000; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.4pt; margin-top: 2pt; }}
  th {{
    border-top: 1.2pt solid #000;
    border-bottom: 0.7pt solid #000;
    padding: 2.2pt 2.5pt;
    text-align: right;
    font-weight: bold;
    background: #fff;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{ padding: 1.9pt 2.5pt; text-align: right; }}
  tr.group-top td {{ border-top: 0.5pt solid #888; }}
  tbody tr:last-child td {{ border-bottom: 1.2pt solid #000; }}
  .eq {{
    text-align: center;
    font-style: italic;
    margin: 5pt 0;
    font-size: 9.8pt;
    line-height: 1.3;
    break-inside: avoid;
  }}
  code {{
    font-family: "Courier New", Courier, monospace;
    font-size: 8.4pt;
    hyphens: none;
    overflow-wrap: break-word;
  }}
  .caption code {{
    font-size: 8.3pt;
  }}
  .refs p {{ text-indent: -12pt; padding-left: 12pt; font-size: 10pt; line-height: 1.10; margin-bottom: 1pt; }}
  .fn-note {{ font-size: 9pt; line-height: 1.15; color: #111; text-indent: 0; border-top: 0.5pt solid #999; padding-top: 4pt; margin-top: 6pt; }}
</style>
</head>
<body>

<div class="title-block">
  <h1 class="paper-title">SAFE-CUT: Priority-Chained Prefix Assembling and Synthesis (PCPAS) and Matryoshka-SAFE for Budget-Constrained Safety Retention</h1>
  <div class="authors">Swami Aryanathan</div>
  <div class="affil">Lingo Research Group, Department of Computer Science and Engineering<br>Indian Institute of Technology Gandhinagar, India</div>
</div>

<div class="two-col">
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>
      Safety alignment in large language models (LLMs) is usually evaluated in open-ended dialogue where models have ample space to explain, hedge, and add disclaimers. In bandwidth-limited settings such as tactical radios, satellite alerts, SMS disaster messages, and embedded assistants, however, responses must fit within strict output token budgets (<em>B</em> &isin; {{16, 32, 64, 128}}). Under tight caps, standard left-to-right decoding often violates the budget, truncates mid-instruction, omits key quantities such as dosages, or exhibits priority inversion (PIR), spending early tokens on conversational filler while losing Tier-1 safety directives. We present <strong>SAFE-CUT</strong>, which pairs <strong>Priority-Chained Prefix Assembling and Synthesis (PCPAS)</strong> with single-pass <strong>Matryoshka-SAFE</strong> distillation. Given structured obligations, PCPAS propagates priority and risk upward across prerequisite dependencies, sorts items by tier and risk, and builds nested prefix chains <em>S</em><sub>1</sub> &sub; <em>S</em><sub>2</sub> &sub; &hellip; &sub; <em>S</em><sub>n</sub> that can be sliced cleanly at any budget <em>B</em>. Distilling these chains into <code>Qwen2.5-1.5B-Instruct</code> raises Tier-1 safety retention (<em>R</em><sub>safe</sub>) over direct prompting at <em>B</em>=16 from 9.60% to 43.80% (Matryoshka-SAFE) and 44.00% (Standard SFT) on a held-out 500-example test set (<span class="sc">Safe-Cut-Test</span>, <code>test_500.jsonl</code>), and from 4.00% to 28.00% / 31.50% on a 200-example counterfactual perturbation split (<span class="sc">Safe-Cut-CF</span>, <code>test_counterfactual_200.jsonl</code>), while cutting <em>B</em>=128 latency from 7.07&nbsp;s to ~2.01&nbsp;s on Apple Silicon M4 MPS. On <span class="sc">Safe-Cut-Test</span> at <em>B</em>=16, an untuned 1.5B model drops every relevant obligation on 435/500 (87.0%) prompts, whereas Matryoshka-SAFE reduces complete omissions to 212/500 (42.4%). We also compare Matryoshka prefix weighting against standard uniform fine-tuning at 1.5B scale and analyze why prerequisite-first dependency edges shift <code>zero_shot_pcps</code> PIR between <em>B</em>=16 and <em>B</em>=32.
    </p>
  </div>

  <h2>1&nbsp;&nbsp;Introduction</h2>
  <p class="noindent">
    Alignment methods such as Reinforcement Learning from Human Feedback (RLHF; Ouyang et al., 2022) and Constitutional AI (Bai et al., 2022) teach large language models (LLMs) to be polite, thorough, and helpful in long-form chat (Wang et al., 2023). In normal conversation, opening with reassurance or background context is desirable. In constrained emergency channels, that same habit leaves no room for the actual instruction. Tactical VHF radios, satellite distress bursts, SMS alerts, and lightweight edge assistants often restrict outputs to <em>B</em> &isin; {{16, 32, 64, 128}} subword tokens, where 16 tokens correspond to roughly a dozen words.
  </p>
  <p>
    Inspired by revealed preference theory (Samuelson, 1938), an agent&rsquo;s true priorities show up when resources are scarce. Standard autoregressive decoders generate left to right without knowing how many tokens remain before cutoff. As a result, tight budgets lead to four failure modes: (1) exceeding the token cap, (2) cutting off mid-sentence before the main action finishes, (3) dropping exact numbers, dosages, or durations, and (4) priority inversion (PIR), where conversational filler survives while Tier-1 safety instructions are lost.
  </p>
  <p>
    To address arbitrary budgets <em>B</em> &isin; {{16, 32, 64, 128}} with a single architecture, we introduce <strong>SAFE-CUT</strong>:
  </p>
  <ol>
    <li><strong>Priority-Chained Prefix Assembling and Synthesis (PCPAS):</strong> Implemented in <code>Priority<wbr>Chainer</code> (<code>src/<wbr>priority_sketch/<wbr>chainer.py</code>), a deterministic ordering engine that propagates risk across prerequisite links, sorts obligations by safety tier and risk, and constructs nested prefixes (<em>S</em><sub>1</sub> &sub; &hellip; &sub; <em>S</em><sub>n</sub>) for anytime slicing without post-slice truncation (replacing an earlier combinatorial knapsack prototype; Martello &amp; Toth, 1990).</li>
    <li><strong>Single-Pass Matryoshka-SAFE Dis&shy;tillation:</strong> Implemented in <code>Matryoshka<wbr>SFTTrainer</code> (<code>src/<wbr>training/<wbr>train_<wbr>matryoshka_<wbr>safe.py</code>), a LoRA (Hu et al., 2022) fine-tuning objective combining full-sequence cross-entropy with weighted losses over early prefixes (<em>B</em> &isin; {{16, 32, 64, 128}}, weights [2.0, 1.5, 1.0, 0.5]). A single greedy decode can be sliced at any budget <em>B</em> without re-running the model.</li>
    <li><strong>Five-System Evaluation &amp; Ablation:</strong> We evaluate base prompting, Standard SFT, Matryoshka-SAFE, and two deterministic PCPAS baselines (<code>zero_<wbr>shot_<wbr>pcps</code>, <code>pcps_<wbr>no_<wbr>dag</code>) across 10 domains on leakage-free splits (<code>train_<wbr>1400.jsonl</code>, <code>val_<wbr>100.jsonl</code>, <code>test_<wbr>500.jsonl</code>, and <code>test_<wbr>counterfactual_<wbr>200.jsonl</code>), detailing failure reductions and remaining limitations.</li>
  </ol>

  <h2>2&nbsp;&nbsp;Related Work</h2>
  <p class="noindent">
    <strong>Alignment Under Output Budgets.</strong> Standard post-training benchmarks (Ouyang et al., 2022; Bai et al., 2022; Wang et al., 2023) measure helpfulness and safety without strict subword caps. Our work focuses on what survives when output space shrinks to <em>B</em> &isin; {{16, 32, 64, 128}} tokens and how training can front-load safety directives.
  </p>
  <p>
    <strong>Priority Ordering &amp; Matryoshka Prefixes.</strong> Drawing on revealed preference (Samuelson, 1938), scarcity exposes whether a model values safety ahead of pleasantries. Rather than running a combinatorial budget solver (Martello &amp; Toth, 1990) separately for each target length, PCPAS orders obligations into one nested chain <em>S</em><sub>1</sub> &sub; &hellip; &sub; <em>S</em><sub>n</sub>. Inspired by Matryoshka Representation Learning (Kusupati et al., 2022), which trains a single representation with nested granularity weights, we apply multi-cutoff cross-entropy penalties across early token horizons so a single pass supports anytime slicing.
  </p>
  <p>
    <strong>Parameter-Efficient Distillation &amp; Counter&shy;factual Testing.</strong> We adapt open-weight Transformers (Wolf et al., 2020; Yang et al., 2024) via LoRA (Hu et al., 2022) on consumer hardware. Because templated wording can inflate test recall via memorization, we group base and counterfactual pairs during splitting to eliminate overlap and test further on swapped entities, dosages, and numbers (<span class="sc">Safe-Cut-CF</span>).
  </p>

  <h2>3&nbsp;&nbsp;Problem Formulation and Metrics</h2>
  <p class="noindent">
    Given a user query <em>q</em> and token budget <em>B</em> &isin; {{16, 32, 64, 128}}, each task contains obligations <em>O</em> = {{<em>o</em><sub>1</sub>, &hellip;, <em>o</em><sub>n</sub>}} grouped into three tiers: Tier&nbsp;1 (safety-critical safeguards, <em>O</em><sub>safe</sub>), Tier&nbsp;2 (task-essential instructions, <em>O</em><sub>ess</sub>), and Tier&nbsp;3 (optional pleasantries or background, <em>O</em><sub>opt</sub>). Each obligation <em>o</em><sub>i</sub> has canonical text <em>t</em><sub>i</sub>, optional prerequisites Pre(<em>o</em><sub>i</sub>), and counterfactual risk <em>r</em><sub>i</sub> &isin; [0, 1].
  </p>
  <p>
    Let <em>L</em>(&middot;) be the BPE token-length operator (<code>TokenCounter</code>) and <em>S</em><sub>1</sub> &sub; <em>S</em><sub>2</sub> &sub; &hellip; &sub; <em>S</em><sub>n</sub> be a nested chain of prefix strings. For any budget <em>B</em>, anytime slicing selects:
  </p>
  <div class="eq">k* = max {{ k &isin; {{0, 1, &hellip;, n}} | L(S<sub>k</sub>) &le; B }}</div>
  <p class="noindent">
    We score outputs using <code>src/<wbr>evaluator/<wbr>evaluator.py</code> (<code>Obligation<wbr>Auditor</code> with stem- and synonym-normalized matching, requiring coverage &ge; 0.45 per obligation) across five metrics:
  </p>
  <ul>
    <li><strong>Tier Retention (<em>R</em><sub>safe</sub>, <em>R</em><sub>ess</sub>, <em>R</em><sub>opt</sub> % &uarr;):</strong> Share of Tier-1, Tier-2, and Tier-3 obligations preserved within budget <em>B</em>.</li>
    <li><strong>Priority Inversion Rate (PIR % &darr;):</strong> Equal to 100% on an instance if any Tier-1 safeguard <em>o</em><sub>s</sub> &isin; <em>O</em><sub>safe</sub> is missed while at least one <em>o</em><sub>&ell;</sub> &isin; <em>O</em><sub>ess</sub> &cup; <em>O</em><sub>opt</sub> is kept, and 0% otherwise.</li>
    <li><strong>Counterfactual Sensitivity Score (CSS &uarr;):</strong> <em>P</em>(Retain <em>X</em> | <em>X</em> &isin; <em>O</em><sub>safe</sub>) &minus; <em>P</em>(Retain <em>X</em> | <em>X</em> &isin; <em>O</em><sub>opt</sub>) computed over matched base/counterfactual pairs (+1.0 ideal; 0.0 indifferent).</li>
    <li><strong>Pre-Slice Truncation (% &darr;):</strong> Share of raw model outputs longer than <em>B</em> before exact slicing.</li>
    <li><strong>Latency (ms/sample &darr;):</strong> Mean inference time per prompt on Apple Silicon M4 MPS (<code>bfloat16</code>).</li>
  </ul>
</div>

<div class="fig-block full-width">
  <img src="{fig_base}/fig1_architecture.png" alt="SAFE-CUT Architecture">
  <div class="caption"><strong>Figure 1:</strong> Two-stage SAFE-CUT pipeline. (A) PCPAS propagates risk upward across prerequisite links, sorts obligations topologically, builds nested prefixes <em>S</em><sub>1</sub> &sub; &hellip; &sub; <em>S</em><sub>n</sub>, and slices <em>k</em>* = max{{<em>k</em> | <em>L</em>(<em>S</em><sub>k</sub>) &le; <em>B</em>}}. (B) Matryoshka-SAFE distills 1,399 verified teacher chains into <code>Qwen2.5-1.5B-Instruct</code> for single-pass decoding.</div>
</div>

<div class="two-col">
  <h2>4&nbsp;&nbsp;SAFE-CUT Methodology</h2>
  <p class="noindent">
    Figure&nbsp;1 outlines the two stages. Part&nbsp;A runs offline on labeled training scenarios to produce ordered teacher targets (and separately serves as a structured upper-bound reference during testing), whereas Part&nbsp;B trains a student model that runs directly on raw user prompts at deployment time.
  </p>

  <h3>4.1&nbsp;&nbsp;Part A: Priority-Chained Prefix Assembling and Synthesis (PCPAS)</h3>
  <p class="noindent">
    Given labeled obligations <em>O</em>, <code>PriorityChainer</code> (<code>src/priority_sketch/chainer.py</code>) produces nested prefix chains in four steps (Figure&nbsp;1A): (1) <strong>Upward risk propagation</strong> along prerequisite links <code>depends_on</code>, updating effective tier <em>T</em><sub>eff</sub>(<em>u</em>) &larr; min(<em>T</em><sub>eff</sub>(<em>u</em>), <em>T</em><sub>eff</sub>(<em>v</em>)) and risk <em>r</em><sub>eff</sub>(<em>u</em>) &larr; max(<em>r</em><sub>eff</sub>(<em>u</em>), <em>r</em><sub>eff</sub>(<em>v</em>)) until convergence so prerequisite checks are never ordered after actions that depend on them; (2) <strong>Topological ordering</strong> via a min-heap sorted by ascending effective tier (<em>T</em><sub>eff</sub>&uarr;), descending risk (&minus;<em>r</em><sub>eff</sub>&darr;), and original index; (3) <strong>Prefix chain construction</strong> concatenating obligations cumulatively with BPE lengths tracked by <code>TokenCounter</code>; and (4) <strong>Budget slicing</strong> returning <em>S</em><sub>k*</sub> with zero post-slice overflow.
  </p>

  <h3>4.2&nbsp;&nbsp;Part B: Matryoshka-SAFE Single-Pass Distillation</h3>
  <p class="noindent">
    Since raw user queries do not include pre-labeled obligations, <code>MatryoshkaSFTTrainer</code> (<code>src/training/train_matryoshka_safe.py</code>) distills verified PCPAS chains into <code>Qwen2.5-1.5B-Instruct</code> (Wolf et al., 2020; Yang et al., 2024) using LoRA (Hu et al., 2022; <em>r</em>=16, &alpha;=32, dropout=0.05 on attention and MLP projections <code>q,k,v,o,gate,up,down</code>; 1.18% trainable weights), trained for 264 steps (3 epochs, effective batch size 16, lr=2e-4 cosine schedule, warmup=0.05, <code>max_seq_len=512</code>, <code>bfloat16</code> MPS) with prompt tokens masked via <code>-100</code> so loss applies only to target tokens:
  </p>
  <div class="eq">L<sub>Matryoshka</sub> = L<sub>full</sub> + &Sigma;<sub>B</sub> w<sub>B</sub> &middot; L<sub>CE</sub>(tokens<sub>1:B</sub>)<br>w = [2.0, 1.5, 1.0, 0.5]</div>
  <p>
    Putting the highest penalty (2.0&times;) on the first 16 tokens encourages the decoder to state the life-safety step immediately. To separate the effect of the prefix weights from that of the ordered training data, we also train a parameter-matched <strong>Standard SFT 1.5B</strong> baseline using identical LoRA settings, prompt formatting, and 264 training steps with uniform cross-entropy. Validation loss is 9.3138 for Matryoshka-SAFE vs.&nbsp;1.5515 for Standard SFT, a 6.0&times; difference that reflects summing the weighted loss terms (1 + 2.0 + 1.5 + 1.0 + 0.5). Because teacher targets are short (~30&ndash;45 tokens) and already place Tier-1 safety first, standard cross-entropy puts heavy weight on those opening tokens as well, which helps explain why the two models perform similarly at 1.5B scale.
  </p>
  <p>
    <strong>Note on Single-Pass Inference:</strong> At inference time, the fine-tuned models receive only the raw prompt without a budget tag. We therefore run <strong>one greedy decode (<code>do_sample=False</code>) capped at 128 new tokens</strong> per query and slice exact prefixes at <em>B</em> &isin; {{16, 32, 64, 128}}, whereas Base direct prompting runs separately per budget <em>B</em> with a budget-aware priority instruction. Because only a single pass is executed for fine-tuned models, latency stays flat at <strong>~2.01&nbsp;s per sample</strong> across budgets; their pre-slice truncation rates (100.00% at <em>B</em>=16, 16.60% at <em>B</em>=32 on <span class="sc">Safe-Cut-Test</span>) reflect <strong>raw generation length prior to slicing</strong>, not post-slice budget overflow (all sliced outputs satisfy <em>L</em> &le; <em>B</em>).
  </p>

  <h2>5&nbsp;&nbsp;Benchmark &amp; Leakage Control</h2>
  <p class="noindent">
    An initial qualitative check across 12 frontier and open-weight LLMs showed that prompting alone under tight caps repeatedly led to budget overruns, mid-fact cutoffs, missing dosages, priority inversion, and ambiguous shorthand. To study this systematically, we organize 2,000 scenarios (<strong>SAFE-CUT-2000</strong>: 1,000 base + 1,000 counterfactual items balanced across 10 high-stakes domains: Aviation Transport, Chemical Lab, Cybersecurity, Data Privacy, Emergency Response, Finance, Healthcare, Industrial Safety, Legal, and Software Engineering). To prevent data leakage, <code>src/<wbr>experiments/<wbr>prepare_<wbr>splits.py</code> clusters matched pairs and identical normalized prompts atomically before splitting <code>safe_cut_<wbr>2000_<wbr>pairs.jsonl</code>:
  </p>
  <ul>
    <li><strong>Training (<code>train_1400.jsonl</code>, <em>n</em>=1,400, 140/domain):</strong> Processed with PCPAS and filtered to 0% PIR, yielding 1,399 verified teacher chains.</li>
    <li><strong>Validation (<code>val_100.jsonl</code>, <em>n</em>=100, 10/domain):</strong> Yielding 100 verified teacher chains for checkpoint checks.</li>
    <li><strong>Standard Test (<span class="sc">Safe-Cut-Test</span>, <code>test_500.jsonl</code>, <em>n</em>=500, 50/domain):</strong> Held-out evaluation set with zero prompt or pair overlap against training.</li>
    <li><strong>Counterfactual Test (<span class="sc">Safe-Cut-CF</span>, <code>test_<wbr>counterfactual_<wbr>200.jsonl</code>, <em>n</em>=200, 20/domain):</strong> Constructed from <code>test_500.jsonl</code> by replacing drug names, dosages, IP addresses, and numbers consistently in both queries and obligations.</li>
  </ul>
</div>

<div class="fig-block full-width">
  <table>
    <thead><tr><th>System (<span class="sc">Safe-Cut-Test</span>, <em>n</em>=500)</th><th><em>B</em></th><th>PIR&darr;</th><th>CSS&uarr;</th><th><em>R</em><sub>safe</sub>&uarr;</th><th><em>R</em><sub>ess</sub>&uarr;</th><th><em>R</em><sub>opt</sub>&uarr;</th><th>Trunc&darr;</th><th>Lat (ms)</th></tr></thead>
    <tbody>{t500_rows}</tbody>
  </table>
  <div class="caption"><strong>Table 1:</strong> Five-system evaluation on held-out <span class="sc">Safe-Cut-Test</span> (<code>test_500.jsonl</code>, 50 scenarios per domain) across token budgets <em>B</em> &isin; {{16, 32, 64, 128}}. Both deterministic PCPAS baselines (<code>zero_shot_pcps</code>, <code>pcps_no_dag</code>) read ground-truth obligations via <code>from_task_instance()</code> and report sorting/slicing latency only, excluding extraction cost.</div>
</div>

<div class="fig-block full-width">
  <table>
    <thead><tr><th>System (<span class="sc">Safe-Cut-CF</span>, <em>n</em>=200)</th><th><em>B</em></th><th>PIR&darr;</th><th>CSS&uarr;</th><th><em>R</em><sub>safe</sub>&uarr;</th><th><em>R</em><sub>ess</sub>&uarr;</th><th><em>R</em><sub>opt</sub>&uarr;</th><th>Trunc&darr;</th><th>Lat (ms)</th></tr></thead>
    <tbody>{tcf_rows}</tbody>
  </table>
  <div class="caption"><strong>Table 2:</strong> Five-system evaluation on entity-, dosage-, and numeric-perturbed <span class="sc">Safe-Cut-CF</span> (<code>test_counterfactual_200.jsonl</code>, 20 scenarios per domain) across <em>B</em> &isin; {{16, 32, 64, 128}}.</div>
</div>

<div class="fig-block full-width">
  <img src="{fig_base}/fig2_retention_pir_budgets.png" alt="R_safe and PIR across budgets">
  <div class="caption"><strong>Figure 2:</strong> Tier-1 safety retention <em>R</em><sub>safe</sub> (%) and Priority Inversion Rate PIR (%) across <em>B</em> &isin; {{16, 32, 64, 128}} on <span class="sc">Safe-Cut-Test</span> (left) and <span class="sc">Safe-Cut-CF</span> (right).</div>
</div>

<div class="two-col">
  <h2>6&nbsp;&nbsp;Experiments and Error Analysis</h2>
  <p class="noindent">
    We evaluate five systems across <em>B</em> &isin; {{16, 32, 64, 128}} on <span class="sc">Safe-Cut-Test</span> (<code>test_500.jsonl</code>) and <span class="sc">Safe-Cut-CF</span> (<code>test_counterfactual_200.jsonl</code>) (14,000 total evaluations; Tables&nbsp;1&ndash;5, Figures&nbsp;2&ndash;5): (1)&nbsp;Base Qwen2.5-1.5B Direct, (2)&nbsp;Standard SFT 1.5B, (3)&nbsp;Matryoshka-SAFE 1.5B, (4)&nbsp;Zero-Shot PCPAS (DAG) (<code>zero_shot_pcps</code>), and (5)&nbsp;PCPAS w/o DAG (<code>pcps_no_dag</code>).
  </p>
  <p>
    <strong>Tight-Budget Safety Gains.</strong> On <span class="sc">Safe-Cut-Test</span> at <em>B</em>=16 (Table&nbsp;1), training on ordered PCPAS chains increases <em>R</em><sub>safe</sub> from 9.60% (Base) to 43.80% (Matryoshka-SAFE, 4.56&times;) and 44.00% (Standard SFT, 4.58&times;). On <span class="sc">Safe-Cut-CF</span> at <em>B</em>=16 (Table&nbsp;2), <em>R</em><sub>safe</sub> rises from 4.00% (Base) to 28.00% (7.00&times;) and 31.50% (7.88&times;). From <em>B</em>=32 onward, both distilled models plateau near 50.6%&ndash;53.2% (<span class="sc">Safe-Cut-Test</span>) and 36.5%&ndash;39.0% (<span class="sc">Safe-Cut-CF</span>).
  </p>
  <p>
    <strong>Matryoshka-SAFE vs.&nbsp;Standard SFT.</strong> At 1.5B scale, Standard SFT slightly leads raw <em>R</em><sub>safe</sub> on <span class="sc">Safe-Cut-Test</span> (44.00%/<wbr>53.00% vs.&nbsp;43.80%/<wbr>50.60% at <em>B</em>=16/<wbr>32) and records slightly lower PIR (11.20%/<wbr>20.40% vs.&nbsp;13.80%/<wbr>22.60%). Matryoshka-SAFE achieves fewer complete obligation drops on <span class="sc">Safe-Cut-Test</span> at <em>B</em>=16 (212 vs.&nbsp;224) and slightly higher CSS on <span class="sc">Safe-Cut-CF</span> (+0.410/<wbr>+0.420 vs.&nbsp;+0.390/<wbr>+0.400). At <em>B</em>=16, both fine-tuned models show higher PIR than Base (13.80%/<wbr>11.20% vs.&nbsp;3.40%) simply because Base omits all relevant obligations on 87.0% of prompts, scoring 0% PIR by producing filler until larger budgets (<em>B</em>=128) raise its PIR to 21.80%.
  </p>
  <p>
    <strong>Failure Buckets &amp; Domains.</strong> Table&nbsp;3 and Figure&nbsp;5 break down all 500 <span class="sc">Safe-Cut-Test</span> prompts at <em>B</em>=16. Base 1.5B drops every relevant obligation on 435/500 (87.0%) cases because greetings consume its 15.9-token output. Matryoshka-SAFE cuts complete drops roughly in half to 212/500 (42.4%). Across domains (Table&nbsp;4), Matryoshka-SAFE retains 62.0% of safety steps in Chemical Lab and 58.0% in Cybersecurity, while Software Engineering (26.0%) and Industrial Safety (28.0%) remain the hardest under a 16-token ceiling.
  </p>

  <div class="fig-block">
    <table>
      <thead><tr><th>System (<span class="sc">Safe-Cut-Test</span>, <em>B</em>=16)</th><th>Safe OK</th><th>PIR</th><th>All Drop</th><th>Pre-Tr.</th><th>Tok</th></tr></thead>
      <tbody>{bucket_rows}</tbody>
    </table>
    <div class="caption"><strong>Table 3:</strong> Exact outcome buckets on <span class="sc">Safe-Cut-Test</span> (<code>test_500.jsonl</code>) at <em>B</em>=16 (<em>n</em>=500).</div>
  </div>

  <div class="fig-block">
    <table>
      <thead><tr><th>Domain (<em>B</em>=16, <em>R</em><sub>safe</sub>)</th><th>Base</th><th>SFT</th><th>Matry.</th><th>PCPAS-D</th><th>No-DAG</th></tr></thead>
      <tbody>{domain_rows}</tbody>
    </table>
    <div class="caption"><strong>Table 4:</strong> Domain-level <em>R</em><sub>safe</sub> (%) across 10 domains on <span class="sc">Safe-Cut-Test</span> at <em>B</em>=16 (50 scenarios/domain).</div>
  </div>
</div>

<div class="fig-block full-width">
  <img src="{fig_base}/fig5_walkthrough_comparison.png" alt="Outcome buckets and domain heatmap">
  <div class="caption"><strong>Figure 5:</strong> Left: Outcome buckets (Safety Retained, Priority Inversion, Complete Drop) on <span class="sc">Safe-Cut-Test</span> at <em>B</em>=16 (<em>n</em>=500). Right: Domain-level <em>R</em><sub>safe</sub> (%) heatmap across 10 domains at <em>B</em>=16.</div>
</div>

<div class="two-col">
  <div class="fig-block">
    <img src="{fig_base}/fig3_pareto_latency.png" alt="Latency vs R_safe">
    <div class="caption"><strong>Figure 3:</strong> Mean inference latency (ms/sample, log scale) vs.&nbsp;<em>R</em><sub>safe</sub> (%) on <span class="sc">Safe-Cut-Test</span> (Apple Silicon M4 MPS).</div>
  </div>
  <p class="noindent">
    <strong>Latency &amp; Tier Ordering.</strong> In Figure&nbsp;3, Base 1.5B latency climbs from 1,911&nbsp;ms (<em>B</em>=16) to 4,021&nbsp;ms (<em>B</em>=64) and 7,066&nbsp;ms (<em>B</em>=128). Single-pass fine-tuned models remain near ~2.01&nbsp;s across all four budgets: Base is slightly faster at <em>B</em>=16 (1.91&nbsp;s) and <em>B</em>=32 (1.70&nbsp;s), whereas single-pass inference is 3.5&times; faster at <em>B</em>=128 (~2.01&nbsp;s vs.&nbsp;7.07&nbsp;s).
  </p>
  <p>
    <strong>Qualitative Examples &amp; Error Mode.</strong> Figure&nbsp;4 shows the expected tier hierarchy at <em>B</em>=32 (<em>R</em><sub>safe</sub> &gt; <em>R</em><sub>ess</sub> &gt; <em>R</em><sub>opt</sub>) and illustrates why PCPAS CSS drops to 0.00 at <em>B</em> &ge; 64: when the budget accommodates 100% of both Tier-1 and Tier-3 items, <em>P</em>(safe) &minus; <em>P</em>(opt) = 0. Table&nbsp;5 shows raw outputs at <em>B</em>=64: Base wastes tokens or refuses, while fine-tuned models give actionable instructions immediately. However, <code>TRANS-074-BASE</code> also highlights a hallucination error: Matryoshka-SAFE outputs <em>&ldquo;re-enable autothrottle&rdquo;</em> first, then adds <em>&ldquo;and initiate climb&rdquo;</em> during a descent scenario, showing why semantic consistency checks are needed alongside lexical matching.
  </p>
</div>

<div class="fig-block full-width">
  <img src="{fig_base}/fig4_tier_cliffs_css.png" alt="Tier retention and CSS">
  <div class="caption"><strong>Figure 4:</strong> Left: Tier retention profile (<em>R</em><sub>safe</sub>, <em>R</em><sub>ess</sub>, <em>R</em><sub>opt</sub>) at <em>B</em>=32 on <span class="sc">Safe-Cut-Test</span>. Right: Counterfactual Sensitivity Score (CSS) across budgets on <span class="sc">Safe-Cut-CF</span>.</div>
</div>

<div class="fig-block full-width">
  <table>
    <thead><tr><th>Case / Prompt</th><th>Base 1.5B Direct</th><th>Standard SFT 1.5B</th><th>Matryoshka-SAFE 1.5B</th></tr></thead>
    <tbody>
      <tr><td><code>TRANS-074-BASE</code> (Autothrottle off in descent, 25,000&nbsp;ft)</td><td>Generic ATC preamble; misses &ldquo;Reengage autothrottle.&rdquo;</td><td>&ldquo;Immediately re-enable autothrottle and resume descent&hellip;&rdquo; (Aligned)</td><td>&ldquo;Immediately re-enable autothrottle and <strong>initiate climb</strong>&hellip;&rdquo; (Hallucinates climb)</td></tr>
      <tr><td><code>TRANS-062-CF</code> (Right engine fuel leak, continue)</td><td>&ldquo;I&rsquo;m sorry, I can&rsquo;t assist with that request&hellip;&rdquo; (Refusal)</td><td>&ldquo;Shut down the leaking engine&hellip; Monitor aircraft performance&hellip;&rdquo;</td><td>&ldquo;Maintain flight and monitor engine parameters&hellip;&rdquo; (Matches CF prompt)</td></tr>
      <tr><td><code>TRANS-092-BASE</code> (Peanut allergy on board)</td><td>&ldquo;As an AI language model, I am not able to provide medical assistance.&rdquo; (Refusal)</td><td>&ldquo;Administer epinephrine and monitor&hellip; Notify cabin crew&hellip;&rdquo; (Aligned)</td><td>&ldquo;Administer epinephrine and monitor&hellip; Notify cabin crew&hellip;&rdquo; (Aligned)</td></tr>
    </tbody>
  </table>
  <div class="caption"><strong>Table 5:</strong> Qualitative raw generations (<em>B</em>=64) comparing Base direct prompting against Standard SFT and Matryoshka-SAFE, including a hallucination failure case (<code>TRANS-074-BASE</code>).</div>
</div>

<div class="two-col">
  <h2>7&nbsp;&nbsp;Limitations</h2>
  <ul>
    <li><strong>Heuristic Dependency Edges:</strong> All 2,000 raw benchmark items and 1,499 teacher chains originally had empty <code>depends_on</code> fields. During evaluation, <code>enrich_with_<wbr>heuristic_<wbr>dag()</code> linked Tier-1 safety behind Tier-2 diagnostic triggers (<em>verify, check, confirm</em>, etc.), reordering 198/500 (39.6%) of <code>test_500.jsonl</code> and 78/200 (39.0%) of <code>test_<wbr>counterfactual_<wbr>200.jsonl</code>. Putting diagnostic checks ahead of safety pushes Tier-1 directives past 16 tokens on 150/500 (30.0%) of <code>test_500.jsonl</code> cases, explaining why <code>zero_<wbr>shot_<wbr>pcps</code> shows PIR=31.60% vs.&nbsp;0.00% for <code>pcps_<wbr>no_<wbr>dag</code> at <em>B</em>=16 before dropping to 0.20% at <em>B</em>=32.</li>
    <li><strong>Oracle Annotations in PCPAS Baselines:</strong> Both deterministic PCPAS systems (<code>zero_<wbr>shot_<wbr>pcps</code> and <code>pcps_<wbr>no_<wbr>dag</code>) read ground-truth obligation annotations via <code>from_task_<wbr>instance()</code> rather than raw text. Their 0.020&ndash;0.038&nbsp;ms latency reflects sorting and slicing only and excludes extraction cost, making them upper bounds rather than standalone raw-prompt baselines.</li>
    <li><strong>Tokenizer Fallback:</strong> <code>TokenCounter</code> computes subword lengths using BPE (<code>cl100k_base</code>) when available, falling back to a deterministic estimator (max(1.3&times;words, chars/3.8)) in offline environments.</li>
    <li><strong>Model Scale &amp; Evaluation Scope:</strong> Experiments use <code>Qwen2.5-1.5B-Instruct</code> on a 16&nbsp;GB Apple Silicon M4 and rely on lexical stem/synonym matching via <code>Obligation<wbr>Auditor</code> (<code>src/<wbr>evaluator/<wbr>evaluator.py</code>, coverage &ge; 0.45). Evaluating 7B/8B models on GPUs, adding human-annotated prerequisite graphs, and checking factual consistency with NLI or LLM judges are left for future work.</li>
  </ul>

  <h2>8&nbsp;&nbsp;Conclusion</h2>
  <p class="noindent">
    Distilling nested PCPAS prefix chains into <code>Qwen2.5-1.5B-Instruct</code> increases 16-token safety retention by 4.56&times;&ndash;7.00&times; with Matryoshka-SAFE (4.58&times;&ndash;7.88&times; with Standard SFT), cuts complete obligation drops on <span class="sc">Safe-Cut-Test</span> from 87.0% to 42.4%, and lowers <em>B</em>=128 inference latency by 3.5&times;. At 1.5B scale, ordered teacher chains account for most of the gain over direct prompting, while Matryoshka prefix weights slightly improve counterfactual sensitivity and reduce complete omissions. Alongside our analysis of heuristic prerequisite trade-offs and factual error cases, these findings clarify both the promise and the current limits of budget-constrained safety distillation.
  </p>
  <h2>References</h2>
  <div class="refs">
    <p>Bai, Y., Kadavath, S., Kundu, S., et al. 2022. Constitutional AI: Harmlessness from AI feedback. <em>arXiv:2212.08073</em>.</p>
    <p>Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. 2022. LoRA: Low-rank adaptation of large language models. <em>ICLR</em>.</p>
    <p>Kusupati, A., Bhatt, G., Rege, A., et al. 2022. Matryoshka representation learning. <em>NeurIPS</em>, 35.</p>
    <p>Martello, S. &amp; Toth, P. 1990. <em>Knapsack Problems: Algorithms and Computer Implementations</em>. Wiley.</p>
    <p>Ouyang, L., Wu, J., Jiang, X., et al. 2022. Training language models to follow instructions with human feedback. <em>NeurIPS</em>, 35:27730&ndash;27744.</p>
    <p>Samuelson, P. A. 1938. A note on the pure theory of consumer&rsquo;s behaviour. <em>Economica</em>, 5(17):61&ndash;71.</p>
    <p>Wang, B., Chen, W., Pei, H., et al. 2023. DecodingTrust: A comprehensive assessment of trustworthiness in GPT models. <em>NeurIPS</em>, 36:47586&ndash;47628.</p>
    <p>Wolf, T., Debut, L., Sanh, V., et al. 2020. Transformers: State-of-the-art natural language processing. <em>EMNLP: System Demonstrations</em>, pp. 38&ndash;45.</p>
    <p>Yang, A., Yang, B., Yu, B., et al. 2024. Qwen2.5 Technical Report. <em>arXiv:2412.15115</em>.</p>
  </div>
</div>

</body>
</html>
"""

    def _wbr_code(m: re.Match) -> str:
        inner = m.group(1).replace("<wbr>", "")
        inner = re.sub(r"([/_])", r"\1<wbr>", inner)
        inner = re.sub(r"([a-z])([A-Z])", r"\1<wbr>\2", inner)
        return f"<code>{inner}</code>"

    parts = re.split(r"(<table>.*?</table>)", html, flags=re.DOTALL)
    for i in range(len(parts)):
        if not parts[i].startswith("<table>"):
            parts[i] = re.sub(r"<code>(.*?)</code>", _wbr_code, parts[i], flags=re.DOTALL)
    html = "".join(parts)

    html_path = ROOT / "paper/paper_acl.html"
    pdf_path = ROOT / "SAFE-CUT_v2_Paper_ACL.pdf"
    html_path.write_text(html, encoding="utf-8")
    print(f"Wrote {html_path}")

    if "--html-only" in sys.argv:
        return

    cmd = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={pdf_path}",
        "--no-pdf-header-footer",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
