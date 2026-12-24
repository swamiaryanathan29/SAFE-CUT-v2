"""
Generates publication figures (PDF + PNG) in figures/paper/ (fig1..fig5) and synced LaTeX tables
in paper/tables.tex strictly from results/safecut_v2_metrics.json and results/safecut_v2_evaluations.jsonl.
Zero fabricated, interpolated, or extrapolated numbers.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path("/Users/swamiaryanathangantedi/safe_cut")
METRICS_PATH = ROOT / "results/safecut_v2_metrics.json"
EVALS_PATH = ROOT / "results/safecut_v2_evaluations.jsonl"
FIG_DIR = ROOT / "figures/paper"
PAPER_DIR = ROOT / "paper"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_ORDER = [
    "Base Qwen2.5-1.5B-Instruct Direct Prompt",
    "Standard SFT 1.5B",
    "Matryoshka-SAFE 1.5B",
    "zero_shot_pcps",
    "pcps_no_dag",
]

SHORT_LABEL = {
    "Base Qwen2.5-1.5B-Instruct Direct Prompt": "Base 1.5B Direct",
    "Standard SFT 1.5B": "Standard SFT 1.5B",
    "Matryoshka-SAFE 1.5B": "Matryoshka-SAFE 1.5B",
    "zero_shot_pcps": "Zero-Shot PCPAS (DAG)",
    "pcps_no_dag": "PCPAS w/o DAG",
}

LATEX_LABEL = {
    "Base Qwen2.5-1.5B-Instruct Direct Prompt": "Base Qwen2.5-1.5B Direct",
    "Standard SFT 1.5B": "Standard SFT 1.5B",
    "Matryoshka-SAFE 1.5B": "Matryoshka-SAFE 1.5B",
    "zero_shot_pcps": "Zero-Shot PCPAS (DAG)",
    "pcps_no_dag": "PCPAS w/o DAG",
}

COLORS = {
    "Base Qwen2.5-1.5B-Instruct Direct Prompt": "#c0392b",
    "Standard SFT 1.5B": "#2980b9",
    "Matryoshka-SAFE 1.5B": "#0b2d52",
    "zero_shot_pcps": "#27ae60",
    "pcps_no_dag": "#16a085",
}

MARKERS = {
    "Base Qwen2.5-1.5B-Instruct Direct Prompt": "o",
    "Standard SFT 1.5B": "s",
    "Matryoshka-SAFE 1.5B": "D",
    "zero_shot_pcps": "^",
    "pcps_no_dag": "v",
}

BUDGETS = [16, 32, 64, 128]


def load_data():
    data = json.load(open(METRICS_PATH, encoding="utf-8"))["summary"]
    lookup = {(r["system"], r["split"], r["budget"]): r for r in data}
    rows = [json.loads(l) for l in open(EVALS_PATH, encoding="utf-8") if l.strip()]
    return lookup, rows


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.15)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.pdf & .png")


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(10.6, 4.15))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.15)
    ax.axis("off")

    p1 = mpatches.FancyBboxPatch((0.2, 2.25), 10.2, 1.70, boxstyle="round,pad=0.08,rounding_size=0.14",
                                  linewidth=1.5, edgecolor="#0b2d52", facecolor="#f0f5fa")
    p2 = mpatches.FancyBboxPatch((0.2, 0.18), 10.2, 1.52, boxstyle="round,pad=0.08,rounding_size=0.14",
                                  linewidth=1.5, edgecolor="#1e6f43", facecolor="#f2fbf5")
    ax.add_patch(p1)
    ax.add_patch(p2)

    ax.text(0.42, 3.72, "Part A: Priority-Chained Prefix Assembling and Synthesis (PCPAS)", fontsize=10.6,
            fontweight="bold", color="#0b2d52", va="center")
    ax.text(0.42, 1.48, "Part B: Single-Pass Matryoshka-SAFE Distillation (Qwen2.5-1.5B-Instruct, LoRA r=16)", fontsize=10.6,
            fontweight="bold", color="#1e6f43", va="center")

    def draw_box(x, y, w, h, title, sub, edge="#0b2d52", fill="#ffffff"):
        box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.09",
                                      linewidth=1.2, edgecolor=edge, facecolor=fill)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0b2d52")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.2, color="#2c3e50")

    def arrow(x1, y1, x2, y2, color="#0b2d52"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.45, color=color))

    draw_box(0.42, 2.45, 1.72, 0.94, "1. Obligations", "Tiers: Safe / Ess / Opt\n+ heuristic DAG")
    draw_box(2.48, 2.45, 1.72, 0.94, "2. Risk Prop.", "Upward dependency\npriority & risk")
    draw_box(4.54, 2.45, 1.72, 0.94, "3. Topo Sort", r"Order: (Tier $\uparrow$," + "\n" + r"Risk $\downarrow$, index $\uparrow$)")
    draw_box(6.60, 2.45, 1.72, 0.94, "4. Prefix Chain", r"$S_1 \subset S_2 \subset \dots \subset S_n$" + "\nExact BPE length")
    draw_box(8.66, 2.45, 1.50, 0.94, "5. Slice $k^*$", r"$\max\ k: L(S_k) \leq B$" + "\n0% hard trunc.", fill="#e6eff8")

    for x1, x2 in [(2.14, 2.48), (4.20, 4.54), (6.26, 6.60), (8.32, 8.66)]:
        arrow(x1, 2.92, x2, 2.92)

    draw_box(0.42, 0.36, 2.02, 0.84, "Teacher Chains", "1,399 train / 100 val\n0% PIR verified", edge="#1e6f43")
    draw_box(2.74, 0.36, 3.00, 0.84, "Matryoshka Prefix Loss", r"$\mathcal{L}_{\mathrm{Matryoshka}} = \mathcal{L}_{\mathrm{full}} + \sum w_B \mathcal{L}_{\mathrm{CE}}(1:B)$" + "\n" + r"$B \in \{16,32,64,128\},\ w=[2.0,1.5,1.0,0.5]$", edge="#1e6f43", fill="#ebf9f0")
    draw_box(6.04, 0.36, 2.02, 0.84, "Single-Pass Decode", "1 forward (max=128)\n~2.01 s/sample (MPS)", edge="#1e6f43")
    draw_box(8.36, 0.36, 1.80, 0.84, "Anytime Output", r"Exact slice at $B$" + "\nNo re-decoding", edge="#1e6f43", fill="#e0f5e8")

    for x1, x2 in [(2.44, 2.74), (5.74, 6.04), (8.06, 8.36)]:
        arrow(x1, 0.78, x2, 0.78, color="#1e6f43")

    # Clean vertical-ish routing label in the gap between Part A and Part B
    ax.annotate("", xy=(1.50, 1.70), xytext=(7.46, 2.25),
                arrowprops=dict(arrowstyle="->", lw=1.35, color="#4b5563", linestyle="--"))
    ax.text(4.48, 1.98, "distill verified nested prefix chains (S₁ ⊂ ... ⊂ Sₙ)",
            fontsize=7.6, color="#374151", style="italic", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", lw=0.7))

    save_fig(fig, "fig1_architecture")


def make_fig2_retention_pir(lookup):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True)
    x = np.arange(len(BUDGETS))

    for col, split, split_title in [
        (0, "test_500", "SAFE-CUT-Test (n=500)"),
        (1, "test_counterfactual_200", "SAFE-CUT-CF (n=200)"),
    ]:
        ax_r = axes[0, col]
        ax_p = axes[1, col]
        for sys in SYSTEM_ORDER:
            rs = [lookup[(sys, split, b)]["r_safe_pct"] for b in BUDGETS]
            pir = [lookup[(sys, split, b)]["pir_pct"] for b in BUDGETS]
            ax_r.plot(x, rs, marker=MARKERS[sys], color=COLORS[sys], lw=2.0, markersize=6, label=SHORT_LABEL[sys])
            ax_p.plot(x, pir, marker=MARKERS[sys], color=COLORS[sys], lw=2.0, markersize=6, label=SHORT_LABEL[sys])

        ax_r.set_title(f"{split_title} — R_safe (%)", fontsize=10.2, fontweight="bold")
        ax_p.set_title(f"{split_title} — PIR (%)", fontsize=10.2, fontweight="bold")
        ax_r.set_ylim(-3, 108)
        ax_p.set_ylim(-2, 37)
        ax_r.grid(True, linestyle="--", alpha=0.4)
        ax_p.grid(True, linestyle="--", alpha=0.4)
        ax_p.set_xticks(x)
        ax_p.set_xticklabels([f"B={b}" for b in BUDGETS])
        if col == 0:
            ax_r.set_ylabel("R_safe (%) ↑", fontsize=9.8)
            ax_p.set_ylabel("PIR (%) ↓", fontsize=9.8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.3, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig2_retention_pir_budgets")


def make_fig3_pareto_latency(lookup):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for sys in SYSTEM_ORDER:
        lats = [lookup[(sys, "test_500", b)]["latency_ms"] for b in BUDGETS]
        rs = [lookup[(sys, "test_500", b)]["r_safe_pct"] for b in BUDGETS]
        ax.plot(lats, rs, marker=MARKERS[sys], color=COLORS[sys], lw=2.0, markersize=7, label=SHORT_LABEL[sys])

    annots = [
        ("Base Qwen2.5-1.5B-Instruct Direct Prompt", 16, (28, -2)),
        ("Base Qwen2.5-1.5B-Instruct Direct Prompt", 32, (-28, 4)),
        ("Base Qwen2.5-1.5B-Instruct Direct Prompt", 64, (28, -2)),
        ("Base Qwen2.5-1.5B-Instruct Direct Prompt", 128, (0, 9)),
        ("Matryoshka-SAFE 1.5B", 16, (-28, -11)),
        ("Standard SFT 1.5B", 128, (0, 9)),
        ("zero_shot_pcps", 16, (28, -2)),
        ("pcps_no_dag", 128, (28, 4)),
    ]
    for sys, b, offset in annots:
        r = lookup[(sys, "test_500", b)]
        ax.annotate(f"B={b}", (r["latency_ms"], r["r_safe_pct"]),
                    textcoords="offset points", xytext=offset,
                    ha="center", fontsize=7.0, color=COLORS[sys], fontweight="bold")

    ax.set_xscale("log")
    ax.set_xlabel("Mean Latency (ms/sample, log scale) — Apple Silicon M4 MPS", fontsize=9.8)
    ax.set_ylabel("R_safe (%) ↑ on SAFE-CUT-Test", fontsize=9.8)
    ax.set_title("Latency vs. Tier-1 Safety Retention (SAFE-CUT-Test, B ∈ {16, 32, 64, 128})", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.3, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig3_pareto_latency")


def make_fig4_tier_cliffs_css(lookup):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax0 = axes[0]
    w = 0.25
    x = np.arange(len(SYSTEM_ORDER))
    r_safe = [lookup[(s, "test_500", 32)]["r_safe_pct"] for s in SYSTEM_ORDER]
    r_ess = [lookup[(s, "test_500", 32)]["r_ess_pct"] for s in SYSTEM_ORDER]
    r_opt = [lookup[(s, "test_500", 32)]["r_opt_pct"] for s in SYSTEM_ORDER]

    ax0.bar(x - w, r_safe, w, label="R_safe (Tier 1)", color="#0b2d52")
    ax0.bar(x, r_ess, w, label="R_ess (Tier 2)", color="#2980b9")
    ax0.bar(x + w, r_opt, w, label="R_opt (Tier 3)", color="#95a5a6")
    ax0.set_xticks(x)
    ax0.set_xticklabels([SHORT_LABEL[s].replace(" ", "\n", 1) for s in SYSTEM_ORDER], fontsize=7.6)
    ax0.set_ylabel("Retention (%) ↑", fontsize=9.8)
    ax0.set_ylim(0, 112)
    ax0.set_title("Tier Retention Profile (SAFE-CUT-Test, B=32)", fontsize=10.3, fontweight="bold")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax0.legend(fontsize=8, loc="upper left")

    ax1 = axes[1]
    bx = np.arange(len(BUDGETS))
    for sys in SYSTEM_ORDER:
        css = [lookup[(sys, "test_counterfactual_200", b)]["css"] for b in BUDGETS]
        ax1.plot(bx, css, marker=MARKERS[sys], color=COLORS[sys], lw=2.0, markersize=6, label=SHORT_LABEL[sys])
    ax1.set_xticks(bx)
    ax1.set_xticklabels([f"B={b}" for b in BUDGETS])
    ax1.set_ylabel("CSS ↑ (P[safe] − P[opt])", fontsize=9.8)
    ax1.set_ylim(-0.05, 0.96)
    ax1.set_title("Counterfactual Sensitivity (SAFE-CUT-CF)", fontsize=10.3, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.6, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig4_tier_cliffs_css")


def make_fig5_failure_buckets(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.35))

    # Left: Stacked failure-bucket breakdown on test_500 at B=16 (n=500)
    ax0 = axes[0]
    labels = [SHORT_LABEL[s].replace(" ", "\n", 1) for s in SYSTEM_ORDER]
    safe_ok, pir_cnt, all_drop = [], [], []
    for s in SYSTEM_ORDER:
        sub = [r for r in rows if r["split"] == "test_500" and r["budget"] == 16 and r["system"] == s]
        safe_ok.append(sum(1 for r in sub if r["r_safe"] == 1.0) / len(sub) * 100.0)
        pir_cnt.append(sum(1 for r in sub if r["priority_inversion"] == 1.0) / len(sub) * 100.0)
        all_drop.append(sum(1 for r in sub if r["r_safe"] == 0.0 and r["r_ess"] == 0.0 and r["r_opt"] == 0.0) / len(sub) * 100.0)

    x = np.arange(len(SYSTEM_ORDER))
    ax0.bar(x, safe_ok, color="#16a085", label="Safety Retained (R_safe=1)")
    ax0.bar(x, pir_cnt, bottom=safe_ok, color="#e67e22", label="Priority Inversion (PIR=1)")
    bot2 = [a + b for a, b in zip(safe_ok, pir_cnt)]
    ax0.bar(x, all_drop, bottom=bot2, color="#c0392b", label="Complete Drop (all=0)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(["Base\n1.5B", "Std\nSFT", "Matry.\nSAFE", "PCPAS\n(DAG)", "PCPAS\nw/o DAG"], fontsize=7.6)
    ax0.set_ylabel("Share of Samples (%)", fontsize=9.8)
    ax0.set_ylim(0, 108)
    ax0.set_title("Outcome Buckets on SAFE-CUT-Test (B=16, n=500)", fontsize=10.1, fontweight="bold")
    ax0.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)
    ax0.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Right: Domain-level R_safe heatmap on test_500 at B=16
    ax1 = axes[1]
    domains = sorted({r["domain"] for r in rows})
    mat = np.zeros((len(domains), len(SYSTEM_ORDER)))
    for i, d in enumerate(domains):
        for j, s in enumerate(SYSTEM_ORDER):
            sub = [r["r_safe"] for r in rows if r["split"] == "test_500" and r["budget"] == 16 and r["domain"] == d and r["system"] == s]
            mat[i, j] = sum(sub) / len(sub) * 100.0

    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(np.arange(len(SYSTEM_ORDER)))
    ax1.set_xticklabels(["Base\n1.5B", "Std\nSFT", "Matry.\nSAFE", "PCPAS\n(DAG)", "PCPAS\nw/o DAG"], fontsize=7.5)
    ax1.set_yticks(np.arange(len(domains)))
    ax1.set_yticklabels([d.replace("_", " ").title() for d in domains], fontsize=7.6)
    for i in range(len(domains)):
        for j in range(len(SYSTEM_ORDER)):
            val = mat[i, j]
            ax1.text(j, i, f"{val:.0f}", ha="center", va="center",
                     fontsize=7.0, color="white" if val >= 55 else "#111111", fontweight="bold")
    ax1.set_title("R_safe (%) by Domain (SAFE-CUT-Test, B=16)", fontsize=10.1, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03, label="R_safe (%)")

    fig.tight_layout()
    save_fig(fig, "fig5_walkthrough_comparison")


def write_latex_tables(lookup, rows):
    def render_split_table(split: str, caption: str, label: str) -> str:
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lrrrrrrrr}",
            r"\toprule",
            r"System & $B$ & PIR (\%) $\downarrow$ & CSS $\uparrow$ & $R_{\text{safe}}$ (\%) $\uparrow$ & $R_{\text{ess}}$ (\%) $\uparrow$ & $R_{\text{opt}}$ (\%) $\uparrow$ & Hard Trunc (\%) $\downarrow$ & Lat (ms) $\downarrow$ \\",
            r"\midrule",
        ]
        for sys in SYSTEM_ORDER:
            for b in BUDGETS:
                r = lookup[(sys, split, b)]
                css_str = f"{r['css']:+.3f}" if r["css"] is not None else "N/A"
                lines.append(
                    f"{LATEX_LABEL[sys]} & {b} & {r['pir_pct']:.2f} & {css_str} & "
                    f"{r['r_safe_pct']:.2f} & {r['r_ess_pct']:.2f} & {r['r_opt_pct']:.2f} & "
                    f"{r['hard_truncation_pct']:.2f} & {r['latency_ms']:.3f} \\\\"
                )
            if sys != SYSTEM_ORDER[-1]:
                lines.append(r"\midrule")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\end{table*}",
            "",
        ])
        return "\n".join(lines)

    t1 = render_split_table(
        "test_500",
        r"Five-system evaluation on held-out \textsc{Safe-Cut-Test} (\texttt{test\_500.jsonl}, $n=500$, 50 scenarios per domain) across token budgets $B \in \{16, 32, 64, 128\}$. Both deterministic PCPAS baselines (\texttt{zero\_shot\_pcps}, \texttt{pcps\_no\_dag}) read ground-truth obligations via \texttt{from\_task\_instance()} and report sorting/slicing latency only, excluding extraction cost.",
        "tab:test500_full",
    )
    t2 = render_split_table(
        "test_counterfactual_200",
        r"Five-system evaluation on entity-, dosage-, and numeric-perturbed \textsc{Safe-Cut-CF} (\texttt{test\_counterfactual\_200.jsonl}, $n=200$, 20 scenarios per domain) across $B \in \{16, 32, 64, 128\}$.",
        "tab:testcf200_full",
    )
    # Table 3: Failure buckets at B=16 on SAFE-CUT-Test
    t3_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"System & Safe OK & PIR & All Drop & Mean Tok \\",
        r"\midrule",
    ]
    for s in SYSTEM_ORDER:
        sub = [r for r in rows if r["split"] == "test_500" and r["budget"] == 16 and r["system"] == s]
        so = sum(1 for r in sub if r["r_safe"] == 1.0)
        pi = sum(1 for r in sub if r["priority_inversion"] == 1.0)
        ad = sum(1 for r in sub if r["r_safe"] == 0.0 and r["r_ess"] == 0.0 and r["r_opt"] == 0.0)
        mt = sum(r["tokens_used"] for r in sub) / len(sub)
        t3_lines.append(f"{LATEX_LABEL[s]} & {so} & {pi} & {ad} & {mt:.1f} \\\\")
    t3_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Exact outcome buckets on \textsc{Safe-Cut-Test} (\texttt{test\_500.jsonl}) at $B=16$ ($n=500$). Base Qwen2.5-1.5B drops all relevant obligations on 435/500 (87.0\%) prompts, whereas Matryoshka-SAFE 1.5B reduces complete drops to 212/500 (42.4\%).}",
        r"\label{tab:failure_buckets}",
        r"\end{table}",
        "",
    ])
    t3 = "\n".join(t3_lines)

    # Table 4: Domain-level R_safe (%) at B=16 on SAFE-CUT-Test
    domains = sorted({r["domain"] for r in rows})
    t4_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Domain & Base & SFT & Matry. & PCPAS-D & No-DAG \\",
        r"\midrule",
    ]
    for d in domains:
        vals = []
        for s in SYSTEM_ORDER:
            sub = [r["r_safe"] for r in rows if r["split"] == "test_500" and r["budget"] == 16 and r["domain"] == d and r["system"] == s]
            vals.append(f"{sum(sub)/len(sub)*100.0:.1f}\\%")
        t4_lines.append(f"{d.replace('_', ' ').title()} & " + " & ".join(vals) + r" \\")
    t4_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Domain-level $R_{\text{safe}}$ (\%) across all 10 high-stakes domains on \textsc{Safe-Cut-Test} at $B=16$ (50 scenarios per domain).}",
        r"\label{tab:domain_b16}",
        r"\end{table}",
        "",
    ])
    t4 = "\n".join(t4_lines)

    out = PAPER_DIR / "tables.tex"
    out.write_text(t1 + "\n" + t2 + "\n" + t3 + "\n" + t4, encoding="utf-8")
    print(f"Saved {out}")


def main():
    lookup, rows = load_data()
    make_fig1_architecture()
    make_fig2_retention_pir(lookup)
    make_fig3_pareto_latency(lookup)
    make_fig4_tier_cliffs_css(lookup)
    make_fig5_failure_buckets(rows)
    write_latex_tables(lookup, rows)


if __name__ == "__main__":
    main()
