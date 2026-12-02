#!/usr/bin/env python3
"""Generate all 6 matplotlib figures for the M5 Ultra DeepSeek-V4.1-Flash oQ2.5e benchmark."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "data/full_matrix_18199.json").read_text())
ROOF = json.loads((ROOT / "data/roofline_oq25e.json").read_text())
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

CELLS = DATA["cells"]
CONTEXTS = ["5K", "50K", "150K", "250K", "500K", "750K"]
CONCS = [1, 2, 4, 8, 12, 16, 24, 32]
MODES = [
    ("prose", "Prose (non-thinking)"),
    ("thinking", "Thinking (reasoning, max_tokens=192)"),
    ("tool", "Tool syntax (max_tokens=192*)"),
]

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fafbfc",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "-",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.18,
})

CTX_COLORS = {
    "5K": "#0f766e", "50K": "#0284c7", "150K": "#4f46e5",
    "250K": "#9333ea", "500K": "#d97706", "750K": "#dc2626",
}
CTX_MARKERS = {"5K": "o", "50K": "s", "150K": "^", "250K": "D", "500K": "v", "750K": "X"}
x_pos = np.arange(len(CONCS))

# ------------------------------------------------------------------
# Chart 1: Per-slot raw decode speed vs concurrency across contexts
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
ann_offsets = {
    "prose": ((0.55, 86), (0.55, 22)),
    "thinking": ((0.65, 108), (0.65, 20)),
    "tool": ((0.75, 123), (0.55, 36)),
}
for ax, (mode, title) in zip(axes, MODES):
    for ctx in CONTEXTS:
        ys = [CELLS[f"{ctx}_{mode}_B{b}"]["raw_med_per_slot"] for b in CONCS]
        ax.plot(x_pos, ys, label=ctx, color=CTX_COLORS[ctx], marker=CTX_MARKERS[ctx],
                linewidth=2.0, markersize=5.5)
    ax.set_title(title, pad=10)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(b) for b in CONCS])
    ax.set_xlabel("Concurrent requests (B)")
    ax.grid(True, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    y5 = CELLS[f"5K_{mode}_B1"]["raw_med_per_slot"]
    y750 = CELLS[f"750K_{mode}_B1"]["raw_med_per_slot"]
    p5, p750 = ann_offsets[mode]
    ax.annotate(f"5K B=1: {y5:.1f}", xy=(0, y5), xytext=p5,
                arrowprops=dict(arrowstyle="->", color=CTX_COLORS["5K"], lw=0.9),
                fontsize=8.5, fontweight="bold", color=CTX_COLORS["5K"])
    ax.annotate(f"750K B=1: {y750:.1f}", xy=(0, y750), xytext=p750,
                arrowprops=dict(arrowstyle="->", color=CTX_COLORS["750K"], lw=0.9),
                fontsize=8.5, fontweight="bold", color=CTX_COLORS["750K"])
    ax.axvspan(5.6, 7.3, color="#fee2e2", alpha=0.45, zorder=0)
    ax.text(6.45, 122, "750K\nswap\nzone", ha="center", va="top", fontsize=7.5, color="#991b1b")

axes[0].set_ylabel("Per-slot raw decode (tok/s, median)")
axes[0].set_ylim(0, 134)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, [f"{l} context" for l in labels], loc="upper center",
           bbox_to_anchor=(0.5, 1.03), ncol=6, fontsize=9.2)
fig.suptitle("Per-slot raw decode throughput vs concurrency (oQ2.5e, Wave 43 fork + DSpark)",
             y=1.10, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "*V1 tool mode capped at max_tokens=192 truncated 47/48 cells mid-tag; measures structured-token decode speed, not completed tool-call rate. 750K thinking/tool also inherited swap from 750K prose. Source: data/full_matrix_18199.json",
         fontsize=8.0, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "01_raw_decode_per_slot.png")
plt.close(fig)

# ------------------------------------------------------------------
# Chart 2: Wall-clock end-to-end aggregate throughput
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
for ax, (mode, title) in zip(axes, MODES):
    for ctx in CONTEXTS:
        ys = [CELLS[f"{ctx}_{mode}_B{b}"]["with_prefill_wall_agg_tps"] for b in CONCS]
        ax.plot(x_pos, ys, label=ctx, color=CTX_COLORS[ctx], marker=CTX_MARKERS[ctx],
                linewidth=2.0, markersize=5.5)
    ax.set_title(title, pad=10)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(b) for b in CONCS])
    ax.set_xlabel("Concurrent requests (B)")
    ax.grid(True, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    best_b = max(CONCS, key=lambda b: CELLS[f"5K_{mode}_B{b}"]["with_prefill_wall_agg_tps"])
    best_y = CELLS[f"5K_{mode}_B{best_b}"]["with_prefill_wall_agg_tps"]
    bi = CONCS.index(best_b)
    ax.annotate(f"Peak {best_y:.0f}\n(5K B={best_b})",
                xy=(bi, best_y), xytext=(max(0.5, bi - 2.3), min(408, best_y + 22)),
                arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0),
                fontsize=8.5, fontweight="bold", color="#0f766e")

axes[0].set_ylabel("Wall-clock aggregate output (tok/s)")
axes[0].set_ylim(0, 440)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, [f"{l} context" for l in labels], loc="upper center",
           bbox_to_anchor=(0.5, 1.03), ncol=6, fontsize=9.2)
fig.suptitle("Wall-clock end-to-end aggregate throughput (total_comp_tokens / wall_s, warm shared prefix)",
             y=1.10, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "Includes KV-cache restore, uncached suffix prefill, queueing, and decode across all B slots. Summed per-slot raw decode rates are excluded. Note 5K_tool_B32 had early stops (4,898 of 6,144 max tokens). Source: data/full_matrix_18199.json",
         fontsize=8.0, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "02_wall_e2e_aggregate.png")
plt.close(fig)

# ------------------------------------------------------------------
# Chart 3: Cold and Incremental Prefill Speed & Cold 1M Prefill
# ------------------------------------------------------------------
cp = DATA["cold_prefills"]
c1m = DATA["cold_1m"]
# Note: warm_50K_prose had cached_tokens=0 (below 8,192 block alignment at 5K), so it is a full cold 0->50K prefill!
pf_labels = ["0->5K\n(cold)", "0->50K\n(cold)", "50K->150K\n(inc)", "150K->250K\n(inc)",
             "250K->500K\n(inc)", "500K->750K\n(inc)", "0->1,000K\n(cold avg)"]
pf_keys = ["warm_5K_prose", "warm_50K_prose", "warm_150K_prose", "warm_250K_prose",
           "warm_500K_prose", "warm_750K_prose"]
pf_speeds = [cp[k]["srv_prompt_tps"] for k in pf_keys] + [c1m["srv_prompt_tps"]]
pf_times = [cp[k]["srv_prefill_s"] for k in pf_keys] + [c1m["srv_prefill_s"]]
pf_colors = ["#0f766e", "#0f766e", "#0284c7", "#0284c7", "#0284c7", "#0284c7", "#0f766e"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))
xp = np.arange(len(pf_labels))
bars = ax1.bar(xp, pf_speeds, color=pf_colors, width=0.62, edgecolor="#0f172a", linewidth=0.5)
for bar, val in zip(bars, pf_speeds):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 90, f"{val:,.0f}",
             ha="center", va="bottom", fontsize=8.8, fontweight="bold")
ax1.set_xticks(xp)
ax1.set_xticklabels(pf_labels, fontsize=8.6)
ax1.set_ylabel("Server prefill throughput (tok/s)")
ax1.set_ylim(0, 4900)
ax1.set_title("Cold prefills (teal) vs incremental chunks (blue)")
ax1.grid(True, axis="y")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

bars2 = ax2.bar(xp, pf_times, color=["#0f766e", "#0f766e", "#6366f1", "#6366f1", "#6366f1", "#6366f1", "#0f766e"],
                width=0.62, edgecolor="#0f172a", linewidth=0.5)
for bar, val in zip(bars2, pf_times):
    lbl = f"{val:.1f}s" if val < 120 else f"{val:.1f}s\n({val/60:.1f}m)"
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 8, lbl,
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax2.set_xticks(xp)
ax2.set_xticklabels(pf_labels, fontsize=8.6)
ax2.set_ylabel("Server prefill duration (seconds)")
ax2.set_ylim(0, 445)
ax2.set_title(f"Prefill wall time (0->1M cold = {c1m['srv_prefill_s']:.2f} s)")
ax2.grid(True, axis="y")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("Prefill scaling from 5K to 1,000,000 tokens (B=1, oQ2.5e, CED prefill enabled)",
             y=1.03, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "0->5K, 0->50K, and 0->1,000K bars are full cold prefills (0 cached tokens; 5K sat below oMLX's 8,192-token block boundary). 150K..750K bars show marginal speed on newly added chunks. Source: data/full_matrix_18199.json",
         fontsize=8.0, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "03_prefill_curve_and_1m.png")
plt.close(fig)

# ------------------------------------------------------------------
# Chart 4: Warm-prefix TTFT scaling vs concurrency (Prose & Thinking)
# ------------------------------------------------------------------
p_ttft = CELLS["750K_prose_B32"]["med_ttft_s"]
t_ttft = CELLS["750K_thinking_B32"]["med_ttft_s"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
for ax, mode, title in [
    (ax1, "prose", "Prose warm-prefix median TTFT"),
    (ax2, "thinking", "Thinking warm-prefix median TTFT"),
]:
    for ctx in CONTEXTS:
        ys = [CELLS[f"{ctx}_{mode}_B{b}"]["med_ttft_s"] for b in CONCS]
        ax.plot(x_pos, ys, label=f"{ctx} ctx", color=CTX_COLORS[ctx],
                marker=CTX_MARKERS[ctx], linewidth=2.0, markersize=5.5)
    ax.set_title(title)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(b) for b in CONCS])
    ax.set_xlabel("Concurrent requests (B)")
    ax.grid(True, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
ax1.set_ylabel("Median time to first token (seconds)")
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=6, fontsize=9.2)
fig.suptitle("Warm shared-prefix TTFT scaling (KV-cache restore + queueing dominate at 500K-750K)",
             y=1.10, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         f"B=1 TTFT exceeds B=2 at all tiers due to 8,192-token block-alignment uncached tails (198 to 4,936 tok). At 750K B=32, median TTFT reaches {p_ttft:.2f} s (prose) and {t_ttft:.2f} s (thinking). Source: data/full_matrix_18199.json",
         fontsize=8.0, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "04_ttft_scaling.png")
plt.close(fig)

# ------------------------------------------------------------------
# Chart 5: Post-batch wired RAM & chronological macOS swap
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))
for ctx in CONTEXTS:
    w_ys = [max(CELLS[f"{ctx}_{m}_B{b}"]["mem"]["wired_gib"] for m in ("prose", "thinking", "tool")) for b in CONCS]
    ax1.plot(x_pos, w_ys, label=f"{ctx} ctx", color=CTX_COLORS[ctx], marker=CTX_MARKERS[ctx], linewidth=2.0, markersize=5.2)

ax1.axhline(384, color="#64748b", linestyle="--", linewidth=1.1)
ax1.text(0.1, 386.5, "75% of 512 GiB (384 GiB)", fontsize=8.0, color="#475569")
ax1.set_title("Post-batch wired RAM (max across 3 modes)")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([str(b) for b in CONCS])
ax1.set_xlabel("Concurrent requests (B)")
ax1.set_ylabel("Wired RAM (GiB)")
ax1.set_ylim(242, 405)
ax1.grid(True, axis="y")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
peak_w = CELLS["750K_tool_B32"]["mem"]["wired_gib"]
ax1.annotate(f"Peak: {peak_w:.1f} GiB\n(750K tool B=32)", xy=(7, peak_w), xytext=(3.6, 366),
             arrowprops=dict(arrowstyle="->", color="#dc2626"), fontsize=8.5, fontweight="bold", color="#dc2626")

keys_order = list(CELLS.keys())
sw_chrono = [CELLS[k]["mem"]["swap_mb"] / 1024.0 for k in keys_order]
ax2.plot(np.arange(len(sw_chrono)), sw_chrono, color="#dc2626", linewidth=2.0)
ax2.fill_between(np.arange(len(sw_chrono)), sw_chrono, color="#fecaca", alpha=0.45)
for s_idx, ctx in zip([i * 24 for i in range(6)], CONTEXTS):
    ax2.axvline(s_idx, color="#94a3b8", linestyle=":", linewidth=0.9)
    ax2.text(s_idx + 12, 22.4, ctx, ha="center", va="top", fontsize=8.5, fontweight="bold", color=CTX_COLORS[ctx])
ax2.set_title("Chronological macOS swap across all 144 cells")
ax2.set_xlabel("Cell index in run order (24 cells per context tier)")
ax2.set_ylabel("macOS swap used (GiB)")
ax2.set_xlim(0, 143)
ax2.set_ylim(0, 24)
ax2.grid(True, axis="y")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
jump_i = next(i for i, v in enumerate(sw_chrono) if v > 3.0)
jump_k = keys_order[jump_i]
delta_gib = (CELLS["750K_tool_B32"]["mem"]["swap_mb"] - CELLS["5K_prose_B1"]["mem"]["swap_mb"]) / 1024.0
ax2.annotate(f"Swap climbs at {jump_k}\n(+{delta_gib:.2f} GiB: 1.97 -> 20.67 GiB)",
             xy=(jump_i, sw_chrono[jump_i]), xytext=(38, 13.5),
             arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1),
             fontsize=8.4, fontweight="bold", color="#991b1b")

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=6, fontsize=9.2)
fig.suptitle("Unified memory wired footprint and macOS swap pressure (512 GiB M5 Ultra, Engram SSD offload)",
             y=1.10, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         f"V1 captured post-batch vm_stat snapshots (64 GB hot cache, co-resident Qwen3.8-27B). Swap stayed at 1.97-1.98 GiB through 750K_prose_B16, then climbed +{delta_gib:.2f} GiB during 750K B=24-32 (carrying into 750K thinking/tool & 1M). Source: data/full_matrix_18199.json",
         fontsize=7.9, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "05_memory_and_swap.png")
plt.close(fig)

# ------------------------------------------------------------------
# Chart 6: Physical Speed-of-Light Roofline (R=1, weight-only lower bound)
# ------------------------------------------------------------------
rows = ROOF["roofline_r1_no_draft"]
bs = [r["batch_size"] for r in rows]
sol_tps = [r["sol_tps_at_950gbs_skewed"] for r in rows]
meas_r1 = [r["prior_internal_r1_no_draft_tps"] for r in rows]
active_gb = [r["active_bytes_gb_skewed"] for r in rows]
wall_think = [CELLS[f"5K_thinking_B{b}"]["with_prefill_wall_agg_tps"] for b in bs]
b1_raw_think = CELLS["5K_thinking_B1"]["raw_med_per_slot"]
b1_raw_tool = CELLS["5K_tool_B1"]["raw_med_per_slot"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))
xr = np.arange(len(bs))
w = 0.27

ax1.bar(xr - w, sol_tps, width=w, color="#0f766e", label="Weight-only SOL @ 950 GB/s (R=1, skewed E)")
ax1.bar(xr, [v if v is not None else 0 for v in meas_r1], width=w, color="#3b82f6", label="Prior internal R=1 ref (no draft, pure decode)")
ax1.bar(xr + w, wall_think, width=w, color="#f59e0b", label="Wave 43 + DSpark (5K thinking E2E wall agg*)")
ax1.scatter([xr[0] + w], [b1_raw_think], color="#b45309", marker="D", s=45, zorder=5,
            label=f"B=1 raw decode w/ DSpark (think {b1_raw_think:.1f}, tool {b1_raw_tool:.1f})")
ax1.scatter([xr[0] + w], [b1_raw_tool], color="#dc2626", marker="^", s=50, zorder=5)

for i, (sv, mv, tv) in enumerate(zip(sol_tps, meas_r1, wall_think)):
    ax1.text(xr[i] - w, sv + 8, f"{sv:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f766e")
    if mv is not None:
        pct = rows[i]["pct_of_950gbs_sol_skewed"]
        ax1.text(xr[i], mv + 8, f"{mv:.0f}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=7.6, color="#1d4ed8")
    else:
        ax1.text(xr[i], 10, "N/A\n(R=1)", ha="center", va="bottom", fontsize=7.2, color="#64748b")
    ax1.text(xr[i] + w, tv + 8, f"{tv:.0f}", ha="center", va="bottom", fontsize=8.0, color="#b45309")

ax1.annotate(f"B=1 raw w/ DSpark:\n{b1_raw_tool:.1f} tool, {b1_raw_think:.1f} think",
             xy=(xr[0] + w, b1_raw_tool + 4), xytext=(xr[0] - 0.35, 255),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
             fontsize=8.0, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.25", fc="#fff1f2", ec="#fecdd3", lw=0.8))

ax1.set_xticks(xr)
ax1.set_xticklabels([f"B={b}\n({ag:.1f} GB)" for b, ag in zip(bs, active_gb)], fontsize=8.8)
ax1.set_ylabel("Throughput (tok/s)")
ax1.set_ylim(0, 540)
ax1.set_title("Weight-only R=1 ceiling vs internal R=1 ref & DSpark")
ax1.legend(loc="upper left", fontsize=7.6)
ax1.grid(True, axis="y")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

bd = ROOF["dense_breakdown_mb"]
parts = [
    ("Routed MoE\n(6 experts)", ROOF["routed_moe_per_unique_expert_mb"] * 6 / 1000.0, "#dc2626"),
    ("wq_b (aff8)", bd["wq_b_aff8"] / 1000.0, "#0284c7"),
    ("wo_b (aff8)", bd["wo_b_aff8"] / 1000.0, "#0369a1"),
    ("shared_exp\n(aff8)", bd["shared_experts_aff8"] / 1000.0, "#4f46e5"),
    ("wo_a\n(MXFP8 rt)", bd["wo_a_runtime_mxfp8"] / 1000.0, "#7c3aed"),
    ("lm_head\n(Q8 rt)", bd["lm_head_runtime_q8"] / 1000.0, "#9333ea"),
    ("wq_a+wkv+eng+\nidx/cmp+misc", (bd["wq_a_plus_wkv_aff8"] + bd["engram_wkv_mxfp8"] + bd["hc_and_norms"] + bd["router_gate"] + bd["indexer_8l_mb"] + bd["compressor_4l_mb"]) / 1000.0, "#64748b"),
]
yp = np.arange(len(parts))
bars_p = ax2.barh(yp, [p[1] for p in parts], color=[p[2] for p in parts], height=0.64)
for bar, p in zip(bars_p, parts):
    ax2.text(p[1] + 0.06, bar.get_y() + bar.get_height() / 2, f"{p[1]:.2f} GB",
             va="center", ha="left", fontsize=8.6, fontweight="bold")
ax2.set_yticks(yp)
ax2.set_yticklabels([p[0] for p in parts], fontsize=8.6)
ax2.invert_yaxis()
ax2.set_xlabel("Weight bytes read from unified DRAM per B=1 step (GB)")
ax2.set_xlim(0, 3.85)
ax2.set_title(f"B=1 active weights = {active_gb[0]:.2f} GB ({ROOF['dense_always_read_gb']:.2f} dense + 3.11 MoE)")
ax2.grid(True, axis="x")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("Engineering notice: weight-only physical Speed-of-Light roofline (oQ2.5e, R=1 no drafting)",
             y=1.03, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "*Orange E2E bars include KV restore, prefill, and queueing over 192 tokens (conservative lower bound vs pure-decode blue R=1 bars). B=1 weight-only ceiling is 11.37 GB / 950 GB/s = 12.0 ms (83.6 tok/s). Source: data/roofline_oq25e.json",
         fontsize=7.9, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "06_sol_roofline_notice.png")
plt.close(fig)

print("Regenerated all 6 charts directly from synced generate_charts.py!")
