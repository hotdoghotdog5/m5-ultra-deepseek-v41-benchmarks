#!/usr/bin/env python3
"""Generate 6 publication-grade matplotlib charts for the V2 oQ4e-mtp-uncensored benchmark."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
V2 = json.loads((ROOT / "data/v2_bulletproof_oq4e.json").read_text())
ROOF4 = json.loads((ROOT / "data/roofline_oq4e.json").read_text())
TAU = json.loads((ROOT / "data/dspark_tau_oq4e.json").read_text())
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

CELLS = V2["cells"]
VAR = V2["variance"]
CONTEXTS = ["5K", "50K", "150K", "250K", "500K", "750K"]
CONCS = [1, 2, 4, 8, 12, 16]
MODES = [
    ("prose", "Prose (non-thinking, 384 tok)"),
    ("thinking", "Thinking (reasoning, 384 tok)"),
    ("tool", "Tool calls (97.7% schema valid, 640 cap)"),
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
    "axes.titlesize": 11.0,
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
# V2 Chart 1: Per-slot raw decode (with n=3 error bars) + Concurrent Decode Aggregate
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.4), sharex=True)
for col, (mode, title) in enumerate(MODES):
    ax_top = axes[0, col]
    ax_bot = axes[1, col]
    for ctx in CONTEXTS:
        ys_raw = [CELLS[f"{ctx}_{mode}_B{b}"]["raw_per_slot_med"] for b in CONCS]
        ax_top.plot(x_pos, ys_raw, label=f"{ctx} ctx", color=CTX_COLORS[ctx],
                    marker=CTX_MARKERS[ctx], linewidth=2.0, markersize=5.2)
        # Overlay n=3 min/max whiskers on variance anchor cells
        for bi, b in enumerate(CONCS):
            vk = f"{ctx}_{mode}_B{b}"
            if vk in VAR:
                v = VAR[vk]
                ax_top.vlines(bi, v["raw_min"], v["raw_max"], color=CTX_COLORS[ctx], linewidth=1.3, alpha=0.75)

        # Bottom row: strict overlap_agg_tps for prose/thinking, decode_union_agg_tps for tool
        if mode == "tool":
            ys_agg = [CELLS[f"{ctx}_{mode}_B{b}"]["decode_union_agg_tps"] for b in CONCS]
        else:
            ys_agg = [CELLS[f"{ctx}_{mode}_B{b}"]["overlap_agg_tps"] for b in CONCS]
        ax_bot.plot(x_pos, ys_agg, label=f"{ctx} ctx", color=CTX_COLORS[ctx],
                    marker=CTX_MARKERS[ctx], linewidth=2.0, markersize=5.2)

    ax_top.set_title(title, pad=8)
    ax_top.grid(True, axis="y")
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.set_ylim(0, 96)

    ax_bot.set_xticks(x_pos)
    ax_bot.set_xticklabels([str(b) for b in CONCS])
    ax_bot.set_xlabel("Concurrent requests (B)")
    ax_bot.grid(True, axis="y")
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.set_ylim(0, 230)
    sub_lbl = "Decode-union aggregate (tok/s)" if mode == "tool" else "Strict overlap-window aggregate (tok/s)"
    ax_bot.set_title(sub_lbl, fontsize=10.0, pad=6, color="#334155")

axes[0, 0].set_ylabel("Per-slot raw decode (tok/s, median)")
axes[1, 0].set_ylabel("Concurrent decode aggregate (tok/s)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=6, fontsize=9.4)
fig.suptitle("oQ4e-mtp-uncensored V2: per-slot raw decode (with n=3 whiskers) and concurrent decode aggregate",
             y=1.055, fontsize=13.2, fontweight="bold")
fig.text(0.01, -0.025,
         "Real Python/MLX/Transformers source-code corpus (0% repetition), B=1..16, Wave 43 + mxfp4 fix + DSpark. Vertical whiskers show n=3 min/max range on 5K, 150K, 500K, 750K x B=1, 8, 16. Source: data/v2_bulletproof_oq4e.json",
         fontsize=8.2, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "v2_01_raw_and_overlap_decode.png")
plt.close(fig)

# ------------------------------------------------------------------
# V2 Chart 2: Wall-clock E2E aggregate & Warm-prefix Server TTFT
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))
for ctx in CONTEXTS:
    e2e_tool = [CELLS[f"{ctx}_tool_B{b}"]["e2e_wall_agg_tps"] for b in CONCS]
    ttft_prose = [CELLS[f"{ctx}_prose_B{b}"]["srv_ttft_med_s"] for b in CONCS]
    ax1.plot(x_pos, e2e_tool, label=f"{ctx} ctx", color=CTX_COLORS[ctx],
             marker=CTX_MARKERS[ctx], linewidth=2.0, markersize=5.4)
    ax2.plot(x_pos, ttft_prose, label=f"{ctx} ctx", color=CTX_COLORS[ctx],
             marker=CTX_MARKERS[ctx], linewidth=2.0, markersize=5.4)

ax1.set_title("Wall-clock E2E aggregate: tool calls (97.7% valid)")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([str(b) for b in CONCS])
ax1.set_xlabel("Concurrent requests (B)")
ax1.set_ylabel("Wall-clock output (total_comp / wall_s, tok/s)")
ax1.set_ylim(0, 190)
ax1.grid(True, axis="y")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
pk_e2e = CELLS["5K_tool_B16"]["e2e_wall_agg_tps"]
ax1.annotate(f"Peak: {pk_e2e:.1f} tok/s\n(5K tool B=16)", xy=(5, pk_e2e), xytext=(2.6, 168),
             arrowprops=dict(arrowstyle="->", color="#0f766e"), fontsize=8.5, fontweight="bold", color="#0f766e")

ax2.set_title("Warm shared-prefix median server TTFT (prose)")
ax2.set_xticks(x_pos)
ax2.set_xticklabels([str(b) for b in CONCS])
ax2.set_xlabel("Concurrent requests (B)")
ax2.set_ylabel("Server TTFT (seconds, median)")
ax2.set_ylim(0, 28.5)
ax2.grid(True, axis="y")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
t750 = CELLS["750K_prose_B16"]["srv_ttft_med_s"]
ax2.annotate(f"750K B=16: {t750:.2f} s\n(110 fresh tok/slot)", xy=(5, t750), xytext=(2.3, 22.8),
             arrowprops=dict(arrowstyle="->", color="#dc2626"), fontsize=8.5, fontweight="bold", color="#dc2626")

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=6, fontsize=9.2)
fig.suptitle("oQ4e-mtp-uncensored V2: end-to-end wall throughput and warm shared-prefix TTFT",
             y=1.10, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "Every slot carries a unique per-run/cell/slot nonce (106-193 uncached suffix tokens across B=2..16), eliminating cross-B exact-prompt leakage. Source: data/v2_bulletproof_oq4e.json",
         fontsize=8.1, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "v2_02_wall_e2e_and_ttft.png")
plt.close(fig)

# ------------------------------------------------------------------
# V2 Chart 3: NIAH Prefill Curve (50K..1M, 18/18 Recall) & Cold Multi-User Prefill
# ------------------------------------------------------------------
niah = V2["niah"]
n_keys = ["50K", "150K", "250K", "500K", "750K", "1M"]
n_pfs = [niah[k]["srv_prompt_tps"] for k in n_keys]
n_hits = [niah[k]["hits"]["score"] for k in n_keys]
n_cols = ["#0284c7"] * 5 + ["#0f766e"]

cc = V2["cold_concurrent"]
cc_keys = ["cold_5K_prose_B1", "cold_5K_prose_B4", "cold_5K_prose_B8",
           "cold_50K_prose_B1", "cold_50K_prose_B4", "cold_50K_prose_B8"]
cc_lbls = ["5K\nB=1*", "5K\nB=4*", "5K\nB=8*", "50K\nB=1", "50K\nB=4", "50K\nB=8"]
cc_pf = [cc[k]["agg_cold_prefill_tps"] for k in cc_keys]
cc_ttft = [cc[k]["cli_ttft_med_s"] for k in cc_keys]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))
xn = np.arange(len(n_keys))
bars = ax1.bar(xn, n_pfs, color=n_cols, width=0.60, edgecolor="#0f172a", linewidth=0.5)
for bar, val, hit in zip(bars, n_pfs, n_hits):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 85, f"{val:,.0f}\n({hit})",
             ha="center", va="bottom", fontsize=8.4, fontweight="bold")
ax1.set_xticks(xn)
n_xlabels = [
    f"{k}\n(0% cached)" if niah[k]["cached_tokens"] == 0
    else f"{k}\n({100.0 * niah[k]['cached_tokens'] / niah[k]['prompt_tokens']:.1f}% cached)"
    for k in n_keys
]
ax1.set_xticklabels(n_xlabels, fontsize=8.3)
ax1.set_ylabel("Uncached server prefill speed (tok/s)")
ax1.set_ylim(0, 4950)
ax1.set_title("Multi-depth 3-needle NIAH (18/18 = 100%) & uncached prefill speed")
ax1.grid(True, axis="y")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

xc = np.arange(len(cc_keys))
bars2 = ax2.bar(xc, cc_pf, color=["#94a3b8", "#94a3b8", "#64748b", "#0f766e", "#0f766e", "#0f766e"],
                width=0.58, edgecolor="#0f172a", linewidth=0.5)
for bar, val, tt in zip(bars2, cc_pf, cc_ttft):
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 75, f"{val:,.0f}\n({tt:.1f}s)",
             ha="center", va="bottom", fontsize=8.2, fontweight="bold")
ax2.set_xticks(xc)
ax2.set_xticklabels(cc_lbls, fontsize=8.8)
ax2.set_ylabel("Aggregate cold prefill throughput (tok/s)")
ax2.set_ylim(0, 4150)
ax2.set_title("Cold multi-user concurrent prefill (cached=0, unique prompts)")
ax2.grid(True, axis="y")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("oQ4e-mtp-uncensored V2: 50K-1M NIAH recall (18/18) and cold multi-user prefill scaling",
             y=1.03, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "Left: 3 passkeys at 10%, 50%, 90% depth in real Python code; 1M ran first (0 cached, 387.5 s, +0 MB new swap), so 150K..750K matched 5.5-9.8% prefix up to the 10% needle (bars show uncached tok/s). Right: *5K B=1/B=4/B=8 included first-shape JIT / short-prompt overhead; 50K sustains ~3,300 tok/s across B=1..8. Source: data/v2_bulletproof_oq4e.json",
         fontsize=7.6, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "v2_03_niah_and_prefill.png")
plt.close(fig)

# ------------------------------------------------------------------
# V2 Chart 4: Ablations (base_no_opt vs dspark_off vs DSpark ON) + DSpark tau & Real vs Synth
# ------------------------------------------------------------------
ab_off = V2["ablations"]["dspark_off"]
ab_base = V2["ablations"]["base_no_opt"]
ab_rs = V2["ablations"]["real_vs_synthetic"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.9))
ab_cells = [
    ("5K_prose_B1", "5K\nProse B1", "raw"),
    ("5K_thinking_B1", "5K\nThink B1", "raw"),
    ("5K_tool_B1", "5K\nTool B1", "raw"),
    ("5K_prose_B8", "5K\nProse B8", "ov"),
    ("5K_prose_B16", "5K\nProse B16", "ov"),
    ("5K_thinking_B16", "5K\nThink B16", "ov"),
    ("5K_tool_B16", "5K\nTool B16", "un"),
    ("250K_thinking_B16", "250K\nThink B16", "ov"),
]
def get_val(rec, kind):
    if kind == "raw": return rec["raw_per_slot_med"]
    if kind == "ov": return rec["overlap_agg_tps"]
    return rec["decode_union_agg_tps"]

v_base = [get_val(ab_base[k], t) for k, _, t in ab_cells]
v_off = [get_val(ab_off[k], t) for k, _, t in ab_cells]
v_on = [get_val(CELLS[k], t) for k, _, t in ab_cells]
xa = np.arange(len(ab_cells))
w = 0.26

ax1.bar(xa - w, v_base, width=w, color="#94a3b8", label="base_no_opt (affine flags OFF, DSpark OFF)")
ax1.bar(xa, v_off, width=w, color="#3b82f6", label="dspark_off (R=1, no drafting)")
ax1.bar(xa + w, v_on, width=w, color="#0f766e", label="Wave 43 + DSpark ON")
for i, (vo, vn) in enumerate(zip(v_off, v_on)):
    pct = 100.0 * (vn - vo) / vo
    col = "#0f766e" if pct >= 0 else "#dc2626"
    ax1.text(xa[i] + w, vn + 4, f"{pct:+.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
ax1.set_xticks(xa)
ax1.set_xticklabels([lbl for _, lbl, _ in ab_cells], fontsize=8.0)
ax1.set_ylabel("Throughput (tok/s: B1 raw, B>1 ov/union agg)")
ax1.set_ylim(0, 232)
ax1.set_title("Ablation: base_no_opt vs dspark_off vs DSpark ON")
ax1.legend(loc="upper left", fontsize=7.7)
ax1.grid(True, axis="y")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Right panel: Real vs Synthetic delta (%) + DSpark tau summary box
rs_keys = [
    ("5K_prose_B1", "5K prose B1"), ("5K_prose_B16", "5K prose B16"),
    ("5K_thinking_B1", "5K think B1"), ("5K_thinking_B16", "5K think B16"),
    ("5K_tool_B1", "5K tool B1"), ("5K_tool_B16", "5K tool B16"),
    ("250K_prose_B1", "250K prose B1"), ("250K_prose_B16", "250K prose B16"),
    ("250K_thinking_B1", "250K think B1"), ("250K_thinking_B16", "250K think B16"),
    ("250K_tool_B1", "250K tool B1"), ("250K_tool_B16", "250K tool B16"),
]
rs_vals = [ab_rs[k]["delta_pct"] for k, _ in rs_keys]
rs_cols = ["#d97706" if v > 0 else "#0284c7" for v in rs_vals]
yr = np.arange(len(rs_keys))
ax2.barh(yr, rs_vals, color=rs_cols, height=0.65)
ax2.axvline(0, color="#0f172a", linewidth=0.9)
for i, v in enumerate(rs_vals):
    off = 0.6 if v >= 0 else -0.6
    ha = "left" if v >= 0 else "right"
    ax2.text(v + off, i, f"{v:+.1f}%", va="center", ha=ha, fontsize=8.0, fontweight="bold")
ax2.set_yticks(yr)
ax2.set_yticklabels([lbl for _, lbl in rs_keys], fontsize=8.2)
ax2.invert_yaxis()
ax2.set_xlim(-28, 22)
ax2.set_xlabel("Synthetic vs real corpus speed delta (% raw decode)")
ax2.set_title("Synthetic repeating template vs real Python code A/B")
ax2.grid(True, axis="x")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

bm = TAU["by_mode"]
tau_box = (
    f"Logged DSpark tau (tok/cycle):\n"
    f"Prose: {bm['prose']['tok_per_cycle_mean']:.2f} ({bm['prose']['accept_pct']:.1f}% acc)\n"
    f"Thinking: {bm['thinking']['tok_per_cycle_mean']:.2f} ({bm['thinking']['accept_pct']:.1f}% acc)\n"
    f"Tool: {bm['tool']['tok_per_cycle_mean']:.2f} ({bm['tool']['accept_pct']:.1f}% acc)"
)
ax2.text(0.03, 0.04, tau_box, transform=ax2.transAxes, fontsize=7.9, va="bottom", ha="left",
         bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdfa", ec="#99f6e4", lw=0.9))

fig.suptitle("oQ4e-mtp-uncensored V2: engine & DSpark ablations, corpus entropy impact, and DSpark tau",
             y=1.03, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "On native MXFP4/MXFP8 oQ4e, dspark_off and base_no_opt match within ~1.3% on prose/thinking overlap (up to 3.7% on buffered tool union agg). DSpark yields +17% to +59% at B=1 and up to +23% at B=16, while losing -7% on 5K prose B=8. Sources: v2_bulletproof_oq4e.json, dspark_tau_oq4e.json",
         fontsize=7.7, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "v2_04_ablations_and_tau.png")
plt.close(fig)

# ------------------------------------------------------------------
# V2 Chart 5: Continuous 250ms Peak Wired RAM & Swap Delta (~0 MB!)
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))
for ctx in CONTEXTS:
    w_ys = [max(CELLS[f"{ctx}_{m}_B{b}"]["mem"]["peak_wired_gib"] for m in ("prose", "thinking", "tool")) for b in CONCS]
    ax1.plot(x_pos, w_ys, label=f"{ctx} ctx", color=CTX_COLORS[ctx], marker=CTX_MARKERS[ctx], linewidth=2.0, markersize=5.2)

ax1.axhline(384, color="#64748b", linestyle="--", linewidth=1.1)
ax1.text(0.05, 386.5, "75% of 512 GiB (384 GiB)", fontsize=8.0, color="#475569")
ax1.set_title("250ms-polled peak wired RAM (max across 3 modes)")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([str(b) for b in CONCS])
ax1.set_xlabel("Concurrent requests (B)")
ax1.set_ylabel("Peak wired RAM (GiB)")
ax1.set_ylim(295, 405)
ax1.grid(True, axis="y")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
pk_w = CELLS["750K_prose_B16"]["mem"]["peak_wired_gib"]
ax1.annotate(f"Peak: {pk_w:.1f} GiB\n(750K prose B=16)", xy=(5, pk_w), xytext=(2.4, 372),
             arrowprops=dict(arrowstyle="->", color="#dc2626"), fontsize=8.5, fontweight="bold", color="#dc2626")

keys_ord = list(CELLS.keys())
sw_deltas = [CELLS[k]["mem"]["swap_delta_mb"] for k in keys_ord]
ax2.bar(np.arange(len(sw_deltas)), sw_deltas, color="#0f766e", width=0.85)
ax2.axhline(0, color="#0f172a", linewidth=0.8)
for i, ctx in enumerate(CONTEXTS):
    ax2.axvline(i * 18, color="#94a3b8", linestyle=":", linewidth=0.9)
    ax2.text(i * 18 + 9, 14.2, ctx, ha="center", va="top", fontsize=8.4, fontweight="bold", color=CTX_COLORS[ctx])
ax2.set_title("Per-cell swap delta across all 108 matrix cells (MB)")
ax2.set_xlabel("Cell index in run order (18 cells per context tier)")
ax2.set_ylabel("Swap delta per cell (MB)")
ax2.set_xlim(-1, 108)
ax2.set_ylim(-12, 16)
ax2.grid(True, axis="y")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
max_sw = max(sw_deltas)
ax2.text(54, -9.5, f"Max single-cell swap delta: +{max_sw:.2f} MB (+11.9 MB net across 108 cells) | 1M cold delta: +0.0 MB",
         ha="center", va="center", fontsize=8.1, fontweight="bold", color="#0f766e",
         bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdfa", ec="#99f6e4"))

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=6, fontsize=9.2)
fig.suptitle("oQ4e-mtp-uncensored V2: continuous 250ms peak wired RAM and near-zero new swap delta",
             y=1.10, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "Single-model isolated dir, 16 GB hot cache, Engram SSD offload (122.88 GB). Host started with ~20.7 GiB pre-existing macOS swap from prior workloads; V2 induced +0.0 MB on 1M and +11.9 MB net across 108 cells. Thermal warnings: none. Source: data/v2_bulletproof_oq4e.json",
         fontsize=7.8, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "v2_05_memory_swap_zero.png")
plt.close(fig)

# ------------------------------------------------------------------
# V2 Chart 6: Logged oQ4e Weight-Only Speed-of-Light Roofline (R=1 vs DSpark ON)
# ------------------------------------------------------------------
rows = ROOF4["roofline_r1_no_draft"]
bs = [r["batch_size"] for r in rows]
sol_sk = [r["sol_tps_at_950gbs_skewed"] for r in rows]
sol_un = [r["sol_tps_at_950gbs_uniform"] for r in rows]
log_r1 = [r["logged_dspark_off_5k_prose_ov_tps"] for r in rows]
act_gb = [r["active_bytes_gb_skewed"] for r in rows]
dspark_on_ov = [CELLS[f"5K_thinking_B{b}"]["overlap_agg_tps"] for b in bs]
b1_tool_on = CELLS["5K_tool_B1"]["raw_per_slot_med"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))
xr = np.arange(len(bs))
w = 0.25

ax1.bar(xr - w, sol_sk, width=w, color="#0f766e", label="Weight-only SOL @ 950 GB/s (skewed E)")
ax1.bar(xr, log_r1, width=w, color="#3b82f6", label="Logged dspark_off R=1 (5K prose overlap)")
ax1.bar(xr + w, dspark_on_ov, width=w, color="#f59e0b", label="Wave 43 + DSpark ON (5K thinking overlap)")
# Plot uniform SOL ticks on green bars
ax1.scatter(xr - w, sol_un, color="#0f172a", marker="_", s=140, linewidths=2.2, zorder=5,
            label="Uniform i.i.d. SOL @ 950 GB/s")
# Plot B=1 tool DSpark marker breaking through R=1 SOL
ax1.scatter([xr[0] + w], [b1_tool_on], color="#dc2626", marker="^", s=55, zorder=6,
            label=f"5K tool B=1 w/ DSpark ({b1_tool_on:.1f} tok/s)")

for i, (sv, mv, tv) in enumerate(zip(sol_sk, log_r1, dspark_on_ov)):
    ax1.text(xr[i] - w, sv + 6, f"{sv:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f766e")
    pct = rows[i]["pct_of_950gbs_sol_skewed"]
    ax1.text(xr[i], mv + 6, f"{mv:.0f}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=7.6, color="#1d4ed8")
    ax1.text(xr[i] + w, tv + 6, f"{tv:.0f}", ha="center", va="bottom", fontsize=8.0, color="#b45309")

ax1.annotate(f"B=1 tool DSpark:\n{b1_tool_on:.1f} (>75.3 SOL)",
             xy=(xr[0] + w, b1_tool_on + 3), xytext=(xr[0] - 0.42, 132),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
             fontsize=7.6, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.22", fc="#fff1f2", ec="#fecdd3", lw=0.8))

ax1.set_xticks(xr)
ax1.set_xticklabels([f"B={b}\n({ag:.1f} GB)" for b, ag in zip(bs, act_gb)], fontsize=8.8)
ax1.set_ylabel("Strict decode throughput (tok/s)")
ax1.set_ylim(0, 315)
ax1.set_title("Weight-only R=1 SOL vs logged dspark_off & DSpark ON")
ax1.legend(loc="upper left", fontsize=7.5)
ax1.grid(True, axis="y")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

bd = ROOF4["dense_breakdown_mb"]
parts = [
    ("Routed MoE\n(6 MXFP4 exp)", ROOF4["routed_moe_per_unique_expert_mb"] * 6 / 1000.0, "#dc2626"),
    ("wq_b (MXFP8)", bd["wq_b_mxfp8"] / 1000.0, "#0284c7"),
    ("wo_b (MXFP8)", bd["wo_b_mxfp8"] / 1000.0, "#0369a1"),
    ("shared_exp\n(MXFP8)", bd["shared_experts_mxfp8"] / 1000.0, "#4f46e5"),
    ("wo_a\n(MXFP8 rt)", bd["wo_a_runtime_mxfp8"] / 1000.0, "#7c3aed"),
    ("lm_head\n(Q8 rt)", bd["lm_head_runtime_q8"] / 1000.0, "#9333ea"),
    ("wq_a+wkv+eng+\nidx/cmp+misc", (bd["wq_a_plus_wkv_mxfp8"] + bd["engram_wkv_mxfp8"] + bd["hc_and_norms"] + bd["router_gate"] + bd["indexer_8l_mb"] + bd["compressor_4l_mb"]) / 1000.0, "#64748b"),
]
yp = np.arange(len(parts))
bars_p = ax2.barh(yp, [p[1] for p in parts], color=[p[2] for p in parts], height=0.64)
for bar, p in zip(bars_p, parts):
    ax2.text(p[1] + 0.08, bar.get_y() + bar.get_height() / 2, f"{p[1]:.2f} GB",
             va="center", ha="left", fontsize=8.6, fontweight="bold")
ax2.set_yticks(yp)
ax2.set_yticklabels([p[0] for p in parts], fontsize=8.6)
ax2.invert_yaxis()
ax2.set_xlabel("Weight bytes read from unified DRAM per B=1 step (GB)")
ax2.set_xlim(0, 5.4)
ax2.set_title(f"oQ4e B=1 active weights = {act_gb[0]:.2f} GB ({ROOF4['dense_always_read_gb']:.2f} dense + 4.51 MoE)")
ax2.grid(True, axis="x")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("Engineering notice: oQ4e weight-only Speed-of-Light roofline vs logged R=1 measurements",
             y=1.03, fontsize=13, fontweight="bold")
fig.text(0.01, -0.04,
         "All R=1 blue bars are logged directly in data/v2_bulletproof_oq4e.json (dspark_off 5K prose overlap: 64-70% of skewed SOL, 69-87% of uniform SOL). At B=8, orange is 5K thinking DSpark ON (142.4 vs 142.2 thinking dspark_off) while blue is 5K prose dspark_off (145.1). Source: data/roofline_oq4e.json",
         fontsize=7.7, color="#475569")
fig.tight_layout()
fig.savefig(CHARTS / "v2_06_sol_roofline_oq4e.png")
plt.close(fig)

print("Generated all 6 V2 oQ4e charts cleanly!")
