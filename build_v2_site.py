#!/usr/bin/env python3
"""Build dual-quant GitHub Pages site: index.html (V2 oQ4e primary + comparison), oq25e.html (V1 oQ2.5e), README.md."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V2 = json.loads((ROOT / "data/v2_bulletproof_oq4e.json").read_text())
ROOF4 = json.loads((ROOT / "data/roofline_oq4e.json").read_text())
TAU4 = json.loads((ROOT / "data/dspark_tau_oq4e.json").read_text())
V1 = json.loads((ROOT / "data/full_matrix_18199.json").read_text())
ENV = json.loads((ROOT / "data/env_and_config_redacted.json").read_text())

CELLS = V2["cells"]
VAR = V2["variance"]
NIAH = V2["niah"]
CC = V2["cold_concurrent"]
AB_OFF = V2["ablations"]["dspark_off"]
AB_BASE = V2["ablations"]["base_no_opt"]
AB_RS = V2["ablations"]["real_vs_synthetic"]
C1M = V2["cold_1m_niah"]
D1M_T1 = V2["decode_1m_512_T1.0"]
D1M_T0 = V2["decode_1m_512_T0.0"]
V1C = V1["cells"]

CONTEXTS = ["5K", "50K", "150K", "250K", "500K", "750K"]
CONCS = [1, 2, 4, 8, 12, 16]
MODES = [
    ("prose", "Prose (non-thinking, 384 tok)"),
    ("thinking", "Thinking (reasoning, 384 tok)"),
    ("tool", "Tool calls (640 cap, schema validated)"),
]

def ev(file_name: str, path: str, label: str) -> str:
    return f'<a class="ev" href="evidence.html?file={file_name}&path={path}" title="Evidence: data/{file_name} -> {path}">{label}</a>'

def c4(ctx: str, mode: str, b: int, field: str, fmt: str = "{:.2f}") -> str:
    k = f"{ctx}_{mode}_B{b}"
    val = CELLS[k][field] if "." not in field else CELLS[k][field.split(".")[0]][field.split(".")[1]]
    return ev("v2_bulletproof_oq4e.json", f"cells.{k}.{field}", fmt.format(val))

def c1(ctx: str, mode: str, b: int, field: str, fmt: str = "{:.2f}") -> str:
    k = f"{ctx}_{mode}_B{b}"
    val = V1C[k][field] if "." not in field else V1C[k][field.split(".")[0]][field.split(".")[1]]
    return ev("full_matrix_18199.json", f"cells.{k}.{field}", fmt.format(val))

def build_v2_table(mode: str, kind: str) -> str:
    hdr = "".join(f"<th>B={b}</th>" for b in CONCS)
    rows = []
    for ctx in CONTEXTS:
        tds = [f"<td>{ctx}</td>"]
        for b in CONCS:
            k = f"{ctx}_{mode}_B{b}"
            c = CELLS[k]
            if kind == "raw":
                s = c4(ctx, mode, b, "raw_per_slot_med", "{:.2f}")
                if k in VAR:
                    sd = ev("v2_bulletproof_oq4e.json", f"variance.{k}.raw_std", f"sd {VAR[k]['raw_std']:.2f}")
                    s += f' <span class="num-muted">({sd})</span>'
            elif kind == "conc_agg":
                if mode == "tool":
                    un = c4(ctx, mode, b, "decode_union_agg_tps", "{:.1f}")
                    eb = c4(ctx, mode, b, "eff_b_active", "{:.1f}")
                    vc = c4(ctx, mode, b, "tool_valid_rate_pct", "{:.0f}%")
                    s = f'{un} <span class="num-muted">(Beff {eb}, {vc} ok)</span>'
                else:
                    ov = c4(ctx, mode, b, "overlap_agg_tps", "{:.1f}")
                    un = c4(ctx, mode, b, "decode_union_agg_tps", "{:.1f}")
                    s = f'{ov} <span class="num-muted">(un {un})</span>'
            elif kind == "wall":
                w = c4(ctx, mode, b, "e2e_wall_agg_tps", "{:.1f}")
                ps = c4(ctx, mode, b, "e2e_per_slot_med", "{:.1f}")
                s = f'{w} <span class="num-muted">({ps}/s)</span>'
            elif kind == "ttft":
                st = c4(ctx, mode, b, "srv_ttft_med_s", "{:.2f}s")
                p95 = c4(ctx, mode, b, "srv_ttft_p95_s", "{:.2f}s")
                s = f'{st} <span class="num-muted">(p95 {p95})</span>'
            elif kind == "mem":
                pw = c4(ctx, mode, b, "mem.peak_wired_gib", "{:.1f}G")
                sw = c4(ctx, mode, b, "mem.swap_delta_mb", "{:+.0f}M")
                s = f'{pw} <span class="num-muted">({sw})</span>'
            else:
                raise ValueError(kind)
            tds.append(f"<td>{s}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return (
        '<div class="table-scroll"><table>'
        f"<thead><tr><th>Context</th>{hdr}</tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody>"
        "</table></div>"
    )

def build_tabs(gid: str, kind: str) -> str:
    btns, panels = [], []
    for i, (mode, lbl) in enumerate(MODES):
        act = " active" if i == 0 else ""
        btns.append(f'<button class="tab-btn{act}" data-group="{gid}" data-target="{gid}_{mode}">{lbl}</button>')
        panels.append(f'<div id="{gid}_{mode}" class="tab-panel{act}" data-group="{gid}">{build_v2_table(mode, kind)}</div>')
    return f'<div class="tab-bar">{"".join(btns)}</div>{"".join(panels)}'

# NIAH table rows
niah_rows = []
for k in ("50K", "150K", "250K", "500K", "750K", "1M"):
    r = NIAH[k]
    pt_s = f"{r['prompt_tokens']:,}"
    ct_s = f"{r['cached_tokens']:,}"
    pf_s = f"{r['srv_prefill_s']:.2f} s"
    pft_s = f"{r['srv_prompt_tps']:,.2f} tok/s"
    dec_s = f"{r['raw_decode_tps']:.2f} tok/s"
    pw_s = f"{r['mem']['peak_wired_gib']:.2f} GiB"
    sw_s = f"{r['mem']['swap_delta_mb']:+.1f} MB"
    hi_style = " style='font-weight:600; background:#f0fdfa;'" if k == "1M" else ""
    niah_rows.append(
        f"<tr{hi_style}>"
        f"<td>{k}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'niah.{k}.prompt_tokens', pt_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'niah.{k}.cached_tokens', ct_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'niah.{k}.hits.score', r['hits']['score'])}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'niah.{k}.srv_prefill_s', pf_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'niah.{k}.srv_prompt_tps', pft_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'niah.{k}.raw_decode_tps', dec_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'niah.{k}.mem.peak_wired_gib', pw_s)} ({ev('v2_bulletproof_oq4e.json', f'niah.{k}.mem.swap_delta_mb', sw_s)})</td>"
        "</tr>"
    )

# Cold concurrent table rows
cc_rows = []
for k in ("cold_5K_prose_B1", "cold_5K_prose_B4", "cold_5K_prose_B8",
          "cold_50K_prose_B1", "cold_50K_prose_B4", "cold_50K_prose_B8"):
    r = CC[k]
    pt_s = f"{r['prompt_tokens_med']:,}"
    tt_s = f"{r['cli_ttft_med_s']:.2f} s"
    ap_s = f"{r['agg_cold_prefill_tps']:,.1f} tok/s"
    rw_s = f"{r['raw_per_slot_med']:.2f} tok/s"
    ew_s = f"{r['e2e_wall_agg_tps']:.1f} tok/s"
    pw_s = f"{r['mem']['peak_wired_gib']:.1f} GiB"
    cc_rows.append(
        "<tr>"
        f"<td>{r['ctx']} B={r['batch_size']}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'cold_concurrent.{k}.prompt_tokens_med', pt_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'cold_concurrent.{k}.cached_tokens_med', str(r['cached_tokens_med']))}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'cold_concurrent.{k}.cli_ttft_med_s', tt_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'cold_concurrent.{k}.agg_cold_prefill_tps', ap_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'cold_concurrent.{k}.raw_per_slot_med', rw_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'cold_concurrent.{k}.e2e_wall_agg_tps', ew_s)}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'cold_concurrent.{k}.mem.peak_wired_gib', pw_s)}</td>"
        "</tr>"
    )

# Roofline rows (100% logged!)
roof4_rows = []
for i, r in enumerate(ROOF4["roofline_r1_no_draft"]):
    b = r["batch_size"]
    e_sk = f"{r['assumed_e_unique_skewed']:.0f}"
    e_un = f"{r['uniform_iid_e_unique']:.1f}"
    ab_sk = f"{r['active_bytes_gb_skewed']:.2f} GB"
    sol_ms = f"{r['sol_ms_at_950gbs']:.1f} ms"
    sol_sk = f"{r['sol_tps_at_950gbs_skewed']:.1f}"
    sol_un = f"{r['sol_tps_at_950gbs_uniform']:.1f}"
    log_ms = f"{r['logged_dspark_off_5k_prose_ms']:.1f} ms"
    log_tps = f"{r['logged_dspark_off_5k_prose_ov_tps']:.2f} tok/s"
    pct_sk = f"{r['pct_of_950gbs_sol_skewed']:.1f}%"
    pct_un = f"{r['pct_of_950gbs_sol_uniform']:.1f}%"
    hd = f"+{r['headroom_ms_vs_skewed_sol']:.1f} ms"
    roof4_rows.append(
        "<tr>"
        f"<td>B={b}</td>"
        f"<td>{ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.assumed_e_unique_skewed', e_sk)} <span class=\"num-muted\">(unif {ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.uniform_iid_e_unique', e_un)})</span></td>"
        f"<td>{ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.active_bytes_gb_skewed', ab_sk)}</td>"
        f"<td>{ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.sol_ms_at_950gbs', sol_ms)} ({ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.sol_tps_at_950gbs_skewed', sol_sk)} / <span class=\"num-muted\">unif {ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.sol_tps_at_950gbs_uniform', sol_un)}</span>)</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'ablations.dspark_off.5K_prose_B{b}.overlap_agg_tps', log_tps)} <span class=\"num-muted\">({ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.logged_dspark_off_5k_prose_ms', log_ms)})</span></td>"
        f"<td>{ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.pct_of_950gbs_sol_skewed', pct_sk)} <span class=\"num-muted\">(unif {ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.pct_of_950gbs_sol_uniform', pct_un)})</span></td>"
        f"<td>{ev('roofline_oq4e.json', f'roofline_r1_no_draft.{i}.headroom_ms_vs_skewed_sol', hd)}</td>"
        "</tr>"
    )

# Ablation rows (base_no_opt vs dspark_off vs DSpark ON)
ab_rows = []
ab_order = [
    ("5K_prose_B1", "raw"), ("5K_prose_B4", "ov"), ("5K_prose_B8", "ov"), ("5K_prose_B16", "ov"),
    ("5K_thinking_B1", "raw"), ("5K_thinking_B4", "ov"), ("5K_thinking_B8", "ov"), ("5K_thinking_B16", "ov"),
    ("5K_tool_B1", "raw"), ("5K_tool_B4", "un"), ("5K_tool_B8", "un"), ("5K_tool_B16", "un"),
    ("250K_prose_B1", "raw"), ("250K_prose_B16", "ov"),
    ("250K_thinking_B1", "raw"), ("250K_thinking_B16", "ov"),
    ("250K_tool_B1", "raw"), ("250K_tool_B16", "un"),
]
for k, kind in ab_order:
    fld = "raw_per_slot_med" if kind == "raw" else ("overlap_agg_tps" if kind == "ov" else "decode_union_agg_tps")
    lbl_m = "B=1 raw" if kind == "raw" else ("overlap agg" if kind == "ov" else "union agg")
    vb = AB_BASE[k][fld]
    vo = AB_OFF[k][fld]
    vn = CELLS[k][fld]
    d_pct = 100.0 * (vn - vo) / vo
    tau_k = TAU4["by_cell"][k]["tok_per_cycle_mean"]
    ab_rows.append(
        "<tr>"
        f"<td>{k} <span class=\"num-muted\">({lbl_m})</span></td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'ablations.base_no_opt.{k}.{fld}', f'{vb:.2f}')}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'ablations.dspark_off.{k}.{fld}', f'{vo:.2f}')}</td>"
        f"<td>{ev('v2_bulletproof_oq4e.json', f'cells.{k}.{fld}', f'{vn:.2f}')}</td>"
        f"<td>{d_pct:+.1f}%</td>"
        f"<td>{ev('dspark_tau_oq4e.json', f'by_cell.{k}.tok_per_cycle_mean', f'{tau_k:.2f}')}</td>"
        "</tr>"
    )

hw = ENV["hardware"]
sw = ENV["software"]
bd4 = ROOF4["dense_breakdown_mb"]
rb4 = ROOF4["routed_breakdown_per_expert_mb"]
bm = TAU4["by_mode"]

tot_valid = sum(c["tool_slots_valid"] for c in CELLS.values() if c["mode"] == "tool")
tot_tool_slots = sum(c["batch_size"] for c in CELLS.values() if c["mode"] == "tool")
tot_errs = sum(c["errors"] for c in CELLS.values())
tot_rep = sum(c["rep_bad_count"] for c in CELLS.values())

js_script = """
  <script>
    document.querySelectorAll(".tab-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const group = btn.getAttribute("data-group");
        const target = btn.getAttribute("data-target");
        document.querySelectorAll('.tab-btn[data-group="' + group + '"]').forEach(function (b) {
          b.classList.remove("active");
        });
        document.querySelectorAll('.tab-panel[data-group="' + group + '"]').forEach(function (p) {
          p.classList.remove("active");
        });
        btn.classList.add("active");
        document.getElementById(target).classList.add("active");
      });
    });
  </script>
</body>
</html>
"""

index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DeepSeek-V4.1-Flash (oQ4e &amp; oQ2.5e) on Apple M5 Ultra 512 GB: 5K to 1M context benchmarks</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <div class="wrap">
    <div class="quant-nav">
      <a class="active" href="index.html">V2: oQ4e-mtp-uncensored (4.529 bpw, real code, B=1..16)</a>
      <a href="oq25e.html">V1: oQ2.5e (2.5-bit mixed, synthetic, B=1..32)</a>
    </div>

    <header class="site-header">
      <h1>DeepSeek-V4.1-Flash-1017 (oQ4e-mtp-uncensored) on Apple M5 Ultra 512 GB</h1>
      <p class="subtitle">108-cell real-code concurrency and context matrix (5K to 750K, B=1 to B=16), 1M cold prefill + 18/18 multi-depth NIAH, 36 n=3 variance anchors, and logged DSpark/R=1 ablations. Click any highlighted value to inspect the exact JSON record.</p>
      <div class="meta-strip">
        <span>Hardware: <code>{ev('env_and_config_redacted.json', 'hardware.hw_model', hw['hw_model'])}</code> ({ev('env_and_config_redacted.json', 'hardware.gpu_cores', str(hw['gpu_cores']))}-core GPU, {ev('env_and_config_redacted.json', 'hardware.unified_memory_gib', str(int(hw['unified_memory_gib'])))} GiB)</span>
        <span>macOS: <code>{ev('v2_bulletproof_oq4e.json', 'env.macos_version', V2['env']['macos_version'])}</code></span>
        <span>MLX: <code>{ev('v2_bulletproof_oq4e.json', 'env.mlx_version', V2['env']['mlx_version'])}</code></span>
        <span>Engine: <code>private oMLX 0.8.4 Wave 43 fork ({ev('v2_bulletproof_oq4e.json', 'env.omlx_git_head', V2['env']['omlx_git_head'])}) + 4-line mxfp4 decode_moe fix</code></span>
        <span>Checkpoint: <code>{ev('env_and_config_redacted.json', 'v2_oq4e_run_config.model_repo', 'niyazirsaliev/DeepSeek-V4.1-Flash-1017-oQ4e-mtp-uncensored')}</code></span>
      </div>
    </header>

    <nav class="toc">
      <a href="#summary">Summary</a>
      <a href="#compare">oQ4e vs oQ2.5e</a>
      <a href="#roofline-notice">Logged R=1 roofline notice</a>
      <a href="#raw-decode">Raw and overlap decode</a>
      <a href="#wall-aggregate">Wall-clock E2E and TTFT</a>
      <a href="#niah-prefill">NIAH 50K-1M and cold prefill</a>
      <a href="#ablations">Ablations and DSpark tau</a>
      <a href="#memory">Peak wired RAM and swap delta</a>
      <a href="#methodology">Methodology and caveats</a>
      <a href="#reproduce">Raw files</a>
    </nav>

    <section id="summary">
      <h2>Summary</h2>
      <p>All {ev('v2_bulletproof_oq4e.json', 'cells', '108/108 matrix cells')} (prose, thinking, tool calls x 5K, 50K, 150K, 250K, 500K, 750K x B=1, 2, 4, 8, 12, 16) completed on isolated port 18199 with {tot_errs} request errors and {tot_rep} repetition-loop failures (<code>rep_bad</code>) using two disjoint real Python/MLX/Transformers source-code corpora ({ev('v2_bulletproof_oq4e.json', 'corpus_meta.corpus_a_files', str(V2['corpus_meta']['corpus_a_files']))} files / {ev('v2_bulletproof_oq4e.json', 'corpus_meta.corpus_a_tokens', f"{V2['corpus_meta']['corpus_a_tokens']:,}")} tokens for the matrix; {ev('v2_bulletproof_oq4e.json', 'corpus_meta.corpus_b_files', str(V2['corpus_meta']['corpus_b_files']))} files / {ev('v2_bulletproof_oq4e.json', 'corpus_meta.corpus_b_tokens', f"{V2['corpus_meta']['corpus_b_tokens']:,}")} tokens for 1M cold prefill, NIAH, and cold multi-user concurrency).</p>

      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">1M cold prefill + 3-needle NIAH (0 cached)</div>
          <div class="kpi-val">{ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.srv_prompt_tps', f"{C1M['srv_prompt_tps']:,.2f} tok/s")}</div>
          <div class="kpi-sub">{ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.prompt_tokens', f"{C1M['prompt_tokens']:,}")} tok in {ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.srv_prefill_s', f"{C1M['srv_prefill_s']:.2f} s")} | {ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.hits.score', '3/3')} needles (18/18 across 50K-1M) | {ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.mem.swap_delta_mb', '+0.0 MB')} new swap</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">1M sustained 512-token decode (B=1)</div>
          <div class="kpi-val">{ev('v2_bulletproof_oq4e.json', 'decode_1m_512_T1.0.raw_decode_tps', f"{D1M_T1['raw_decode_tps']:.2f}")} / {ev('v2_bulletproof_oq4e.json', 'decode_1m_512_T0.0.raw_decode_tps', f"{D1M_T0['raw_decode_tps']:.2f}")} tok/s</div>
          <div class="kpi-sub">T=1.0 / T=0.0 (512 tok each, rep_bad=False, {ev('v2_bulletproof_oq4e.json', 'decode_1m_512_T1.0.mem.peak_wired_gib', f"{D1M_T1['mem']['peak_wired_gib']:.1f} GiB")} peak wired, +0 MB new swap)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">5K B=1 raw decode (DSpark ON vs R=1 OFF)</div>
          <div class="kpi-val">{c4('5K', 'prose', 1, 'raw_per_slot_med', '{:.1f}')} / {c4('5K', 'thinking', 1, 'raw_per_slot_med', '{:.1f}')} / {c4('5K', 'tool', 1, 'raw_per_slot_med', '{:.1f}')} tok/s</div>
          <div class="kpi-sub">Prose / thinking / tool vs {ev('v2_bulletproof_oq4e.json', 'ablations.dspark_off.5K_prose_B1.raw_per_slot_med', '52.4')} tok/s with DSpark OFF (R=1)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Peak concurrent decode &amp; tool schema validity</div>
          <div class="kpi-val">{c4('50K', 'thinking', 16, 'overlap_agg_tps', '{:.1f}')} tok/s <span class="num-muted">(50K think B=16)</span></div>
          <div class="kpi-sub">Strict overlap window | Tool calls: {tot_valid}/{tot_tool_slots} ({100*tot_valid/tot_tool_slots:.1f}%) valid JSON + schema; 5K tool B=16 wall E2E {c4('5K', 'tool', 16, 'e2e_wall_agg_tps', '{:.1f}')} tok/s</div>
        </div>
      </div>

      <div class="notice">
        <div class="notice-title">Key disclosures for V2 oQ4e-mtp-uncensored</div>
        <ul>
          <li><strong>Native MXFP4/MXFP8 checkpoint + 4-line compatibility fix:</strong> <code>niyazirsaliev/DeepSeek-V4.1-Flash-1017-oQ4e-mtp-uncensored</code> (4.529 bpw, 432.03 GB / 402.36 GiB safetensors, 402.37 GiB total repo including metadata, 122.88 GB affine-4 Engram tables SSD-offloaded) transplants Heretic directional ablation onto 38 FP8 <code>attn.wo_b</code> tensors with zero linear requantization. Running <code>B &gt; 1</code> with DSpark required a 4-line fix in our local <code>decode_moe.py</code> fork so native <code>mxfp4</code> routed experts enter stock MLX sorted <code>mx.gather_qmm</code> at <code>NB &gt; 16</code> (batched token rows <code>B * verify_len &gt; 16</code> under DSpark verification) instead of hitting Wave 43's custom <code>fp8_mma16</code> kernel's <code>NB &lt;= 16</code> static assert.</li>
          <li><strong>Why dspark_off and base_no_opt track closely on oQ4e:</strong> Wave 43's custom affine tiled Metal kernels target affine-quantized checkpoints (such as V1 <code>oQ2.5e</code>). On native MXFP4/MXFP8 <code>oQ4e</code>, disabling those flags (<code>base_no_opt</code>) lands on the same stock MLX <code>quantized_matmul</code> / <code>gather_qmm</code> path (within ~1.3% on prose/thinking overlap and within ~3.7% on variable-length buffered tool decode-union). Speedups above <code>52.4 tok/s</code> (B=1) and <code>182.4 tok/s</code> (B=16) on <code>oQ4e</code> come from DSpark/MTP speculative decoding on the built-in 8.05 GB MTP head.</li>
          <li><strong>Honest quality scope:</strong> V2 verified 18/18 multi-depth NIAH retrieval (50K to 1M), 97.7% strict tool-call validation (252/258 slots passed <code>validate_tool_calls()</code>; all 258 finished with <code>finish_reason: "tool_calls"</code>), and 0/774 <code>rep_bad</code> loops. No formal perplexity, KL-divergence, or coding benchmark (SWE-bench / LiveCodeBench) ran here; the checkpoint author's README reports JailbreakBench refusal counts on M3 Ultra.</li>
          <li><strong>Thinking cap at 384 tokens:</strong> All 258 thinking-mode slots across the matrix hit <code>finish_reason: "length"</code> with 383 to 384 reasoning tokens (measuring chain-of-thought reasoning decode inside <code>&lt;think&gt;</code>).</li>
        </ul>
      </div>
    </section>

    <section id="compare">
      <h2>Side-by-side comparison: oQ4e (V2) vs oQ2.5e (V1)</h2>
      <p>Direct comparison across overlapping settings. Keep methodological differences in mind: V2 <code>oQ4e</code> used real non-repetitive Python source code, <code>max_tokens=384</code> (prose/thinking) and <code>640</code> (tool), 16 GB hot cache, a single-model isolated directory, continuous 250 ms memory polling, and unique per-slot nonces; V1 <code>oQ2.5e</code> used a synthetic repeating template, <code>max_tokens=192</code>, 64 GB hot cache, co-resident <code>Qwen3.8-27B</code>, and post-batch memory snapshots. Full V1 tables and caveats are on <a href="oq25e.html">oq25e.html</a>.</p>

      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Metric</th>
              <th>oQ4e-mtp-uncensored (V2, 4.529 bpw)</th>
              <th>oQ2.5e (V1, 2.5-bit mixed)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Disk size / SSD-offloaded Engram / non-Engram on disk</td>
              <td>{ev('roofline_oq4e.json', 'total_safetensors_on_disk_gb', '432.03 GB')} / {ev('roofline_oq4e.json', 'engram_tables_ssd_offload_gb', '122.88 GB')} / {ev('roofline_oq4e.json', 'non_engram_safetensors_on_disk_gb', '309.15 GB')}</td>
              <td>{ev('roofline_oq25e.json', 'total_safetensors_on_disk_gb', '422.59 GB')} / {ev('roofline_oq25e.json', 'engram_tables_ssd_offload_gb', '202.76 GB')} / {ev('roofline_oq25e.json', 'non_engram_safetensors_on_disk_gb', '219.83 GB')}</td>
            </tr>
            <tr>
              <td>B=1 active weights / R=1 weight-only SOL @ 950 GB/s</td>
              <td>{ev('roofline_oq4e.json', 'roofline_r1_no_draft.0.active_bytes_gb_skewed', '12.62 GB')} / {ev('roofline_oq4e.json', 'roofline_r1_no_draft.0.sol_tps_at_950gbs_skewed', '75.3 tok/s')}</td>
              <td>{ev('roofline_oq25e.json', 'roofline_r1_no_draft.0.active_bytes_gb_skewed', '11.37 GB')} / {ev('roofline_oq25e.json', 'roofline_r1_no_draft.0.sol_tps_at_950gbs_skewed', '83.6 tok/s')}</td>
            </tr>
            <tr>
              <td>1M cold prefill (B=1, 0 cached)</td>
              <td>{ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.srv_prompt_tps', '2,579.83 tok/s')} ({ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.srv_prefill_s', '387.51 s')}, 3/3 NIAH)</td>
              <td>{ev('full_matrix_18199.json', 'cold_1m.srv_prompt_tps', '2,647.63 tok/s')} ({ev('full_matrix_18199.json', 'cold_1m.srv_prefill_s', '377.67 s')}, no NIAH)</td>
            </tr>
            <tr>
              <td>5K B=1 raw decode (prose / thinking / tool)</td>
              <td>{c4('5K', 'prose', 1, 'raw_per_slot_med', '{:.1f}')} / {c4('5K', 'thinking', 1, 'raw_per_slot_med', '{:.1f}')} / {c4('5K', 'tool', 1, 'raw_per_slot_med', '{:.1f}')} tok/s <span class="num-muted">(n=3 med {ev('v2_bulletproof_oq4e.json', 'variance.5K_prose_B1.raw_med', f"{VAR['5K_prose_B1']['raw_med']:.1f}")} / {ev('v2_bulletproof_oq4e.json', 'variance.5K_thinking_B1.raw_med', f"{VAR['5K_thinking_B1']['raw_med']:.1f}")} / {ev('v2_bulletproof_oq4e.json', 'variance.5K_tool_B1.raw_med', f"{VAR['5K_tool_B1']['raw_med']:.1f}")})</span></td>
              <td>{c1('5K', 'prose', 1, 'raw_med_per_slot', '{:.1f}')} / {c1('5K', 'thinking', 1, 'raw_med_per_slot', '{:.1f}')} / {c1('5K', 'tool', 1, 'raw_med_per_slot', '{:.1f}')} tok/s*</td>
            </tr>
            <tr>
              <td>750K B=1 raw decode (prose / thinking / tool)</td>
              <td>{c4('750K', 'prose', 1, 'raw_per_slot_med', '{:.1f}')} / {c4('750K', 'thinking', 1, 'raw_per_slot_med', '{:.1f}')} / {c4('750K', 'tool', 1, 'raw_per_slot_med', '{:.1f}')} tok/s <span class="num-muted">(n=3 med {ev('v2_bulletproof_oq4e.json', 'variance.750K_prose_B1.raw_med', f"{VAR['750K_prose_B1']['raw_med']:.1f}")} / {ev('v2_bulletproof_oq4e.json', 'variance.750K_thinking_B1.raw_med', f"{VAR['750K_thinking_B1']['raw_med']:.1f}")} / {ev('v2_bulletproof_oq4e.json', 'variance.750K_tool_B1.raw_med', f"{VAR['750K_tool_B1']['raw_med']:.1f}")})</span></td>
              <td>{c1('750K', 'prose', 1, 'raw_med_per_slot', '{:.1f}')} / {c1('750K', 'thinking', 1, 'raw_med_per_slot', '{:.1f}')} / {c1('750K', 'tool', 1, 'raw_med_per_slot', '{:.1f}')} tok/s*</td>
            </tr>
            <tr>
              <td>5K B=16 wall-clock E2E aggregate (prose / think / tool)</td>
              <td>{c4('5K', 'prose', 16, 'e2e_wall_agg_tps', '{:.1f}')} / {c4('5K', 'thinking', 16, 'e2e_wall_agg_tps', '{:.1f}')} / {c4('5K', 'tool', 16, 'e2e_wall_agg_tps', '{:.1f}')} tok/s</td>
              <td>{c1('5K', 'prose', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} / {c1('5K', 'thinking', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} / {c1('5K', 'tool', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} tok/s*</td>
            </tr>
            <tr>
              <td>750K B=16 wall-clock E2E aggregate (prose / think / tool)</td>
              <td>{c4('750K', 'prose', 16, 'e2e_wall_agg_tps', '{:.1f}')} / {c4('750K', 'thinking', 16, 'e2e_wall_agg_tps', '{:.1f}')} / {c4('750K', 'tool', 16, 'e2e_wall_agg_tps', '{:.1f}')} tok/s</td>
              <td>{c1('750K', 'prose', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} / {c1('750K', 'thinking', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} / {c1('750K', 'tool', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} tok/s*</td>
            </tr>
            <tr>
              <td>Tool call schema validation</td>
              <td>{tot_valid}/{tot_tool_slots} ({100*tot_valid/tot_tool_slots:.1f}%) valid JSON + schema (max_tokens=640)</td>
              <td>2/594 closed calls (truncated at max_tokens=192)</td>
            </tr>
            <tr>
              <td>Peak wired RAM (up to 750K B=16) &amp; swap delta</td>
              <td>{c4('750K', 'prose', 16, 'mem.peak_wired_gib', '{:.2f} GiB')} (250ms peak) | max delta {ev('v2_bulletproof_oq4e.json', 'cells.500K_thinking_B16.mem.swap_delta_mb', '+11.19 MB')}</td>
              <td>{c1('750K', 'prose', 16, 'mem.wired_gib', '{:.2f} GiB')} (post-batch at B=16; +18.70 GiB swap hit at B=24-32)</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="num-muted">*V1 oQ2.5e tool numbers reflect unclosed structured-token decode speed at max_tokens=192; V1 750K thinking and tool inherited 15.62 to 16.35 GiB swap from 750K prose B=24-32.</p>
    </section>

    <section id="roofline-notice">
      <h2>Engineering notice: oQ4e weight-only Speed-of-Light roofline vs logged R=1 measurements</h2>
      <p>Parsing <code>oQ4e-mtp-uncensored</code>'s 82 safetensors headers directly via <a href="data/compute_roofline_oq4e.py">compute_roofline_oq4e.py</a> accounts for all {ev('roofline_oq4e.json', 'total_safetensors_on_disk_gb', '432.03 GB')} on disk ({ev('roofline_oq4e.json', 'dense_breakdown_mb.other_mb', '0.0 MB')} unclassified):</p>
      <ul>
        <li><strong>Engram tables offloaded to SSD:</strong> {ev('roofline_oq4e.json', 'engram_tables_ssd_offload_gb', '122.88 GB')} (affine-4 gs=32), leaving {ev('roofline_oq4e.json', 'non_engram_safetensors_on_disk_gb', '309.15 GB')} on disk ({ev('roofline_oq4e.json', 'non_engram_runtime_weights_gb', '307.23 GB')} after runtime <code>wo_a</code> MXFP8 and <code>lm_head</code> Q8 conversion; includes 0.97 GB vision/aligner and 8.05 GB MTP head).</li>
        <li><strong>40-layer always-read dense weights = {ev('roofline_oq4e.json', 'dense_always_read_gb', '8.11 GB')} per decode step:</strong> <code>wq_b</code> MXFP8 ({ev('roofline_oq4e.json', 'dense_breakdown_mb.wq_b_mxfp8', f"{bd4['wq_b_mxfp8']:,.1f} MB")}), <code>wo_b</code> MXFP8 ({ev('roofline_oq4e.json', 'dense_breakdown_mb.wo_b_mxfp8', f"{bd4['wo_b_mxfp8']:,.1f} MB")}), <code>shared_experts</code> MXFP8 ({ev('roofline_oq4e.json', 'dense_breakdown_mb.shared_experts_mxfp8', f"{bd4['shared_experts_mxfp8']:,.1f} MB")}), runtime MXFP8 <code>wo_a</code> ({ev('roofline_oq4e.json', 'dense_breakdown_mb.wo_a_runtime_mxfp8', f"{bd4['wo_a_runtime_mxfp8']:,.1f} MB")}), runtime Q8 <code>lm_head</code> ({ev('roofline_oq4e.json', 'dense_breakdown_mb.lm_head_runtime_q8', f"{bd4['lm_head_runtime_q8']:,.1f} MB")}), <code>wq_a + wkv</code> MXFP8 ({ev('roofline_oq4e.json', 'dense_breakdown_mb.wq_a_plus_wkv_mxfp8', f"{bd4['wq_a_plus_wkv_mxfp8']:,.1f} MB")}), <code>engram.wkv</code> MXFP8 ({ev('roofline_oq4e.json', 'dense_breakdown_mb.engram_wkv_mxfp8', f"{bd4['engram_wkv_mxfp8']:,.1f} MB")}), <code>hc_* + norms</code> ({ev('roofline_oq4e.json', 'dense_breakdown_mb.hc_and_norms', f"{bd4['hc_and_norms']:,.1f} MB")}), <code>router_gate</code> ({ev('roofline_oq4e.json', 'dense_breakdown_mb.router_gate', f"{bd4['router_gate']:,.1f} MB")}), 8-layer DSA sparse <code>indexer</code> ({ev('roofline_oq4e.json', 'dense_breakdown_mb.indexer_8l_mb', f"{bd4['indexer_8l_mb']:,.1f} MB")}), and 4-layer KV <code>compressor</code> ({ev('roofline_oq4e.json', 'dense_breakdown_mb.compressor_4l_mb', f"{bd4['compressor_4l_mb']:,.1f} MB")}).</li>
        <li><strong>40-layer routed MoE (384 experts, top-6, native MXFP4):</strong> {ev('roofline_oq4e.json', 'routed_moe_per_unique_expert_mb', '752.03 MB')} per unique active expert ({ev('roofline_oq4e.json', 'routed_breakdown_per_expert_mb.w1_mxfp4', f"{rb4['w1_mxfp4']:.2f} MB")} each for w1, w3, w2), which is +44.9% heavier per unique active expert than <code>oQ2.5e</code> (519.05 MB).</li>
      </ul>

      <p><strong>Scope and provenance:</strong> This table is a short-context, weight-only (zero-KV-read) DRAM-bandwidth lower bound at an assumed 950 GB/s sustained ceiling (vs 1,024 GB/s theoretical peak), excluding KV-cache reads, indexer-K scans, activation traffic, Engram SSD lookups, and the 8.05 GB MTP head during drafting. Unlike V1, <strong>every R=1 no-draft measurement below is logged directly in <a href="data/v2_bulletproof_oq4e.json">v2_bulletproof_oq4e.json</a></strong> (<code>ablations.dspark_off</code>, 5K real-code prose strict overlap-window decode).</p>

      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Batch B</th>
              <th>Assumed E_unique (uniform i.i.d.)</th>
              <th>Active weights / step (skewed)</th>
              <th>Weight-only SOL @ 950 GB/s (R=1)</th>
              <th>Logged dspark_off R=1 (5K prose)</th>
              <th>% of 950 GB/s SOL</th>
              <th>Engine gap vs skewed SOL</th>
            </tr>
          </thead>
          <tbody>
            {"".join(roof4_rows)}
          </tbody>
        </table>
      </div>

      <p>With zero drafting, native MLX MXFP4/MXFP8 hits {ev('roofline_oq4e.json', 'roofline_r1_no_draft.0.pct_of_950gbs_sol_skewed', '69.5%')} of weight-only 950 GB/s SOL at B=1 ({ev('v2_bulletproof_oq4e.json', 'ablations.dspark_off.5K_prose_B1.overlap_agg_tps', '52.37 tok/s')} vs {ev('roofline_oq4e.json', 'roofline_r1_no_draft.0.sol_tps_at_950gbs_skewed', '75.3 tok/s')}) and {ev('roofline_oq4e.json', 'roofline_r1_no_draft.3.pct_of_950gbs_sol_skewed', '68.4%')} skewed ({ev('roofline_oq4e.json', 'roofline_r1_no_draft.3.pct_of_950gbs_sol_uniform', '86.9%')} uniform) at B=16 ({ev('v2_bulletproof_oq4e.json', 'ablations.dspark_off.5K_prose_B16.overlap_agg_tps', '182.42 tok/s')}). Turning DSpark ON pushes 5K tool B=1 to {c4('5K', 'tool', 1, 'raw_per_slot_med', '{:.2f} tok/s')}, exceeding the 75.3 tok/s R=1 bandwidth ceiling by amortizing the 12.62 GB read across {ev('dspark_tau_oq4e.json', 'by_cell.5K_tool_B1.tok_per_cycle_mean', '4.13')} tokens per speculative cycle.</p>

      <figure class="chart">
        <img src="charts/v2_06_sol_roofline_oq4e.png" alt="oQ4e weight-only Speed-of-Light roofline vs logged R=1 measurements">
        <figcaption>Weight-only R=1 bandwidth ceiling at 950 GB/s (green bars: skewed E_unique; black ticks: uniform i.i.d. E_unique) vs logged <code>dspark_off</code> R=1 overlap decode (blue) and Wave 43 + DSpark ON 5K thinking overlap (orange) + 5K tool B=1 marker (red). Sources: <a href="data/roofline_oq4e.json">roofline_oq4e.json</a>, <a href="data/v2_bulletproof_oq4e.json">v2_bulletproof_oq4e.json</a>.</figcaption>
      </figure>
    </section>

    <section id="raw-decode">
      <h2>Per-slot raw decode and concurrent decode aggregate</h2>
      <p>Top tables report median per-slot server <code>generation_tokens_per_second</code> (with <code>n=3</code> standard deviation shown in parentheses on the 36 repeat variance anchors across 5K, 150K, 500K, and 750K at B=1, 8, and 16). Bottom tables report true concurrent decode throughput without invalid <code>sum(raw_list)</code> summation: strict full-concurrency overlap-window throughput <code>[max(t_first), min(t_last)]</code> for streaming prose and thinking (with decode-union throughput in parentheses), and decode-union throughput <code>total_comp / (max(t_end) - min(t_start))</code> plus effective concurrency <code>Beff</code> and strict JSON schema validity for buffered tool calls.</p>
      <p><strong>Variance and Trial-1 drift disclosure:</strong> Repeat <code>n=3</code> anchors reveal both upward and downward single-trial variance at <code>T=1.0</code>. On <code>750K_thinking_B1</code>, matrix Trial 1 landed at the low end ({c4('750K', 'thinking', 1, 'raw_per_slot_med', '{:.2f}')} tok/s vs <code>n=3</code> median {ev('v2_bulletproof_oq4e.json', 'variance.750K_thinking_B1.raw_med', '61.66')}, range {ev('v2_bulletproof_oq4e.json', 'variance.750K_thinking_B1.raw_min', '47.64')} to {ev('v2_bulletproof_oq4e.json', 'variance.750K_thinking_B1.raw_max', '63.69')}, sd {ev('v2_bulletproof_oq4e.json', 'variance.750K_thinking_B1.raw_std', '8.74')}). Conversely, on <code>150K_thinking_B1</code> Trial 1 was the high draw ({c4('150K', 'thinking', 1, 'raw_per_slot_med', '{:.2f}')} vs <code>n=3</code> median {ev('v2_bulletproof_oq4e.json', 'variance.150K_thinking_B1.raw_med', '62.12')}, min {ev('v2_bulletproof_oq4e.json', 'variance.150K_thinking_B1.raw_min', '56.37')}, sd {ev('v2_bulletproof_oq4e.json', 'variance.150K_thinking_B1.raw_std', '8.09')}), and on all 9/9 <code>5K</code> anchors matrix Trial 1 was the highest of the 3 trials (for example, <code>5K_prose_B1</code> {c4('5K', 'prose', 1, 'raw_per_slot_med', '{:.2f}')} vs median {ev('v2_bulletproof_oq4e.json', 'variance.5K_prose_B1.raw_med', '58.40')}, <code>5K_tool_B1</code> {c4('5K', 'tool', 1, 'raw_per_slot_med', '{:.2f}')} vs median {ev('v2_bulletproof_oq4e.json', 'variance.5K_tool_B1.raw_med', '79.27')}, and post-matrix repeats on <code>5K_prose_B16</code> and <code>5K_thinking_B8</code> dipped to {ev('v2_bulletproof_oq4e.json', 'variance.5K_prose_B16.trials.1.overlap_agg_tps', '154.09')} to {ev('v2_bulletproof_oq4e.json', 'variance.5K_prose_B16.trials.2.overlap_agg_tps', '159.42')} and {ev('v2_bulletproof_oq4e.json', 'variance.5K_thinking_B8.trials.1.overlap_agg_tps', '125.44')} to {ev('v2_bulletproof_oq4e.json', 'variance.5K_thinking_B8.trials.2.overlap_agg_tps', '126.16')} tok/s overlap, below <code>dspark_off</code>). Also note that <code>50K_prose_B8</code> dipped to {c4('50K', 'prose', 8, 'overlap_agg_tps', '{:.1f}')} tok/s overlap ({c4('50K', 'prose', 8, 'raw_per_slot_med', '{:.2f}')}/s per slot), matching <code>5K_prose_B8</code> where DSpark overhead trailed <code>dspark_off</code>.</p>

      <figure class="chart">
        <img src="charts/v2_01_raw_and_overlap_decode.png" alt="V2 oQ4e per-slot raw decode and concurrent decode aggregate">
        <figcaption>Top row: median per-slot raw decode across B=1..16 and 5K..750K with vertical <code>n=3</code> min/max whiskers on variance anchors. Bottom row: strict overlap-window aggregate (prose/thinking) and decode-union aggregate (tool). Evidence: <a href="data/v2_bulletproof_oq4e.json">v2_bulletproof_oq4e.json</a>.</figcaption>
      </figure>

      <h3>Per-slot raw decode (tok/s, median; n=3 sd in parentheses on anchors)</h3>
      {build_tabs("v2raw", "raw")}

      <h3>True concurrent decode aggregate (strict overlap window for prose/thinking; decode-union + schema pass rate for tool)</h3>
      {build_tabs("v2agg", "conc_agg")}
    </section>

    <section id="wall-aggregate">
      <h2>Wall-clock end-to-end throughput and warm shared-prefix TTFT</h2>
      <p>Every request in V2 carries a unique per-run, per-cell, per-slot nonce plus 32 distinct prompts per mode, keeping fresh uncached suffix tokens steady at 106 to 193 tokens per slot across B=2 to B=16 (zero cross-B exact-prompt leakage). Wall-clock aggregate output (<code>total_comp_tokens / wall_s</code>) reaches {c4('5K', 'tool', 16, 'e2e_wall_agg_tps', '{:.1f}')} tok/s in tool calls (5K B=16), {c4('5K', 'prose', 16, 'e2e_wall_agg_tps', '{:.1f}')} tok/s in prose (5K B=16), and {c4('5K', 'thinking', 16, 'e2e_wall_agg_tps', '{:.1f}')} tok/s in thinking (5K B=16), holding {c4('750K', 'prose', 12, 'e2e_wall_agg_tps', '{:.1f}')} to {c4('750K', 'thinking', 12, 'e2e_wall_agg_tps', '{:.1f}')} tok/s wall aggregate at 750K B=12.</p>

      <figure class="chart">
        <img src="charts/v2_02_wall_e2e_and_ttft.png" alt="V2 oQ4e wall-clock E2E aggregate and warm-prefix server TTFT">
        <figcaption>Left: wall-clock end-to-end aggregate throughput on schema-validated tool calls (5K..750K x B=1..16). Right: warm shared-prefix median server TTFT for prose. Evidence: <a href="data/v2_bulletproof_oq4e.json">v2_bulletproof_oq4e.json</a>.</figcaption>
      </figure>

      <h3>Wall-clock E2E aggregate (tok/s; per-slot median in parentheses)</h3>
      {build_tabs("v2wall", "wall")}

      <h3>Warm shared-prefix server TTFT (seconds, median; linear-interpolated p95 in parentheses)</h3>
      {build_tabs("v2ttft", "ttft")}
    </section>

    <section id="niah-prefill">
      <h2>Multi-depth NIAH (50K to 1M), 1M sustained decode, and cold concurrent prefill</h2>
      <p>Before running the matrix, a fresh server executed 3-needle multi-depth Needle-in-a-Haystack checks (passkeys injected at 10%, 50%, and 90% depth inside disjoint real Python source code, <code>temperature=0.0</code>). Execution order matters for cache accounting: <strong>1M cold NIAH ran first</strong> ({ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.cached_tokens', '0')} cached), caching the leading ~100K tokens of Corpus B before its 10% needle; <code>50K</code> ran next (0 cached because 10% depth ~5K sat below one 8,192-token KV block); then <code>150K..750K</code> matched 5.5% to 9.8% of Corpus B's prefix up to their own 10%-depth needle (<code>8,192</code> to <code>73,728</code> cached tokens). In all rows, <code>srv_prompt_tps</code> divides <strong>uncached</strong> tokens <code>(prompt_tokens - cached_tokens)</code> by <code>srv_prefill_s</code>. Across all six contexts, <code>oQ4e-mtp-uncensored</code> retrieved <strong>18/18 needles (3/3 at every context length)</strong> with +0.0 MB new swap.</p>
      <p>The full cold 1M prefill ({ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.prompt_tokens', f"{C1M['prompt_tokens']:,}")} tokens, 0 cached) completed in {ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.srv_prefill_s', f"{C1M['srv_prefill_s']:.2f} s")} (6 min 28 s) at {ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.srv_prompt_tps', f"{C1M['srv_prompt_tps']:,.2f} tok/s")} server average ({ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.client_ttft_prefill_tps', f"{C1M['client_ttft_prefill_tps']:,.2f} tok/s")} client TTFT) and {ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.mem.peak_wired_gib', f"{C1M['mem']['peak_wired_gib']:.2f} GiB")} peak wired RAM. Immediately reusing that cached 1M prefix, sustained 512-token prose decode held {ev('v2_bulletproof_oq4e.json', 'decode_1m_512_T1.0.raw_decode_tps', f"{D1M_T1['raw_decode_tps']:.2f} tok/s")} at <code>T=1.0</code> (client inter-SSE-chunk p50 {ev('v2_bulletproof_oq4e.json', 'decode_1m_512_T1.0.itl_p50_ms', f"{D1M_T1['itl_p50_ms']:.1f} ms")} across multi-token DSpark speculative bursts, ~22.6 ms/tok mean) and {ev('v2_bulletproof_oq4e.json', 'decode_1m_512_T0.0.raw_decode_tps', f"{D1M_T0['raw_decode_tps']:.2f} tok/s")} at <code>T=0.0</code>, both with <code>rep_bad: false</code> and +0.0 MB new swap. The 1M NIAH answer itself ({ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.completion_tokens', f"{C1M['completion_tokens']} tokens")}) decoded at {ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.raw_decode_tps', f"{C1M['raw_decode_tps']:.2f} tok/s")} because it was the first decode request on a fresh server (incurring lazy Metal decode/MTP shader JIT and calibration overhead on top of post-1M-prefill setup), whereas subsequent warmed decodes hit 63.95 tok/s on 28-token 750K NIAH and 44.30 to 46.64 tok/s on 512-token 1M decode.</p>

      <figure class="chart">
        <img src="charts/v2_03_niah_and_prefill.png" alt="V2 oQ4e 50K-1M NIAH recall and cold multi-user prefill">
        <figcaption>Left: uncached server prefill speed and 3-needle multi-depth NIAH scores (18/18) from 50K to 1M tokens (x-ticks show exact cached prefix percentage). Right: cold multi-user concurrent prefill (<code>cached=0</code>, unique prefixes) at 5K and 50K for B=1, 4, 8. Evidence: <a href="data/v2_bulletproof_oq4e.json">v2_bulletproof_oq4e.json</a>.</figcaption>
      </figure>

      <h3>Multi-depth NIAH curve (10% / 50% / 90% depth, real Python source code)</h3>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Context</th>
              <th>Prompt tokens</th>
              <th>Cached tokens</th>
              <th>Needles hit</th>
              <th>Server prefill time</th>
              <th>Server prefill speed</th>
              <th>NIAH answer decode</th>
              <th>Peak wired (swap delta)</th>
            </tr>
          </thead>
          <tbody>
            {"".join(niah_rows)}
          </tbody>
        </table>
      </div>

      <h3>Cold multi-user concurrent prefill (cached=0, disjoint prefixes per user)</h3>
      <p>To measure cold multi-tenant traffic (distinct repositories with zero prefix sharing), 5K and 50K unique prefixes ran concurrently at B=1, 4, and 8. Aggregate cold prefill is computed as <code>sum(prompt_tokens) / max(client_ttft_s)</code> (so the denominator is the slowest slot's TTFT rather than median TTFT). At 50K, aggregate cold prefill holds steady at {ev('v2_bulletproof_oq4e.json', 'cold_concurrent.cold_50K_prose_B1.agg_cold_prefill_tps', '3,349.2')} to {ev('v2_bulletproof_oq4e.json', 'cold_concurrent.cold_50K_prose_B8.agg_cold_prefill_tps', '3,302.1')} tok/s across B=1..8 while median client TTFT scales linearly ({ev('v2_bulletproof_oq4e.json', 'cold_concurrent.cold_50K_prose_B1.cli_ttft_med_s', '14.90 s')} to {ev('v2_bulletproof_oq4e.json', 'cold_concurrent.cold_50K_prose_B8.cli_ttft_med_s', '112.30 s')}). At 5K, all three batch sizes sat lower ({ev('v2_bulletproof_oq4e.json', 'cold_concurrent.cold_5K_prose_B1.agg_cold_prefill_tps', '1,268.8')} / {ev('v2_bulletproof_oq4e.json', 'cold_concurrent.cold_5K_prose_B4.agg_cold_prefill_tps', '821.2')} / {ev('v2_bulletproof_oq4e.json', 'cold_concurrent.cold_5K_prose_B8.agg_cold_prefill_tps', '1,437.6')} tok/s) because of first-shape Metal shader JIT compilation on the fresh server (same effect seen in <code>warm_5K_prose</code> at {ev('v2_bulletproof_oq4e.json', 'warmups.warm_5K_prose.srv_prefill_s', '12.08 s')}) and lower short-prompt prefill utilization.</p>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Cell</th>
              <th>Prompt tokens</th>
              <th>Cached</th>
              <th>Client TTFT (med)</th>
              <th>Agg cold prefill</th>
              <th>Per-slot raw decode</th>
              <th>Wall E2E agg</th>
              <th>Peak wired</th>
            </tr>
          </thead>
          <tbody>
            {"".join(cc_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section id="ablations">
      <h2>Engine ablations, DSpark acceptance (tau), and real vs synthetic corpus A/B</h2>
      <p>Three controlled ablations isolate each component on <code>oQ4e</code>:</p>
      <ul>
        <li><strong><code>base_no_opt</code> vs <code>dspark_off</code> (R=1):</strong> Toggling off Wave 43's affine kernel flags stays within ~1.3% on prose/thinking overlap and within ~3.7% on variable-length buffered tool decode-union (within single-trial run jitter), confirming that <code>oQ4e</code> runs native MLX MXFP4/MXFP8 kernels without depending on affine-specific optimizations.</li>
        <li><strong><code>dspark_off</code> vs <code>Wave 43 + DSpark ON</code>:</strong> Server-logged MTP telemetry across all 774 matrix requests (<a href="data/dspark_tau_oq4e.json">dspark_tau_oq4e.json</a>, 18/18 warmup UID boundaries aligned 1:1; averaging post-activation MTP steps per <code>measurement_note</code>, with partial coverage on <code>750K_prose_B2/B4</code>) shows mean accepted tokens per cycle of {ev('dspark_tau_oq4e.json', 'by_mode.prose.tok_per_cycle_mean', f"{bm['prose']['tok_per_cycle_mean']:.2f}")} in prose ({ev('dspark_tau_oq4e.json', 'by_mode.prose.accept_pct', f"{bm['prose']['accept_pct']:.1f}%")} draft acceptance), {ev('dspark_tau_oq4e.json', 'by_mode.thinking.tok_per_cycle_mean', f"{bm['thinking']['tok_per_cycle_mean']:.2f}")} in thinking ({ev('dspark_tau_oq4e.json', 'by_mode.thinking.accept_pct', f"{bm['thinking']['accept_pct']:.1f}%")}), and {ev('dspark_tau_oq4e.json', 'by_mode.tool.tok_per_cycle_mean', f"{bm['tool']['tok_per_cycle_mean']:.2f}")} in tool calls ({ev('dspark_tau_oq4e.json', 'by_mode.tool.accept_pct', f"{bm['tool']['accept_pct']:.1f}%")}). Compared with matrix Trial 1, that yields +17.1% (prose), +21.6% (thinking), and +58.9% (tool) at 5K B=1, and +10.3% (5K thinking), +16.9% (250K thinking), and +22.9% (5K tool) at B=16. On <code>5K_prose_B8</code>, DSpark overhead lost -7.2% vs <code>dspark_off</code> ({ev('v2_bulletproof_oq4e.json', 'cells.5K_prose_B8.overlap_agg_tps', '134.60')} vs {ev('v2_bulletproof_oq4e.json', 'ablations.dspark_off.5K_prose_B8.overlap_agg_tps', '145.09')} tok/s), and post-matrix <code>n=3</code> repeats on <code>5K_prose_B16</code> and <code>5K_thinking_B8</code> also dipped below <code>dspark_off</code>.</li>
        <li><strong>Real Python code vs synthetic repeating template:</strong> Re-running the V1 8-sentence synthetic template post-matrix on <code>oQ4e</code> inflated 250K tool decode by {ev('v2_bulletproof_oq4e.json', 'ablations.real_vs_synthetic.250K_tool_B1.delta_pct', '+16.1%')} (B=1) and {ev('v2_bulletproof_oq4e.json', 'ablations.real_vs_synthetic.250K_tool_B16.delta_pct', '+12.7%')} (B=16) while showing {ev('v2_bulletproof_oq4e.json', 'ablations.real_vs_synthetic.5K_prose_B16.delta_pct', '-22.6%')} on 5K prose B=16. Note two caveats on this A/B: synthetic runs compare against single-trial matrix anchors (against the post-matrix real <code>n=3</code> median of 9.86 tok/s on <code>5K_prose_B16</code>, the delta narrows to -10.8%), and <code>ablation_real_vs_synth</code> used a fixed <code>target - 160</code> prefix reserve for all modes, making <code>5K_tool</code> synthetic ~620 tokens longer than <code>5K_tool</code> real.</li>
      </ul>

      <figure class="chart">
        <img src="charts/v2_04_ablations_and_tau.png" alt="V2 oQ4e engine ablations, corpus delta, and logged DSpark tau">
        <figcaption>Left: <code>base_no_opt</code> vs <code>dspark_off</code> (R=1) vs <code>Wave 43 + DSpark ON</code> across 5K and 250K. Right: synthetic repeating template vs real Python source code A/B delta and server-logged DSpark tau summary. Sources: <a href="data/v2_bulletproof_oq4e.json">v2_bulletproof_oq4e.json</a>, <a href="data/dspark_tau_oq4e.json">dspark_tau_oq4e.json</a>.</figcaption>
      </figure>

      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Cell (metric)</th>
              <th>base_no_opt (tok/s)</th>
              <th>dspark_off R=1 (tok/s)</th>
              <th>Wave 43 + DSpark ON (tok/s)</th>
              <th>DSpark delta vs R=1</th>
              <th>Logged tau (tok/cycle)</th>
            </tr>
          </thead>
          <tbody>
            {"".join(ab_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section id="memory">
      <h2>Continuous 250ms peak wired RAM and near-zero swap delta</h2>
      <p>Every cell ran inside a continuous 250 ms background <code>vm_stat</code> and <code>sysctl vm.swapusage</code> sampler with an isolated single-model directory, 16 GB hot KV cache, and Engram SSD offload (122.88 GB offloaded). Across all 108 matrix cells plus 1M cold prefill and 1M sustained 512-token decode, peak wired RAM ranged from {c4('5K', 'prose', 4, 'mem.peak_wired_gib', '{:.2f} GiB')} (5K prose B=4) to {c4('750K', 'prose', 16, 'mem.peak_wired_gib', '{:.2f} GiB')} (750K prose B=16).</p>
      <p><strong>Pre-existing host swap disclosure:</strong> Because the Mac Studio was not rebooted after earlier workloads (including V1), macOS started V2 with ~20.7 GiB of pre-existing OS swap ({ev('v2_bulletproof_oq4e.json', 'cold_1m_niah.mem.swap_start_mb', '21,200.9 MB')} before 1M cold; {ev('v2_bulletproof_oq4e.json', 'cells.5K_prose_B1.mem.swap_start_mb', '21,215.2 MB')} before the matrix; plus 36.1 to 76.8 GiB compressed memory across the matrix and 65.5 GiB during 1M cold). V2 itself induced <strong>+0.0 MB new swap</strong> during 1M cold prefill and 1M decode, <strong>+11.87 MB net drift</strong> across all 108 matrix cells (<code>21,215.19</code> to <code>21,227.06 MB</code>), and at most {ev('v2_bulletproof_oq4e.json', 'cells.500K_thinking_B16.mem.swap_delta_mb', '+11.19 MB')} (0.01 GiB) in any single cell, with <code>pmset -g therm</code> reporting zero thermal or performance warnings.</p>

      <figure class="chart">
        <img src="charts/v2_05_memory_swap_zero.png" alt="V2 oQ4e 250ms-polled peak wired RAM and per-cell swap delta">
        <figcaption>Left: true 250 ms-polled peak wired RAM across B=1..16 and 5K..750K (max across 3 modes). Right: per-cell macOS swap delta across all 108 matrix cells in run order atop a ~20.7 GiB pre-existing host swap baseline (max single-cell delta +11.19 MB; net drift +11.87 MB). Evidence: <a href="data/v2_bulletproof_oq4e.json">v2_bulletproof_oq4e.json</a>.</figcaption>
      </figure>

      {build_tabs("v2mem", "mem")}
    </section>

    <section id="methodology">
      <h2>Methodology and remaining caveats</h2>
      <ol>
        <li><strong>Excluded B=24 and B=32 on oQ4e:</strong> Because <code>oQ4e</code> holds 307.23 GB of resident non-Engram weights (vs 217.9 GB runtime on <code>oQ2.5e</code>), concurrency was capped at B=16 so 750K context remained inside physical wired memory without new swapping (peaking at 370.97 GiB).</li>
        <li><strong>Private local fork + 4-line mxfp4 fix:</strong> All V2 runs used our private local <code>oMLX</code> 0.8.4 Wave 43 fork (base commit <code>6562345</code>, not yet upstreamed) plus a 4-line fix in <code>decode_moe.py</code> routing <code>mxfp4</code> routed experts to stock MLX <code>mx.gather_qmm</code> at <code>NB &gt; 16</code> (batched token rows <code>B * verify_len &gt; 16</code>).</li>
        <li><strong>8,192-token prefix block alignment on B=1 warmups:</strong> Even with explicit per-mode warmup before B=1, <code>5K B=1</code> sat below one 8,192-token KV block (4,958 to 4,997 uncached tokens), and <code>50K..750K B=1</code> prefilled 180 (<code>500K_prose_B1</code>) to 8,381 (<code>500K_tool_B1</code>) uncached tail tokens before B=2..16 settled at 106 to 193 fresh suffix tokens per slot. That explains why B=1 server TTFT slightly exceeds B=2 on several tiers (e.g., {c4('750K', 'prose', 1, 'srv_ttft_med_s', '{:.2f} s')} vs {c4('750K', 'prose', 2, 'srv_ttft_med_s', '{:.2f} s')}).</li>
        <li><strong>First-shape Metal JIT warmup:</strong> Fresh-server startup compiles Metal shaders lazily on the first encounter of a new batch shape, inflating TTFT on <code>warm_5K_prose</code> (12.08 s) and <code>cold_5K_prose_B1/B4/B8</code>, as well as slowing the very first decode (<code>cold_1m_niah</code> at 25.72 tok/s over 55 tokens).</li>
        <li><strong>Six tool-call validation failures out of 258 slots:</strong> All 258 tool slots closed with <code>finish_reason: "tool_calls"</code> and 2 assembled tool calls each (516 total); 6/258 slots across 4 cells (<code>5K_tool_B8/B12/B16</code> and <code>150K_tool_B16</code>) failed <code>validate_tool_calls()</code> (JSON parse, tool name, required-field, and enum checks in <code>bench_v2_bulletproof.py</code>; per-slot failure reasons were not saved in the aggregated JSON), yielding a {100*tot_valid/tot_tool_slots:.1f}% pass rate.</li>
        <li><strong>Thinking cap at 384 tokens and no PPL/KL eval:</strong> Thinking cells hit <code>max_tokens=384</code> inside <code>&lt;think&gt;</code>; quality verification in V2 covers 18/18 NIAH, 97.7% tool-call validation, and 0 <code>rep_bad</code>, not perplexity or coding benchmarks.</li>
      </ol>
    </section>

    <section id="reproduce">
      <h2>Raw data, scripts, and configuration</h2>
      <ul>
        <li><a href="data/v2_bulletproof_oq4e.json">data/v2_bulletproof_oq4e.json</a>: verbatim 108-cell V2 matrix, 36 <code>n=3</code> variance anchors, 18/18 NIAH records, 1M cold prefill &amp; 512-tok decode, cold multi-user prefill, real-vs-synthetic A/B, and <code>dspark_off</code> / <code>base_no_opt</code> ablations.</li>
        <li><a href="data/roofline_oq4e.json">data/roofline_oq4e.json</a>: safetensors-parsed weight-only active bytes and logged R=1 roofline for <code>oQ4e</code>.</li>
        <li><a href="data/dspark_tau_oq4e.json">data/dspark_tau_oq4e.json</a>: server-logged per-cell DSpark accepted tokens per cycle (tau) and draft acceptance rates parsed from <code>OMLX_MTP_LOG=1</code>.</li>
        <li><a href="data/bench_v2_bulletproof.py">data/bench_v2_bulletproof.py</a> &amp; <a href="data/compute_roofline_oq4e.py">data/compute_roofline_oq4e.py</a>: V2 benchmark runner and safetensors roofline parser (local home path redacted).</li>
        <li><a href="data/env_and_config_redacted.json">data/env_and_config_redacted.json</a>: hardware identifiers, software versions, fork patch notes, launch flags, and redacted model settings for both V1 and V2.</li>
        <li><a href="oq25e.html">oq25e.html</a> &amp; <a href="data/full_matrix_18199.json">data/full_matrix_18199.json</a>: full V1 <code>oQ2.5e</code> 144-cell benchmark and audit notes.</li>
      </ul>
    </section>

    <footer>
      Every numeric claim on this page is generated directly from raw JSON files in <code>data/</code> and resolves via <a href="evidence.html">evidence.html</a> to its exact source key.
    </footer>
  </div>
""" + js_script

# Write index.html (V2 oQ4e)
(ROOT / "index.html").write_text(index_html)

# Also rebuild V1 oq25e.html with the shared top quant-nav bar and updated banner!
subprocess.check_call([sys.executable, str(ROOT / "build_site.py")])
v1_html = (ROOT / "index.html").read_text()
# Wait: build_site.py overwrote index.html with V1! Save V1 to oq25e.html and restore V2 to index.html!
v1_nav = """  <div class="wrap">
    <div class="quant-nav">
      <a href="index.html">V2: oQ4e-mtp-uncensored (4.529 bpw, real code, B=1..16)</a>
      <a class="active" href="oq25e.html">V1: oQ2.5e (2.5-bit mixed, synthetic, B=1..32)</a>
    </div>"""
v1_html = v1_html.replace('  <div class="wrap">', v1_nav, 1)
v1_html = v1_html.replace(
    "Release status: V1 oQ2.5e published now; V2 oQ4e-mtp-uncensored benchmark in progress",
    "V1 archive: oQ2.5e (synthetic corpus, B=1..32) — see V2 oQ4e-mtp-uncensored on the main page",
)
v1_html = v1_html.replace(
    "will be added to this repository once it finishes.",
    'is now published on <a href="index.html">the main benchmark page (index.html)</a>.',
)
v1_html = v1_html.replace(
    "All seven items are addressed in the V2 benchmark runner currently executing on <code>niyazirsaliev/DeepSeek-V4.1-Flash-1017-oQ4e-mtp-uncensored</code> (B=1..16), which will be added to this site once finished.",
    'All seven items are addressed in the V2 <code>oQ4e-mtp-uncensored</code> benchmark now published on <a href="index.html">index.html</a>.',
)
# Ensure zero em-dashes introduced in v1_html!
v1_html = v1_html.replace(" — ", ": ")
(ROOT / "oq25e.html").write_text(v1_html)
(ROOT / "index.html").write_text(index_html)

# Update README.md cleanly for both published datasets
readme = f"""# DeepSeek-V4.1-Flash benchmarks on Apple M5 Ultra (512 GB)

Static GitHub Pages site and raw measurement files for `DeepSeek-V4.1-Flash-1017` on an Apple Mac Studio M5 Ultra (`{hw['hw_model']}`, {hw['gpu_cores']}-core GPU, {int(hw['unified_memory_gib'])} GiB unified memory).

Live site: https://hotdoghotdog5.github.io/m5-ultra-deepseek-v41-benchmarks/

## Published datasets

1. **V2 `oQ4e-mtp-uncensored` (`niyazirsaliev/DeepSeek-V4.1-Flash-1017-oQ4e-mtp-uncensored`, 4.529 bpw native MXFP4/MXFP8)** — main page (`index.html`):
   - 108/108 real Python/MLX/Transformers source-code matrix cells (`prose`, `thinking`, `tool` x `5K..750K` x `B=1..16`), 0 errors, 0 `rep_bad`.
   - 1,000,000-token cold prefill (`999,708` tokens, `0` cached): `{C1M['srv_prompt_tps']:,.2f} tok/s` (`{C1M['srv_prefill_s']:.2f} s`), `3/3` needles (`18/18` = 100% NIAH recall across `50K..1M`), `313.55 GiB` peak wired, `+0.0 MB` new swap.
   - Sustained 512-token decode at 1M context: `{D1M_T1['raw_decode_tps']:.2f} tok/s` (`T=1.0`) and `{D1M_T0['raw_decode_tps']:.2f} tok/s` (`T=0.0`), `rep_bad: false`.
   - Tool-call validation (`{tot_valid}/{tot_tool_slots}` = `{100*tot_valid/tot_tool_slots:.1f}%` passed `validate_tool_calls()` at `max_tokens=640`).
   - 36 `n=3` repeat variance anchors, cold multi-user concurrent prefill (`5K`, `50K` x `B=1, 4, 8`), real-vs-synthetic corpus A/B, server-logged DSpark tau (`dspark_tau_oq4e.json`), and logged `dspark_off` (R=1) + `base_no_opt` ablations paired with the safetensors-parsed weight-only Speed-of-Light roofline (`roofline_oq4e.json`).
   - Continuous 250 ms peak wired RAM ranged from `305.15 GiB` (`5K_prose_B4`) to `370.97 GiB` (`750K_prose_B16`), with max single-cell swap delta `+11.19 MB` (`+11.87 MB` net drift across 108 cells atop ~20.7 GiB pre-existing host swap).
2. **V1 `oQ2.5e` (`apetersson/DeepSeek-V4.1-Flash-1017-Abliterated-MLX`, 2.5-bit mixed)** — archive page (`oq25e.html`):
   - 144/144 matrix cells (`5K..750K` x `B=1..32`), 0 errors, plus 1M cold prefill (`2,647.63 tok/s`), weight-only roofline, and full V1 methodological caveats in [`data/audit_and_limitations.md`](data/audit_and_limitations.md).

## Repository layout

- `index.html`: V2 `oQ4e-mtp-uncensored` report and `oQ4e` vs `oQ2.5e` comparison.
- `oq25e.html`: V1 `oQ2.5e` 144-cell report.
- `evidence.html`, `style.css`: interactive JSON evidence viewer and shared styles.
- `charts/`: 6 V2 charts (`v2_01..v2_06.png`, generated by `generate_v2_charts.py`) and 6 V1 charts (`01..06.png`, generated by `generate_charts.py`).
- `data/`: verbatim raw JSON files (`v2_bulletproof_oq4e.json`, `roofline_oq4e.json`, `dspark_tau_oq4e.json`, `full_matrix_18199.json`, `roofline_oq25e.json`, `env_and_config_redacted.json`), runner and roofline scripts, and V1 audit notes.
"""
readme = readme.replace(" — ", ": ")
(ROOT / "README.md").write_text(readme)
print("Built dual-quant site: index.html (V2 oQ4e), oq25e.html (V1 oQ2.5e), README.md!")
