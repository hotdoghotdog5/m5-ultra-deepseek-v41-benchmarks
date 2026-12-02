#!/usr/bin/env python3
"""Build static GitHub Pages index.html and README.md directly from raw JSON files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "data/full_matrix_18199.json").read_text())
ROOF = json.loads((ROOT / "data/roofline_oq25e.json").read_text())
ENV = json.loads((ROOT / "data/env_and_config_redacted.json").read_text())

CELLS = DATA["cells"]
CP = DATA["cold_prefills"]
C1M = DATA["cold_1m"]
CONTEXTS = ["5K", "50K", "150K", "250K", "500K", "750K"]
CONCS = [1, 2, 4, 8, 12, 16, 24, 32]
MODES = [
    ("prose", "Prose (non-thinking)"),
    ("thinking", "Thinking (reasoning, max_tokens=192)"),
    ("tool", "Tool syntax (max_tokens=192)"),
]

def ev(file_name: str, path: str, label: str) -> str:
    return f'<a class="ev" href="evidence.html?file={file_name}&path={path}" title="Evidence: data/{file_name} -> {path}">{label}</a>'

def cell_ev(ctx: str, mode: str, b: int, field: str, fmt: str = "{:.2f}") -> str:
    k = f"{ctx}_{mode}_B{b}"
    val = CELLS[k][field] if "." not in field else CELLS[k][field.split(".")[0]][field.split(".")[1]]
    return ev("full_matrix_18199.json", f"cells.{k}.{field}", fmt.format(val))

def build_matrix_table(mode: str, metric_kind: str) -> str:
    header_cols = "".join(f"<th>B={b}</th>" for b in CONCS)
    rows_html = []
    for ctx in CONTEXTS:
        tds = [f"<td>{ctx}</td>"]
        for b in CONCS:
            k = f"{ctx}_{mode}_B{b}"
            c = CELLS[k]
            if metric_kind == "raw":
                cell_str = cell_ev(ctx, mode, b, "raw_med_per_slot", "{:.2f}")
            elif metric_kind == "wall_agg":
                agg = cell_ev(ctx, mode, b, "with_prefill_wall_agg_tps", "{:.1f}")
                ps = cell_ev(ctx, mode, b, "with_prefill_med_per_slot", "{:.1f}")
                cell_str = f'{agg} <span class="num-muted">({ps}/s)</span>'
            elif metric_kind == "ttft":
                med = cell_ev(ctx, mode, b, "med_ttft_s", "{:.2f}s")
                p95 = cell_ev(ctx, mode, b, "p95_ttft_s", "{:.2f}s")
                cell_str = f'{med} <span class="num-muted">(p95 {p95})</span>'
            elif metric_kind == "mem":
                w = cell_ev(ctx, mode, b, "mem.wired_gib", "{:.1f}G")
                sw = ev("full_matrix_18199.json", f"cells.{k}.mem.swap_mb", f"{c['mem']['swap_mb']/1024.0:.1f}G sw")
                cell_str = f'{w} <span class="num-muted">({sw})</span>'
            else:
                raise ValueError(metric_kind)
            tds.append(f"<td>{cell_str}</td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")
    return (
        '<div class="table-scroll"><table>'
        f"<thead><tr><th>Context</th>{header_cols}</tr></thead>"
        "<tbody>" + "".join(rows_html) + "</tbody>"
        "</table></div>"
    )

def build_mode_tabs(group_id: str, metric_kind: str) -> str:
    btns = []
    panels = []
    for idx, (mode, label) in enumerate(MODES):
        act = " active" if idx == 0 else ""
        btns.append(f'<button class="tab-btn{act}" data-group="{group_id}" data-target="{group_id}_{mode}">{label}</button>')
        panels.append(f'<div id="{group_id}_{mode}" class="tab-panel{act}" data-group="{group_id}">{build_matrix_table(mode, metric_kind)}</div>')
    return f'<div class="tab-bar">{"".join(btns)}</div>{"".join(panels)}'

# Prefill rows (accurate cold vs incremental labeling!)
pf_rows = []
pf_specs = [
    ("0 -> 5K (cold)", "warm_5K_prose"),
    ("0 -> 50K (cold; 5K < 8,192 block)", "warm_50K_prose"),
    ("50K -> 150K (incremental)", "warm_150K_prose"),
    ("150K -> 250K (incremental)", "warm_250K_prose"),
    ("250K -> 500K (incremental)", "warm_500K_prose"),
    ("500K -> 750K (incremental)", "warm_750K_prose"),
]
for lbl, k in pf_specs:
    r = CP[k]
    pt_s = f"{r['prompt_tokens']:,}"
    ct_s = f"{r['cached_tokens']:,}"
    unc = r["prompt_tokens"] - r["cached_tokens"]
    pfs_s = f"{r['srv_prefill_s']:.2f} s"
    tps_s = f"{r['srv_prompt_tps']:,.2f} tok/s"
    pf_rows.append(
        "<tr>"
        f"<td>{lbl}</td>"
        f"<td>{ev('full_matrix_18199.json', f'cold_prefills.{k}.prompt_tokens', pt_s)}</td>"
        f"<td>{ev('full_matrix_18199.json', f'cold_prefills.{k}.cached_tokens', ct_s)}</td>"
        f"<td>{unc:,}</td>"
        f"<td>{ev('full_matrix_18199.json', f'cold_prefills.{k}.srv_prefill_s', pfs_s)}</td>"
        f"<td>{ev('full_matrix_18199.json', f'cold_prefills.{k}.srv_prompt_tps', tps_s)}</td>"
        "</tr>"
    )
c1m_pt = f"{C1M['prompt_tokens']:,}"
c1m_pfs = f"{C1M['srv_prefill_s']:.2f} s"
c1m_tps = f"{C1M['srv_prompt_tps']:,.2f} tok/s"
c1m_ctps = f"{C1M['client_ttft_prefill_tps']:,.2f} tok/s"
pf_rows.append(
    "<tr style='font-weight:600; background:#f0fdfa;'>"
    "<td>0 -> 1,000K (full cold)</td>"
    f"<td>{ev('full_matrix_18199.json', 'cold_1m.prompt_tokens', c1m_pt)}</td>"
    f"<td>{ev('full_matrix_18199.json', 'cold_1m.cached_tokens', str(C1M['cached_tokens']))}</td>"
    f"<td>{c1m_pt}</td>"
    f"<td>{ev('full_matrix_18199.json', 'cold_1m.srv_prefill_s', c1m_pfs)}</td>"
    f"<td>{ev('full_matrix_18199.json', 'cold_1m.srv_prompt_tps', c1m_tps)}</td>"
    "</tr>"
)

# Roofline rows
roof_rows_html = []
for i, r in enumerate(ROOF["roofline_r1_no_draft"]):
    e_sk = f"{r['assumed_e_unique_skewed']:.0f}"
    e_un = f"{r['uniform_iid_e_unique']:.1f}"
    ab_sk = f"{r['active_bytes_gb_skewed']:.2f} GB"
    sol_ms = f"{r['sol_ms_at_950gbs']:.1f} ms"
    sol_sk = f"{r['sol_tps_at_950gbs_skewed']:.1f}"
    sol_un = f"{r['sol_tps_at_950gbs_uniform']:.1f}"
    if r["prior_internal_r1_no_draft_ms"] is not None:
        m_ms = f"{r['prior_internal_r1_no_draft_ms']:.1f} ms"
        m_tps = f"{r['prior_internal_r1_no_draft_tps']:.1f} tok/s"
        meas_cell = (
            f"{ev('roofline_oq25e.json', f'roofline_r1_no_draft.{i}.prior_internal_r1_no_draft_ms', m_ms)} "
            f"({ev('roofline_oq25e.json', f'roofline_r1_no_draft.{i}.prior_internal_r1_no_draft_tps', m_tps)})"
        )
        pct_cell = ev("roofline_oq25e.json", f"roofline_r1_no_draft.{i}.pct_of_950gbs_sol_skewed", f"{r['pct_of_950gbs_sol_skewed']:.1f}%")
        head_cell = ev("roofline_oq25e.json", f"roofline_r1_no_draft.{i}.headroom_ms", f"+{r['headroom_ms']:.1f} ms")
    else:
        meas_cell = "Not tested at R=1"
        pct_cell = "n/a"
        head_cell = "Unmeasured"

    e_col = (
        f"{ev('roofline_oq25e.json', f'roofline_r1_no_draft.{i}.assumed_e_unique_skewed', e_sk)} "
        f"<span class=\"num-muted\">(unif {ev('roofline_oq25e.json', f'roofline_r1_no_draft.{i}.uniform_iid_e_unique', e_un)})</span>"
    )
    sol_col = (
        f"{ev('roofline_oq25e.json', f'roofline_r1_no_draft.{i}.sol_ms_at_950gbs', sol_ms)} "
        f"({ev('roofline_oq25e.json', f'roofline_r1_no_draft.{i}.sol_tps_at_950gbs_skewed', sol_sk)} / "
        f"<span class=\"num-muted\">unif {ev('roofline_oq25e.json', f'roofline_r1_no_draft.{i}.sol_tps_at_950gbs_uniform', sol_un)}</span> tok/s)"
    )
    roof_rows_html.append(
        "<tr>"
        f"<td>B={r['batch_size']}</td>"
        f"<td>{e_col}</td>"
        f"<td>{ev('roofline_oq25e.json', f'roofline_r1_no_draft.{i}.active_bytes_gb_skewed', ab_sk)}</td>"
        f"<td>{sol_col}</td>"
        f"<td>{meas_cell}</td>"
        f"<td>{pct_cell}</td>"
        f"<td>{head_cell}</td>"
        "</tr>"
    )

total_errs = sum(c["errors"] for c in CELLS.values())
hw = ENV["hardware"]
sw = ENV["software"]
bd = ROOF["dense_breakdown_mb"]
rb = ROOF["routed_breakdown_per_expert_mb"]
r0 = ROOF["roofline_r1_no_draft"][0]
r2 = ROOF["roofline_r1_no_draft"][2]

tot_disk_gb = f"{ROOF['total_safetensors_on_disk_gb']:.2f} GB"
engram_gb = f"{ROOF['engram_tables_ssd_offload_gb']:.2f} GB"
non_eng_disk = f"{ROOF['non_engram_safetensors_on_disk_gb']:.2f} GB"
non_eng_rt = f"{ROOF['non_engram_runtime_weights_gb']:.2f} GB"
dense_gb = f"{ROOF['dense_always_read_gb']:.2f} GB"
routed_mb = f"{ROOF['routed_moe_per_unique_expert_mb']:.2f} MB"
w1_mb = f"{rb['w1']:.2f} MB"
w3_mb = f"{rb['w3']:.2f} MB"
w2_mb = f"{rb['w2']:.2f} MB"

wqb_mb = f"{bd['wq_b_aff8']:,.1f} MB"
wob_mb = f"{bd['wo_b_aff8']:,.1f} MB"
sh_mb = f"{bd['shared_experts_aff8']:,.1f} MB"
woa_rt = f"{bd['wo_a_runtime_mxfp8']:,.1f} MB"
woa_bf = f"{bd['wo_a_disk_bf16']:,.1f} MB"
lm_rt = f"{bd['lm_head_runtime_q8']:,.1f} MB"
lm_bf = f"{bd['lm_head_disk_bf16']:,.1f} MB"
wqa_mb = f"{bd['wq_a_plus_wkv_aff8']:,.1f} MB"
engw_mb = f"{bd['engram_wkv_mxfp8']:,.1f} MB"
hc_mb = f"{bd['hc_and_norms']:,.1f} MB"
rg_mb = f"{bd['router_gate']:,.1f} MB"
idx_mb = f"{bd['indexer_8l_mb']:,.1f} MB"
cmp_mb = f"{bd['compressor_4l_mb']:,.1f} MB"

b1_sol_950 = f"{r0['sol_tps_at_950gbs_skewed']:.1f} tok/s"
b1_sol_1024 = f"{r0['sol_tps_at_1024gbs_skewed']:.1f} tok/s"
b1_act_gb = f"{r0['active_bytes_gb_skewed']:.2f} GB"
b1_pct = f"{r0['pct_of_950gbs_sol_skewed']:.1f}%"
b8_pct = f"{r2['pct_of_950gbs_sol_skewed']:.1f}%"
b1_head = f"{r0['headroom_ms']:.1f} ms"
b8_head = f"{r2['headroom_ms']:.1f} ms"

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

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DeepSeek-V4.1-Flash (oQ2.5e) on Apple M5 Ultra 512 GB: 5K to 1M context benchmarks</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <div class="wrap">
    <header class="site-header">
      <h1>DeepSeek-V4.1-Flash (oQ2.5e) on Apple M5 Ultra 512 GB</h1>
      <p class="subtitle">144-cell concurrency and context matrix (5K to 750K tokens, B=1 to B=32) plus 1,000,000-token cold prefill. Click any highlighted metric to inspect the exact JSON record behind it.</p>
      <div class="meta-strip">
        <span>Hardware: <code>{ev('env_and_config_redacted.json', 'hardware.hw_model', hw['hw_model'])}</code> ({ev('env_and_config_redacted.json', 'hardware.gpu_cores', str(hw['gpu_cores']))}-core GPU, {ev('env_and_config_redacted.json', 'hardware.unified_memory_gib', str(int(hw['unified_memory_gib'])))} GiB)</span>
        <span>macOS: <code>{ev('env_and_config_redacted.json', 'software.macos_version', sw['macos_version'])}</code></span>
        <span>MLX: <code>{ev('env_and_config_redacted.json', 'software.mlx_version', sw['mlx_version'])}</code></span>
        <span>Engine: <code>private local oMLX 0.8.4 Wave 43 fork ({ev('env_and_config_redacted.json', 'software.omlx_git_sha', sw['omlx_git_sha'])})</code></span>
        <span>Checkpoint: <code>{ev('env_and_config_redacted.json', 'v1_oq25e_run_config.model_repo', 'apetersson/DeepSeek-V4.1-Flash-1017-Abliterated-MLX')}</code></span>
      </div>
    </header>

    <nav class="toc">
      <a href="#summary">Summary</a>
      <a href="#roofline-notice">Physical roofline notice</a>
      <a href="#raw-decode">Raw decode</a>
      <a href="#wall-aggregate">Wall-clock aggregate</a>
      <a href="#prefill">Prefill and 1M cold</a>
      <a href="#ttft">TTFT scaling</a>
      <a href="#memory">Memory and swap</a>
      <a href="#limitations">Audit notes and limitations</a>
      <a href="#reproduce">Raw files</a>
    </nav>

    <div class="notice info">
      <div class="notice-title">Release status: V1 oQ2.5e published now; V2 oQ4e-mtp-uncensored benchmark in progress</div>
      <p style="margin-bottom: 0;">This page publishes the completed 144-cell V1 benchmark on the <code>oQ2.5e</code> mixed-precision checkpoint with all methodological caveats disclosed below. A second V2 run on <code>niyazirsaliev/DeepSeek-V4.1-Flash-1017-oQ4e-mtp-uncensored</code> (real non-repetitive source-code corpus, 3-needle 50K-1M NIAH checks, schema-validated tool calls, overlap-window aggregates, <code>n=3</code> variance anchors, and logged DSpark on/off ablations for B=1..16) will be added to this repository once it finishes.</p>
    </div>

    <section id="summary">
      <h2>Summary</h2>
      <p>All {ev('full_matrix_18199.json', 'cells', '144/144 matrix cells')} across three prompt modes (prose, thinking, tool syntax), six context sizes (5K, 50K, 150K, 250K, 500K, 750K), and eight concurrency levels (B=1, 2, 4, 8, 12, 16, 24, 32) completed on isolated local port {ev('full_matrix_18199.json', 'port', str(DATA['port']))} with {total_errs} request errors. A separate B=1 cold prefill of {ev('full_matrix_18199.json', 'cold_1m.prompt_tokens', c1m_pt)} tokens ({ev('full_matrix_18199.json', 'cold_1m.cached_tokens', '0')} cached) ran afterward at <code>temperature=0.0</code>.</p>

      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">1M cold prefill (B=1, 0 cached)</div>
          <div class="kpi-val">{ev('full_matrix_18199.json', 'cold_1m.srv_prompt_tps', c1m_tps)}</div>
          <div class="kpi-sub">{ev('full_matrix_18199.json', 'cold_1m.prompt_tokens', c1m_pt)} tokens in {ev('full_matrix_18199.json', 'cold_1m.srv_prefill_s', c1m_pfs)} (client TTFT {ev('full_matrix_18199.json', 'cold_1m.client_ttft_prefill_tps', c1m_ctps)})</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">5K B=1 raw decode (Wave 43 fork + DSpark)</div>
          <div class="kpi-val">{cell_ev('5K', 'prose', 1, 'raw_med_per_slot', '{:.1f}')} / {cell_ev('5K', 'thinking', 1, 'raw_med_per_slot', '{:.1f}')} / {cell_ev('5K', 'tool', 1, 'raw_med_per_slot', '{:.1f}')} tok/s</div>
          <div class="kpi-sub">Prose / thinking / tool syntax (max_tokens=192)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">750K B=1 raw decode (see swap carryover note)</div>
          <div class="kpi-val">{cell_ev('750K', 'prose', 1, 'raw_med_per_slot', '{:.1f}')} / {cell_ev('750K', 'thinking', 1, 'raw_med_per_slot', '{:.1f}')} / {cell_ev('750K', 'tool', 1, 'raw_med_per_slot', '{:.1f}')} tok/s</div>
          <div class="kpi-sub">96.2% (prose, pre-swap), 86.7% (thinking, 15.6 GiB swap), 70.6% (tool, 16.4 GiB swap) vs 5K</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Peak wall-clock E2E aggregate (5K)</div>
          <div class="kpi-val">{cell_ev('5K', 'tool', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} tok/s</div>
          <div class="kpi-sub">Tool syntax B=16; thinking peaks at {cell_ev('5K', 'thinking', 32, 'with_prefill_wall_agg_tps', '{:.1f}')} (B=32), prose at {cell_ev('5K', 'prose', 32, 'with_prefill_wall_agg_tps', '{:.1f}')} (B=32)</div>
        </div>
      </div>

      <div class="notice">
        <div class="notice-title">Read before quoting these numbers</div>
        <ul>
          <li><strong>Private local fork with built-in MTP speculative decoding:</strong> These runs used a private local <code>oMLX</code> 0.8.4 development fork (Wave 43, local commit {ev('env_and_config_redacted.json', 'software.omlx_git_sha', sw['omlx_git_sha'])}, not yet upstreamed) with custom Metal kernels and DSpark/PCTree speculative decoding on the checkpoint's built-in 8.05 GB MTP head (<code>mtp_enabled: true</code>, <code>dflash_enabled: false</code>; exact target-model verification). They do not represent stock upstream <code>oMLX</code> without drafting.</li>
          <li><strong>No quality or KL/perplexity testing in V1:</strong> <code>oQ2.5e</code> is a 2-bit/3-bit mixed-precision abliterated checkpoint, and Wave 43 converts <code>wo_a</code> (BF16 to MXFP8) and <code>lm_head</code> (BF16 to Q8) at load time. V1 verified speed and HTTP 0 errors only; no perplexity, KL-divergence, or NIAH retrieval tests ran in V1.</li>
          <li><strong>No summed per-slot raw aggregates:</strong> The raw JSON file includes a <code>raw_agg_tps</code> field that sums per-slot decode rates. Across B &gt;= 16, it exceeds wall-clock aggregate throughput by 22% to 151% due to staggered serial KV-cache restore and 192-token prefill amortization. This report excludes that field and uses wall-clock end-to-end aggregate throughput (<code>total_comp_tokens / wall_s</code>) alongside per-slot median raw decode.</li>
          <li><strong>Output truncation at max_tokens=192:</strong> 47 of 48 tool cells truncated before closing their tool-call tags (<code>tool_calls_total: 0</code>; only {ev('full_matrix_18199.json', 'cells.5K_tool_B32.tool_calls_total', '2 closed calls')} finished in <code>5K_tool_B32</code>), and all 48 thinking cells spent 191 to 192 of 192 tokens inside <code>&lt;think&gt;</code> with 0 final-answer content tokens.</li>
          <li><strong>Memory swap cliff and carryover at 750K:</strong> macOS swap stayed at {ev('full_matrix_18199.json', 'cells.5K_prose_B1.mem.swap_mb', '2,020 MiB')} (1.97 GiB) to 1.98 GiB through <code>750K_prose_B16</code>, then climbed by +18.70 GiB to {ev('full_matrix_18199.json', 'cells.750K_tool_B32.mem.swap_mb', '21,170 MiB')} (20.67 GiB) during 750K B=24-32 (with a 64 GB hot cache and co-resident <code>Qwen3.8-27B</code>). That swap carried over into <code>750K_thinking</code>, <code>750K_tool</code>, and the subsequent <code>1M</code> cold prefill.</li>
        </ul>
      </div>
    </section>

    <section id="roofline-notice">
      <h2>Engineering notice: weight-only active bytes and physical Speed-of-Light roofline (R=1, no drafting)</h2>
      <p>To separate hardware memory-bandwidth physics from engine efficiency and speculative decoding, <a href="data/compute_roofline_oq25e.py">compute_roofline_oq25e.py</a> parses <code>model.safetensors.index.json</code> and every safetensors header directly across all {ev('roofline_oq25e.json', 'total_safetensors_on_disk_gb', tot_disk_gb)} on disk ({ev('roofline_oq25e.json', 'dense_breakdown_mb.other_mb', '0.0 MB')} unclassified):</p>
      <ul>
        <li><strong>Engram tables offloaded to SSD:</strong> {ev('roofline_oq25e.json', 'engram_tables_ssd_offload_gb', engram_gb)}, leaving {ev('roofline_oq25e.json', 'non_engram_safetensors_on_disk_gb', non_eng_disk)} of non-Engram safetensors on disk ({ev('roofline_oq25e.json', 'non_engram_runtime_weights_gb', non_eng_rt)} after runtime <code>wo_a</code> MXFP8 and <code>lm_head</code> Q8 conversion; includes 0.97 GB vision/aligner and 8.05 GB MTP head).</li>
        <li><strong>40-layer always-read dense weights = {ev('roofline_oq25e.json', 'dense_always_read_gb', dense_gb)} per decode step:</strong> <code>wq_b</code> aff8 ({ev('roofline_oq25e.json', 'dense_breakdown_mb.wq_b_aff8', wqb_mb)}), <code>wo_b</code> aff8 ({ev('roofline_oq25e.json', 'dense_breakdown_mb.wo_b_aff8', wob_mb)}), <code>shared_experts</code> aff8 ({ev('roofline_oq25e.json', 'dense_breakdown_mb.shared_experts_aff8', sh_mb)}), runtime MXFP8 <code>wo_a</code> ({ev('roofline_oq25e.json', 'dense_breakdown_mb.wo_a_runtime_mxfp8', woa_rt)}; {ev('roofline_oq25e.json', 'dense_breakdown_mb.wo_a_disk_bf16', woa_bf)} BF16 on disk), runtime Q8 <code>lm_head</code> ({ev('roofline_oq25e.json', 'dense_breakdown_mb.lm_head_runtime_q8', lm_rt)}; {ev('roofline_oq25e.json', 'dense_breakdown_mb.lm_head_disk_bf16', lm_bf)} BF16 on disk), <code>wq_a + wkv</code> aff8 ({ev('roofline_oq25e.json', 'dense_breakdown_mb.wq_a_plus_wkv_aff8', wqa_mb)}), <code>engram.wkv</code> MXFP8 ({ev('roofline_oq25e.json', 'dense_breakdown_mb.engram_wkv_mxfp8', engw_mb)}), <code>hc_* + norms</code> ({ev('roofline_oq25e.json', 'dense_breakdown_mb.hc_and_norms', hc_mb)}), <code>router_gate</code> ({ev('roofline_oq25e.json', 'dense_breakdown_mb.router_gate', rg_mb)}), 8-layer DSA sparse <code>indexer</code> ({ev('roofline_oq25e.json', 'dense_breakdown_mb.indexer_8l_mb', idx_mb)}), and 4-layer KV <code>compressor</code> ({ev('roofline_oq25e.json', 'dense_breakdown_mb.compressor_4l_mb', cmp_mb)}).</li>
        <li><strong>40-layer routed MoE (384 experts, top-6):</strong> {ev('roofline_oq25e.json', 'routed_moe_per_unique_expert_mb', routed_mb)} per unique active expert across 40 layers ({ev('roofline_oq25e.json', 'routed_breakdown_per_expert_mb.w1', w1_mb)} w1 + {ev('roofline_oq25e.json', 'routed_breakdown_per_expert_mb.w3', w3_mb)} w3 + {ev('roofline_oq25e.json', 'routed_breakdown_per_expert_mb.w2', w2_mb)} w2).</li>
      </ul>

      <p><strong>Scope and provenance of the table below:</strong> Weight byte sizes are parsed directly from safetensors headers. The roofline is a <strong>short-context, weight-only (zero-KV-read) DRAM-bandwidth lower bound</strong>: it excludes per-step KV-cache reads (128-token local window, top-512 sparse global KV, and full-context indexer-K scans), intermediate activation traffic, Engram SSD lookups, and the 8.05 GB MTP head read during speculative steps. Sustained bandwidth (950 GB/s vs 1,024 GB/s theoretical peak) and B &gt; 1 skewed <code>E_unique</code> counts are modeling assumptions (exact uniform i.i.d. routing expectations are shown alongside in parentheses). The <code>B=1, 4, 8</code> R=1 no-draft numbers come from separate internal Wave 23/43 kernel profiling and are not logged inside <code>full_matrix_18199.json</code>; logged <code>dspark_off</code> runs arrive in V2 <code>oQ4e</code>.</p>

      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Batch B</th>
              <th>Assumed E_unique (uniform i.i.d.)</th>
              <th>Active weights / step (skewed)</th>
              <th>Weight-only SOL @ 950 GB/s (R=1)</th>
              <th>Prior internal R=1 ref (no draft)</th>
              <th>% of 950 GB/s SOL</th>
              <th>Pure engine gap</th>
            </tr>
          </thead>
          <tbody>
            {"".join(roof_rows_html)}
          </tbody>
        </table>
      </div>

      <p>Two practical conclusions follow from those numbers:</p>
      <ol>
        <li><strong>Single-stream B=1 without drafting has a hard weight-only ceiling of {ev('roofline_oq25e.json', 'roofline_r1_no_draft.0.sol_tps_at_950gbs_skewed', b1_sol_950)}</strong> at {ev('roofline_oq25e.json', 'assumed_sustained_dram_bw_gbs', '950 GB/s')} sustained DRAM bandwidth (or {ev('roofline_oq25e.json', 'roofline_r1_no_draft.0.sol_tps_at_1024gbs_skewed', b1_sol_1024)} at theoretical 1,024 GB/s), regardless of routing skew because <code>E_unique = 6</code> is exact at B=1. The B=1 raw decode speeds above 83.6 tok/s in thinking ({cell_ev('5K', 'thinking', 1, 'raw_med_per_slot', '{:.2f} tok/s')}) and tool syntax ({cell_ev('5K', 'tool', 1, 'raw_med_per_slot', '{:.2f} tok/s')}) happen because DSpark/MTP speculative decoding amortizes the {ev('roofline_oq25e.json', 'roofline_r1_no_draft.0.active_bytes_gb_skewed', b1_act_gb)} weight read across multiple accepted tokens per forward step.</li>
        <li><strong>Engine optimization is not finished:</strong> Without drafting, prior internal R=1 profiling reached {ev('roofline_oq25e.json', 'roofline_r1_no_draft.0.pct_of_950gbs_sol_skewed', b1_pct)} of 950 GB/s weight-only SOL at B=1 and {ev('roofline_oq25e.json', 'roofline_r1_no_draft.2.pct_of_950gbs_sol_skewed', b8_pct)} at B=8 ({ev('roofline_oq25e.json', 'roofline_r1_no_draft.0.headroom_ms', b1_head)} to {ev('roofline_oq25e.json', 'roofline_r1_no_draft.2.headroom_ms', b8_head)} per step lost to serial Metal dispatch barriers, dense/shared occupancy gaps, and software FP8 dequantization). At B=8 to B=16, 239 to 362 tok/s lies within the weight-only bandwidth ceiling even without drafting (depending on router skew), and any milliseconds recovered from that engine gap multiply on top of DSpark.</li>
      </ol>

      <figure class="chart">
        <img src="charts/06_sol_roofline_notice.png" alt="Weight-only physical Speed-of-Light decode roofline chart for oQ2.5e">
        <figcaption>Weight-only R=1 memory-bandwidth ceiling at 950 GB/s (skewed E_unique) vs prior internal R=1 pure-decode profiling and Wave 43 + DSpark 5K thinking E2E wall-clock aggregate. Because the orange E2E bars include KV restore, prefill, and queueing over 192 tokens, they act as conservative lower bounds against the pure-decode blue R=1 bars; B=1 raw decode markers show DSpark exceeding the 83.6 tok/s R=1 ceiling. Evidence: <a href="data/roofline_oq25e.json">roofline_oq25e.json</a>.</figcaption>
      </figure>
    </section>

    <section id="raw-decode">
      <h2>Per-slot raw decode throughput (tok/s, median)</h2>
      <p>Per-slot raw decode reports each request's server-measured <code>generation_tokens_per_second</code> (excluding prefill and queueing). Because DeepSeek-V4.1 pairs 128-token local sliding-window attention with top-k sparse global retrieval, pre-swap B=1 prose decode stayed nearly flat from 5K to 750K ({cell_ev('5K', 'prose', 1, 'raw_med_per_slot')} to {cell_ev('750K', 'prose', 1, 'raw_med_per_slot')} tok/s). Note two confounders visible in the curves: single-trial (<code>n=1</code>, <code>T=1.0</code>) DSpark acceptance variance causes small non-monotonic inversions (such as <code>50K_thinking_B1</code> at {cell_ev('50K', 'thinking', 1, 'raw_med_per_slot')} beating <code>5K_thinking_B1</code> at {cell_ev('5K', 'thinking', 1, 'raw_med_per_slot')}, and <code>750K_prose_B1</code> at {cell_ev('750K', 'prose', 1, 'raw_med_per_slot')} beating <code>150K_prose_B1</code> at {cell_ev('150K', 'prose', 1, 'raw_med_per_slot')}); and <code>750K_thinking</code> plus <code>750K_tool</code> ran with 15.62 to 16.35 GiB of swap inherited from <code>750K_prose_B32</code>.</p>

      <figure class="chart">
        <img src="charts/01_raw_decode_per_slot.png" alt="Per-slot raw decode throughput across concurrency and context">
        <figcaption>Median per-slot raw decode speed across B=1..32 and 5K..750K context for prose, thinking, and tool syntax. Shaded band marks the 750K B=24-32 swap zone. Evidence: <a href="data/full_matrix_18199.json">full_matrix_18199.json</a>.</figcaption>
      </figure>

      {build_mode_tabs("raw", "raw")}
    </section>

    <section id="wall-aggregate">
      <h2>Wall-clock end-to-end aggregate throughput (with prefill and KV restore)</h2>
      <p>Wall-clock aggregate output equals <code>total_comp_tokens / wall_s</code> across all B concurrent requests from initial client submission to final token completion. Every millisecond of shared-prefix KV reconstruction, uncached suffix prefill, queueing, and decode is included. Parentheses show median per-slot end-to-end speed.</p>
      <p>At 5K context, aggregate wall throughput reaches {cell_ev('5K', 'prose', 32, 'with_prefill_wall_agg_tps', '{:.1f}')} tok/s in prose (B=32), {cell_ev('5K', 'thinking', 32, 'with_prefill_wall_agg_tps', '{:.1f}')} tok/s in thinking (B=32), and {cell_ev('5K', 'tool', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} tok/s in tool syntax (B=16). In <code>5K_tool_B32</code>, several slots stopped early without closing tool tags ({ev('full_matrix_18199.json', 'cells.5K_tool_B32.total_comp_tokens', '4,898')} total tokens instead of 6,144) while stragglers ran to 192, pulling its wall aggregate ({cell_ev('5K', 'tool', 32, 'with_prefill_wall_agg_tps', '{:.1f}')} tok/s) below <code>5K_tool_B16</code> and <code>50K_tool_B32</code> ({cell_ev('50K', 'tool', 32, 'with_prefill_wall_agg_tps', '{:.1f}')} tok/s). At 150K, thinking ({cell_ev('150K', 'thinking', 16, 'with_prefill_wall_agg_tps', '{:.1f}')}) and tool ({cell_ev('150K', 'tool', 16, 'with_prefill_wall_agg_tps', '{:.1f}')}) peak at B=16 while prose edges higher at B=32 ({cell_ev('150K', 'prose', 32, 'with_prefill_wall_agg_tps', '{:.1f}')} vs {cell_ev('150K', 'prose', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} at B=16). From 250K to 750K, all three modes peak at B=16 ({cell_ev('250K', 'tool', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} at 250K, {cell_ev('500K', 'tool', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} at 500K, and {cell_ev('750K', 'tool', 16, 'with_prefill_wall_agg_tps', '{:.1f}')} at 750K).</p>

      <figure class="chart">
        <img src="charts/02_wall_e2e_aggregate.png" alt="Wall-clock end-to-end aggregate throughput across concurrency and context">
        <figcaption>Wall-clock end-to-end aggregate output (<code>total_comp_tokens / wall_s</code>) under a warm shared prefix. Summed per-slot raw decode rates are excluded. Evidence: <a href="data/full_matrix_18199.json">full_matrix_18199.json</a>.</figcaption>
      </figure>

      {build_mode_tabs("wall", "wall_agg")}
    </section>

    <section id="prefill">
      <h2>Prefill scaling and 1,000,000-token cold prefill</h2>
      <p>Prefill ran with CED prefill enabled (<code>deepseek_v41_ced_prefill_enabled: true</code>). Because oMLX aligns KV prefix cache blocks on 8,192-token boundaries, both <code>0 -&gt; 5K</code> (4,868 tokens) and <code>0 -&gt; 50K</code> ({ev('full_matrix_18199.json', 'cold_prefills.warm_50K_prose.prompt_tokens', '49,868')} tokens, {ev('full_matrix_18199.json', 'cold_prefills.warm_50K_prose.cached_tokens', '0')} cached) were full cold prefills. Incremental prefix caching begins at <code>50K -&gt; 150K</code> ({ev('full_matrix_18199.json', 'cold_prefills.warm_150K_prose.cached_tokens', '49,152')} cached tokens = 6 x 8,192), so the 150K to 750K rows report marginal prefill speed on the newly added chunk.</p>
      <p>The 1M run used a unique prefix with {ev('full_matrix_18199.json', 'cold_1m.cached_tokens', '0')} cached tokens at <code>temperature=0.0</code> and prefilled {ev('full_matrix_18199.json', 'cold_1m.prompt_tokens', c1m_pt)} tokens in {ev('full_matrix_18199.json', 'cold_1m.srv_prefill_s', c1m_pfs)} (6 min 18 s), averaging {ev('full_matrix_18199.json', 'cold_1m.srv_prompt_tps', c1m_tps)} server-side ({ev('full_matrix_18199.json', 'cold_1m.client_ttft_prefill_tps', c1m_ctps)} client TTFT). The cumulative 0 to 1M average is faster than the 500K to 750K marginal chunk ({ev('full_matrix_18199.json', 'cold_prefills.warm_750K_prose.srv_prompt_tps', '2,353.81 tok/s')}) because a full cold prefill averages fast early chunks (0 to 250K at 3,579 to 4,172 tok/s) with slower tail chunks above 500K.</p>
      <p><strong>1M post-prefill decode disclosure:</strong> After prefilling 999,928 tokens, the 1M request generated {ev('full_matrix_18199.json', 'cold_1m.completion_tokens', '16')} tokens in {ev('full_matrix_18199.json', 'cold_1m.srv_gen_s', '0.40 s')} at {ev('full_matrix_18199.json', 'cold_1m.raw_decode_tps', '39.86 tok/s')} server decode ({ev('full_matrix_18199.json', 'cold_1m.client_sse_decode_tps', '37.36 tok/s')} client SSE) and truncated at <code>"Final"</code> ({ev('full_matrix_18199.json', 'cold_1m.preview', 'preview')}, <code>finish_reason: "length"</code>) before printing the chapter number. That 39.86 tok/s figure reflects both a short 16-token generation window and 20.67 GiB of inherited swap from the immediately preceding <code>750K_tool_B32</code> cell; V2 tests sustained 512-token decode and 3-needle NIAH at 1M on a fresh server with 0 swap.</p>

      <figure class="chart">
        <img src="charts/03_prefill_curve_and_1m.png" alt="Prefill throughput and duration from 5K to 1M tokens">
        <figcaption>Left: cold prefills (teal: 0-&gt;5K, 0-&gt;50K, 0-&gt;1M) compared with marginal incremental chunks (blue: 150K..750K). Right: server prefill wall time per step. Evidence: <a href="data/full_matrix_18199.json">full_matrix_18199.json</a>.</figcaption>
      </figure>

      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Range</th>
              <th>Prompt tokens</th>
              <th>Cached tokens</th>
              <th>Uncached prefilled</th>
              <th>Server prefill time</th>
              <th>Server prefill speed</th>
            </tr>
          </thead>
          <tbody>
            {"".join(pf_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section id="ttft">
      <h2>Warm shared-prefix TTFT scaling</h2>
      <p>With a warm shared system prefix, time to first token is governed by KV-cache block restoration, uncached tail/suffix prefill, and request queueing. Median TTFT scales steeply with concurrency at long context: at 750K prose, median TTFT rises from {cell_ev('750K', 'prose', 2, 'med_ttft_s', '{:.2f} s')} at B=2 to {cell_ev('750K', 'prose', 16, 'med_ttft_s', '{:.2f} s')} at B=16 and {cell_ev('750K', 'prose', 32, 'med_ttft_s', '{:.2f} s')} at B=32 (p95 {cell_ev('750K', 'prose', 32, 'p95_ttft_s', '{:.2f} s')}).</p>
      <p>Notice that B=1 TTFT exceeds B=2 in all 12/12 prose and thinking tiers (up to 3.4x higher: {cell_ev('5K', 'prose', 1, 'med_ttft_s', '{:.2f} s')} vs {cell_ev('5K', 'prose', 2, 'med_ttft_s', '{:.2f} s')} at 5K, and {cell_ev('750K', 'prose', 1, 'med_ttft_s', '{:.2f} s')} vs {cell_ev('750K', 'prose', 2, 'med_ttft_s', '{:.2f} s')} at 750K). That inversion comes from 8,192-token KV block alignment: all three 5K B=1 cells were full cold prefills (<code>cached_tokens_med = 0</code>), and across 50K to 750K, B=1 prefilled 198 to 5,193 uncached tail tokens after warmup, whereas B=2..8 prose/thinking hit the warmed blocks and prefilled 25 to 33 median uncached tokens. In addition, <code>tool</code> mode was not pre-warmed at any tier, leaving <code>tool B=1</code> with 953 to 5,664 uncached tokens and <code>tool B=2</code> with 473 to 2,828 median uncached tokens.</p>

      <figure class="chart">
        <img src="charts/04_ttft_scaling.png" alt="Warm shared-prefix median TTFT scaling">
        <figcaption>Warm shared-prefix median TTFT across B=1..32 and 5K..750K context for prose and thinking. Evidence: <a href="data/full_matrix_18199.json">full_matrix_18199.json</a>.</figcaption>
      </figure>

      {build_mode_tabs("ttft", "ttft")}
    </section>

    <section id="memory">
      <h2>Unified memory and macOS swap behavior</h2>
      <p>With Engram tables SSD-offloaded ({ev('roofline_oq25e.json', 'engram_tables_ssd_offload_gb', engram_gb)}), baseline wired RAM at 5K B=1 sits at {cell_ev('5K', 'prose', 1, 'mem.wired_gib', '{:.2f} GiB')} with {ev('full_matrix_18199.json', 'cells.5K_prose_B1.mem.swap_mb', '2,020.19 MiB')} (1.97 GiB) of macOS swap. Swap stayed flat near baseline (1.97 to 1.98 GiB, ticking up +6 MiB total across 250K B=24-32) across the first 126 cells through <code>750K_prose_B16</code>. During {ev('full_matrix_18199.json', 'cells.750K_prose_B24.mem.swap_mb', '750K_prose_B24')} and <code>750K_prose_B32</code>, swap jumped to 15.62 GiB; by <code>750K_tool_B32</code>, wired RAM reached {cell_ev('750K', 'tool', 32, 'mem.wired_gib', '{:.2f} GiB')} and swap hit {ev('full_matrix_18199.json', 'cells.750K_tool_B32.mem.swap_mb', '21,170.12 MiB')} (20.67 GiB), a net rise of 19,149.93 MiB (+18.70 GiB).</p>
      <p>Because the server was not restarted between modes at 750K, <code>750K_thinking</code> B=1..24 (15.63 to 16.35 GiB swap) and <code>750K_tool</code> B=1..24 (16.35 GiB swap) ran with pre-existing swap inherited from <code>750K_prose_B32</code>, and the 1M cold prefill inherited 20.67 GiB swap from <code>750K_tool_B32</code>. Two V1 setup factors increased memory pressure: <code>hot_cache_max_size</code> was <code>64GB</code>, and <code>Qwen3.8-27B</code> (~27.4 GB) was present in the shared model directory. Also note that V1 recorded <code>vm_stat</code> immediately after each batch returned rather than polling mid-batch, so transient peaks during decode can exceed the post-batch values shown below.</p>

      <figure class="chart">
        <img src="charts/05_memory_and_swap.png" alt="Wired RAM and chronological macOS swap pressure">
        <figcaption>Left: post-batch wired RAM (max across 3 modes per context and concurrency). Right: chronological macOS swap across all 144 cells showing the exact onset at 750K_prose_B24 (+18.70 GiB total rise) and carryover into 750K thinking/tool. Evidence: <a href="data/full_matrix_18199.json">full_matrix_18199.json</a>.</figcaption>
      </figure>

      {build_mode_tabs("mem", "mem")}
    </section>

    <section id="limitations">
      <h2>Audit notes and known V1 limitations</h2>
      <p>Known V1 caveats found when auditing <code>full_matrix_18199.json</code> and <code>bench_full_matrix_18199.py</code> are documented in full in <a href="data/audit_and_limitations.md">data/audit_and_limitations.md</a>:</p>
      <ol>
        <li><strong>Excluded summed per-slot aggregates:</strong> <code>raw_agg_tps = sum(raw_list)</code> in the raw JSON exceeds wall-clock aggregate throughput by 22% to 151% at B &gt;= 16 (mixing staggered KV-restore non-overlap with 192-token prefill amortization) and is omitted from all charts and tables here.</li>
        <li><strong>Truncation at max_tokens=192 (tool and thinking):</strong> 47 of 48 tool cells stopped before closing tool calls (<code>tool_calls_total: 0</code>), <code>5K_tool_B32</code> had early stops (4,898 of 6,144 tokens), and all 48 thinking cells spent 191 to 192 tokens inside <code>&lt;think&gt;</code> (0 final-answer tokens).</li>
        <li><strong>8,192-token block alignment and cross-B suffix reuse:</strong> <code>5K B=1</code> had 0 cached tokens across all modes; <code>50K..750K B=1</code> prefilled 198 to 5,193 uncached tail tokens; <code>tool</code> was not pre-warmed at any tier; and restarting slot index <code>idx = 0..B-1</code> at each batch size dropped median uncached tokens to 3 to 10 at B=12 and ~2 across B=16..32.</li>
        <li><strong>Post-batch memory snapshots and +18.70 GiB swap carryover:</strong> Memory was sampled post-batch rather than continuously mid-batch, and swap triggered during <code>750K_prose_B24-B32</code> carried into <code>750K_thinking</code>, <code>750K_tool</code>, and <code>1M</code> cold prefill.</li>
        <li><strong>Synthetic repeating corpus:</strong> V1 prefixes came from an 8-sentence repeating synthetic template, which can raise speculative draft acceptance relative to high-entropy code or prose.</li>
        <li><strong>No quality, KL/perplexity, or NIAH evaluation:</strong> V1 did not measure quantization/abliteration quality on <code>oQ2.5e</code> (plus runtime <code>wo_a</code> MXFP8 and <code>lm_head</code> Q8), and the 1M prefill truncated at 16 tokens (<code>39.86 tok/s</code>) without multi-depth retrieval checks.</li>
        <li><strong>Private Wave 43 fork, DSpark/MTP, and n=1 trials:</strong> All matrix cells ran once at <code>temperature=1.0</code> on a private local <code>oMLX</code> fork ({ev('env_and_config_redacted.json', 'software.omlx_git_sha', sw['omlx_git_sha'])}) with built-in MTP speculative decoding enabled, producing small single-sample inversions and leaving logged <code>dspark_off</code> / <code>base_no_opt</code> ablations to V2.</li>
      </ol>
      <p>All seven items are addressed in the V2 benchmark runner currently executing on <code>niyazirsaliev/DeepSeek-V4.1-Flash-1017-oQ4e-mtp-uncensored</code> (B=1..16), which will be added to this site once finished.</p>
    </section>

    <section id="reproduce">
      <h2>Raw data, scripts, and configuration</h2>
      <ul>
        <li><a href="data/full_matrix_18199.json">data/full_matrix_18199.json</a>: verbatim 144-cell matrix, prefill logs, and 1M cold prefill record.</li>
        <li><a href="data/roofline_oq25e.json">data/roofline_oq25e.json</a>: weight-only active-byte breakdown parsed from safetensors headers and R=1 physical roofline.</li>
        <li><a href="data/env_and_config_redacted.json">data/env_and_config_redacted.json</a>: hardware identifiers, macOS/MLX versions, private fork commit SHA, launch env flags, and redacted model settings.</li>
        <li><a href="data/bench_full_matrix_18199.py">data/bench_full_matrix_18199.py</a>: V1 benchmark runner script (local home path redacted).</li>
        <li><a href="data/compute_roofline_oq25e.py">data/compute_roofline_oq25e.py</a>: safetensors header parser that generates <code>roofline_oq25e.json</code>.</li>
        <li><a href="data/audit_and_limitations.md">data/audit_and_limitations.md</a>: full V1 audit notes and V2 changes.</li>
      </ul>
    </section>

    <footer>
      Matrix and prefill figures are rendered directly from raw JSON measurements in <code>data/</code>. Every linked value resolves via <a href="evidence.html">evidence.html</a> to its source key.
    </footer>
  </div>
""" + js_script

(ROOT / "index.html").write_text(html)

readme = f"""# DeepSeek-V4.1-Flash benchmarks on Apple M5 Ultra (512 GB)

Static GitHub Pages site and raw measurement files for `DeepSeek-V4.1-Flash-1017` running on an Apple Mac Studio M5 Ultra (`{hw['hw_model']}`, {hw['gpu_cores']}-core GPU, {int(hw['unified_memory_gib'])} GiB unified memory) with a private local `oMLX` 0.8.4 development fork (Wave 43, local commit `{sw['omlx_git_sha']}`, not yet upstreamed).

## Published datasets

1. **V1 `oQ2.5e` (`apetersson/DeepSeek-V4.1-Flash-1017-Abliterated-MLX`)**: published now.
   - 144/144 matrix cells (`prose`, `thinking`, `tool` x `5K..750K` x `B=1..32`), 0 errors. Speed and stability only (no perplexity, KL-divergence, or NIAH quality evaluation in V1).
   - 1,000,000-token cold prefill (`999,928` tokens, `0` cached, `T=0.0`): `{c1m_tps}` server average (`{c1m_pfs}`), followed by 16-token decode at `{C1M['raw_decode_tps']:.2f} tok/s` under inherited swap.
   - Weight-only active-byte breakdown and R=1 physical Speed-of-Light decode roofline parsed from `model.safetensors.index.json`.
   - Full list of V1 methodological caveats in [`data/audit_and_limitations.md`](data/audit_and_limitations.md).
2. **V2 `oQ4e-mtp-uncensored` (`niyazirsaliev/DeepSeek-V4.1-Flash-1017-oQ4e-mtp-uncensored`)**: in progress (real non-repetitive source-code corpus, B=1..16, 3-needle NIAH from 50K to 1M, schema-validated tool calls, overlap-window aggregates, `n=3` variance anchors, and logged DSpark/Wave43 ablations). Will be added to this repo once complete.

## Repository layout

- `index.html`, `evidence.html`, `style.css`: static site where every numeric claim links to its exact JSON record.
- `charts/`: 6 matplotlib figures generated directly by `generate_charts.py`.
- `data/full_matrix_18199.json`: raw V1 measurements.
- `data/roofline_oq25e.json`: weight-only active bytes and physical R=1 roofline.
- `data/env_and_config_redacted.json`: hardware/software versions, flags, and redacted model settings.
- `data/bench_full_matrix_18199.py` & `data/compute_roofline_oq25e.py`: V1 runner and roofline verification scripts.
- `data/audit_and_limitations.md`: full V1 audit notes and limitations.
"""

(ROOT / "README.md").write_text(readme)
print("Rebuilt index.html and README.md successfully.")
