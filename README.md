# DeepSeek-V4.1-Flash benchmarks on Apple M5 Ultra (512 GB)

Static GitHub Pages site and raw measurement files for `DeepSeek-V4.1-Flash-1017` running on an Apple Mac Studio M5 Ultra (`Mac17,15`, 80-core GPU, 512 GiB unified memory) with a private local `oMLX` 0.8.4 development fork (Wave 43, local commit `6562345`, not yet upstreamed).

## Published datasets

1. **V1 `oQ2.5e` (`apetersson/DeepSeek-V4.1-Flash-1017-Abliterated-MLX`)**: published now.
   - 144/144 matrix cells (`prose`, `thinking`, `tool` x `5K..750K` x `B=1..32`), 0 errors. Speed and stability only (no perplexity, KL-divergence, or NIAH quality evaluation in V1).
   - 1,000,000-token cold prefill (`999,928` tokens, `0` cached, `T=0.0`): `2,647.63 tok/s` server average (`377.67 s`), followed by 16-token decode at `39.86 tok/s` under inherited swap.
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
