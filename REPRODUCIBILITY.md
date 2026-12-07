# Reproducibility

## Public reproducibility layer

The public layer supports:

1. inspection of source code and configuration;
2. synthetic fixture generation;
3. schema and split-integrity checks;
4. finite-metric smoke tests;
5. verification that aggregate result files contain no obvious participant-level rows.

It does not support exact reproduction of manuscript numerical results because the real images, labels, split assignments, predictions, checkpoints, and embeddings are restricted.

## Locked environment reported for scientific analyses

See `provenance/software_environment.txt` and `requirements-lock.txt`.

## Seeds

See `provenance/random_seeds.yaml`.

## Public smoke test

```bash
python scripts/generate_synthetic_fixture.py
python scripts/run_public_smoke_test.py --data-dir examples/synthetic
pytest -q tests/
```

The included smoke test exercises a synthetic mean predictor and basic validation/metrics utilities; it is not a ConvNeXtV2 training test or a longitudinal responsiveness test. Correlation is undefined for a constant predictor and calibration is not identifiable in that case. Historical scripts retain redacted path placeholders and may require the restricted archive and additional execution dependencies.

`RELEASE_MANIFEST.tsv` and `provenance/sha256_manifest.csv` list SHA-256 digests of the distributed payload, excluding the two manifest files themselves. Git metadata and runtime caches are not part of the release payload.

## Model execution smoke test (synthetic only)

```bash
python scripts/run_model_execution_test.py --mode tiny
```

The test executes the existing A/B/C branches of the historical 08cV2 training routine for two epochs with a small test backbone. It checks checkpoints, finite outputs, validation/test alignment and adjacent-visit calculations. The optional `--mode full --arms A` uses the recorded ConvNeXtV2 backbone with random weights and 320-pixel images; this mode passed for Run A on a separate local Windows/CUDA environment; the historical environment has not been rerun. No real study data or performance thresholds are used. Temporary training artefacts are deleted automatically. See `provenance/scientific_reproducibility_status.md` for outstanding source and equivalence requirements.

## Recovered sources (Stage 2)

`src/historical_scientific_code/` now includes R113, the earlier S6 Kelvin bundle, and corrected R09 v3. See `provenance/recovered_source_inventory_stage2.csv` and the bundle READMEs. These are source snapshots, not a new scientific freeze. The final S6 statistical source remains outstanding; no later statistical settings were substituted. Historical paths must be configured in the restricted environment. Do not publish outputs containing real participant-derived rows or representations.

## Stage 3 review candidate

All 51 publication outputs are mapped, with 36 full and one partial supplementary table transcription. Three tables are excluded. See `provenance/analysis_to_output_map.csv`, `provenance/code_owner_confirmation_register.csv` and `results/aggregate/reproducibility_audit/`. The 15-fold scalar audit is complete; no claim of full scientific equivalence is made. This candidate is not an approved public release.
