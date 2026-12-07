# Reliability-Anchored MASI

Machine-learning code and aggregate research results accompanying **Validating Quantitative Imaging Biomarkers with Reliability-Anchored Analysis: A Melasma Severity Case Study**.

The modelling programme investigates image-only Melasma Area and Severity Index (MASI) estimation from three VISIA views, with patient-grouped evaluation, high-MASI failure diagnostics, regional modelling, and embedding-based analyses. The repository documents the completed research programme rather than a clinical deployment tool or a newly trained model.

**Repository status:** v1.0.0 candidate for private staging. Public release is pending institutional approval, software licensing, contributor confirmation and the scientific freeze.

## Repository contents

| Location | Purpose |
|---|---|
| `src/historical_scientific_code/` | Recovered training, evaluation, diagnostic, CV, S6 and dataset-audit source snapshots |
| `configs/` | Recorded model configurations, CV protocol and statistical settings |
| `src/data_validation/`, `src/models/`, `src/evaluation/` | Public test and evaluation utilities |
| `examples/synthetic/` | Artificial 30-participant, 65-visit, 195-image fixture |
| `scripts/`, `tests/` | Fixture generation, execution tests, validation and privacy checks |
| `results/aggregate/` | Aggregate results, supplementary table transcriptions and reproducibility evidence |
| `provenance/` | Source inventories, output mapping, ownership status, change records and environment information |
| `RELEASE_MANIFEST.tsv` | SHA-256 digests and sizes of the distributed payload |

## Execution tests

The basic fixture and schema tests use the dependencies in `pyproject.toml` (plus pytest). From the repository root, in a dedicated Python environment:

```bash
python -m pip install numpy pandas pillow scikit-learn scipy matplotlib pyyaml pytest
python scripts/run_public_smoke_test.py --data-dir examples/synthetic
python -m pytest -q tests/
python scripts/privacy_audit_public_release.py --repo-root .
```

The synthetic fixture is already included. To regenerate it, run `python scripts/generate_synthetic_fixture.py` before the smoke test. The fixture is entirely artificial and is not a surrogate for the actual study cohort.

For training-path execution tests, install compatible PyTorch, torchvision and timm in addition to the basic dependencies. The historical environment is documented in `requirements-lock.txt`, `environment.yml` and `provenance/software_environment.txt`. CUDA-specific wheels require the appropriate package index; for the recorded CUDA 12.4 wheel versions the PyTorch installation command is:

```bash
python -m pip install torch==2.4.0+cu124 torchvision==0.19.0+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install timm==1.0.25
```

These commands identify the recorded versions; a fresh installation of the full historical environment has not been tested as part of this packaging step.

```bash
python scripts/run_model_execution_test.py --mode tiny
python scripts/run_model_execution_test.py --mode full --arms A
```

The tiny mode exercises the A/B/C branches of the historical 08cV2 runner using a test backbone. Full mode uses the ConvNeXtV2 backbone with random weights and 320-pixel synthetic images. The full Run A test passed on a separate Windows/CUDA system. Neither test establishes clinical accuracy or reproduces the original R113/R115 training runs. Historical scripts contain redacted path placeholders and require authorised inputs for scientific execution.

## Reproducibility evidence

The later diagnostic audit verified 198 historical-file fingerprints, all 1,083 current image paths, and preprocessing tensor agreement across 1,918 validation/test visit instances. FP32 S6-order inference reproduced all 1,918 archived S6 scalar predictions within 0.001 MASI; BF16 CV-order inference reproduced 1,728 of 1,918 original CV predictions within that tolerance. These are repeated-fold visit instances, not independent participants. Precision differences are strongly supported as the principal explanation for the historical scalar discrepancy. Historical image-byte identity, complete embedding equivalence and the final statistical implementation remain unverified.

See [audit evidence](results/aggregate/reproducibility_audit/), [reproducibility status](provenance/scientific_reproducibility_status.md) and [equivalence tests](EQUIVALENCE_TESTS.md). No original scientific results have been replaced.

## Publication mapping and data availability

The [analysis-to-output map](provenance/analysis_to_output_map.csv) covers 51 publication outputs. Aggregate supplementary tables include 36 complete transcriptions and one partial transcription; three are excluded. These are not independently recomputed publication tables. Some final statistical scripts and code ownership are unconfirmed. The repository does not claim to recreate every paper figure or table.

Real VISIA images, participant/visit/rater/pair-level records, split assignments, individual predictions, trained checkpoints and embeddings are not distributed. Exact scientific reruns require authorised access to the restricted research materials. See [Data availability](DATA_AVAILABILITY.md).

## Licence and citation

See [licence status](LICENSE_PENDING.md), [third-party notices](THIRD_PARTY_NOTICES.md) and [citation metadata](CITATION.cff). The candidate metadata and licence must be confirmed before public GitHub or Zenodo release. The [release checklist](provenance/release_readiness_checklist.md) records the outstanding gates.
