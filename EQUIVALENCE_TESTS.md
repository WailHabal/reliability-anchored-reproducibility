# Public-code equivalence tests

This file records how the public release relates to the frozen scientific code.

## Current status

This is a public-deposition candidate. Historical scientific scripts were path-sanitised for public review. Path sanitisation is intended to be non-behavioural, but exact numerical equivalence can only be checked inside the restricted archive.

## Required before final v1.0.0

- Record scientific release identifier.
- Record public release identifier.
- Complete `provenance/code_change_register.csv`.
- For each executable change, state whether it can affect numerical output.
- For non-behavioural path/configuration changes, verify unchanged metrics or declare that equivalence cannot be demonstrated publicly.
- If equivalence cannot be demonstrated, retain the historical behaviour in the restricted archive and label any public correction as post-analysis software maintenance.

## Editorial cleanup

The source comments and module documentation were edited without changing training or evaluation logic. The parsed Python syntax trees of the edited historical scripts were identical after excluding leading module docstrings. The public privacy-audit utility was updated separately. No new training, numerical equivalence test against restricted data, or scientific result reproduction was performed.

## Synthetic execution extension

The unchanged historical runner passed its two-epoch A/B/C branch checks with a test-only tiny backbone. Historical source files are byte-identical to the prior clean candidate. This verifies execution paths, not full-model or restricted-data equivalence. The original R113 source has since been recovered; exact executed-source identity and the final S6 implementation remain unverified. See `provenance/synthetic_execution_test.json` and `provenance/scientific_reproducibility_status.md`.

## Stage 2 source integration

R113 matches all archived configuration fields and the archived rerun command. Reversing the three path substitutions restores its original Python AST. The S6 analysis scripts and utility test are byte-identical to the recovered Kelvin source; four config paths per configuration are substituted. R09 v3 and the S6 training reference are path-sanitised; original-source and public hashes are recorded in `provenance/recovered_source_inventory_stage2.csv`. No original aggregate result or pre-existing historical Python source is changed. No original-data numerical reproduction is claimed.

R09 path-only substitutions were reversed and the Python ASTs matched both recovered original scripts, including the semicolon separator in the source-root list. The R113 aggregate summary was copied field-for-field from the original summary except for its checkpoint path.

## Stage 3 audit evidence (7 December 2026)

The unchanged full-backbone synthetic harness passed for Run A on local Windows CUDA. The 198 historical input hash checks passed as recorded in the saved preflight output. All 15 restricted checkpoint audits completed with strict loading, current tensor equality for 1,918 validation/test instances and FP32 reproduction of all 1,918 archived S6 scalar predictions at 0.001 MASI tolerance. Original CV BF16 agreement was 1728/1,918, not complete. These checks used recovered restricted sources, not the path-sanitised public source as an end-to-end scientific rerun. Historical image bytes, complete embeddings, final statistical provenance and public-code restricted-data equivalence remain unresolved. See aggregate audit evidence. No historical executable or original aggregate was changed in this integration.
