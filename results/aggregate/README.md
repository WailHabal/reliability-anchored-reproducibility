# Aggregate public results

This folder contains aggregate, non-participant-level summaries only.

It deliberately excludes:

- visit-level MASI distributions;
- observed-vs-predicted coordinate rows;
- adjacent-pair rows;
- repeated OOF prediction rows;
- individual high-MASI case rows;
- individual rater rows;
- patient-derived image panels.

See `provenance/00_ST_public_exclusion_inventory.csv` for the 00_ST files deliberately not copied into the public aggregate layer.

The historical Run B summary reproduces all fields of the archived R113 summary except the checkpoint path. It belongs to the earlier A/B/C ablation cohort, not the canonical clean cohort. No metric was recalculated.
