# R09 corrected source-data audit (v3)

Recovered corrected v3 script and its historical local launcher. Paths are placeholders. Set the four environment variables `MELASMA_SPLIT_DIR`, `MELASMA_IMAGE_ROOT`, `MELASMA_SOURCE_ROOTS` (semicolon-separated), and `MELASMA_AUDIT_OUT` explicitly in an authorised restricted environment before executing the main script. Do not execute the launcher unchanged. It is retained as historical source, not a portable launcher. Restrict the source roots to the same authorised source directories used for the historical run.

The corrected local provenance dated 2026-09-02 reports no genuine age field and no upstream source denominator. It identifies the script as interactive; the contemporaneous executable hash is unavailable. The v3 implementation excludes image-count fields from age detection and excludes derived prediction tables from upstream-flow detection. The older audit version is not included. The original reported aggregates are unchanged.

This workflow reads restricted files and writes provenance that may include sensitive source information. Never publish its raw outputs. Only the separately reviewed aggregate summary in `results/aggregate/supplement_data_audit/` is provided here.
