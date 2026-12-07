# R09 source-data and image-metadata audit provenance: public summary

Extraction performed locally on the restricted Windows dataset on 2026-09-02.

The public repository includes the recovered corrected v3 source and aggregate R09 outputs only. The local execution provenance reports an interactive run, so exact source identity is not independently verified. The restricted run used the final `checkpoint_1_clean_361` split files:

- `split_train.csv`
- `split_val.csv`
- `split_test.csv`

Definitions:

- unique patient counting: `patient_group_id`;
- visit counting: `visit_id`;
- image path fields: `img_path_1`, `img_path_2`, `img_path_3`;
- visit-date parsing: `visit_yyyymmdd`;
- no image-derived inference was performed.

Not recoverable from audited source tables/files:

- age at first eligible visit;
- recorded sex distribution;
- separate Fitzpatrick III versus IV counts;
- structured treatment information;
- upstream participant-flow denominator and mutually exclusive exclusion counts.

Raw source paths, unrestricted dates, source manifests and patient-level data remain restricted.
