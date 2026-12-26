# Code and results

Paper: *Beyond the Mean: FDR-Controlled Discovery of Subjects with Atypical Level or Volatility after Flexible
Baseline Learning*.

| Folder | Content |
| --- | --- |
| `simulation_study/` | Code and results of the simulation study (Section 4, Supplementary Sections S5 and S6): the six experiments of the main study, the report script that writes the figures, the complete tables and the numbers quoted, the checks of the final standardisation, the study with series of 12 and 24 epochs, and the boundary experiment, the comparison of reported signatures and the null tails of the radius. |
| `application/cinc2019/` | Code and aggregate results of the application (Section 5, Supplementary Section S7) and of the simulation at the dimensions of the application. The data are open and are not included; no file here has a row per patient. |

Each folder has a README with its files and the commands that reproduce its results. File names that the
supplement gives without a folder, such as `simulations/check_studentized_tails.py`, are relative to
`simulation_study/`. The file `complete_tables.pdf` gives every cell of the boundary experiment at both nominal levels and
the design of the experiment on reported signatures.

`simulation_study/simulations/results/reference_tables/` holds the reference functions of the final standardisation for
every size of reference set used in the paper; a function that is not there is computed and stored by the code.

## Where the numbers of the paper come from

| In the paper | File |
| --- | --- |
| Sections 4.2 to 4.4; Supplementary Sections S5.3 and S5.4; Supplementary Table S2 | `simulation_study/report/numbers.json` (each number with the rule that gives it) |
| Complete tables of Supplementary Section S5.7 (Tables S3 to S15) | `simulation_study/report/supplement_tables.tex` (by nominal level; the supplement prints them by experiment) |
| Figure 2 (`ms_robustness`), Figure 3 (`ms_neural`); Supplementary Figures S3 (`ms_contamination`) and S4 (`ms_typical`) | `simulation_study/report/figures/` |
| Section 4.5, Figure 4 (`task_boundary`), Supplementary Section S5.6 and Table S18: boundary experiment | `simulation_study/report_boundary_signatures/`; every cell at both nominal levels is in `boundary_all_cells.csv` |
| Supplementary Section S6 and Table S19: reported signatures | `simulation_study/report_boundary_signatures/tab_signature_comparison.tex` |
| Supplementary Figure S2 (`null_tails`) | `simulation_study/figures/`, `simulation_study/simulations/results/null_tails.csv` |
| Checks of the final standardisation (Supplementary Sections S2 and S4.1) | `simulation_study/simulations/checks/results/` |
| Supplementary Section S5.5, series of 12 and 24 epochs; Supplementary Tables S16 and S17 | `simulation_study/short_series/report/` |
| Supplementary Section S5.5, cohorts at the dimensions of the application; Section 5, last paragraph | `application/cinc2019/matched_simulation/results/summary_matched.json` |
| Section 5; Supplementary Section S7 and Tables S20 to S23 | `application/cinc2019/results/numbers.json`, `tab_cinc_*.tex`, `figures/` |
| Section 5, the screen on the level score alone | `application/cinc2019/results/level_only.json` |
| Figure 5 | `cinc_patient_maps_counts.pdf` (upper row) and `cinc_trajectories_defg.pdf` (lower row) of `application/cinc2019/results/paper_figures/`, written by `application/cinc2019/code/report_cinc.py` |

Section, table and figure numbers are those of the submitted version.

## Names in the code

Arms, columns and keys in the code and in the result files have short names. The table gives the terms of the paper.

| In the code | In the paper |
| --- | --- |
| `second_stage.py`, `second_stage_parts/`, arm `TS`, `ts` (short-series study), columns `stage2_*`, `selected_stage2` | the second stage; the two-stage procedure at the working level 0.9 q |
| arm `TSq`, `stage2_q`, `tsq` | the two-stage pair at the level q |
| arm `NS`, `fs` | the first stage |
| arm `TS0`, `ts0`, `ns` (short-series study), `score_scale_pairs`, columns `score_ref_*` | the score-scale reference |
| arm `PL` | the second stage applied to the analytic pair |
| arm `oracle` | the benchmark |
| `rho_stage1`, `rho_stage2` | working correlation of the first and of the second stage |
| `stage2_tau_a`, `stage2_tau_c`, `stage2_r` | standard deviations and correlation of the fitted law of offsets, in units of the sampling standard deviation of a root |
