# Application: respiratory rate in the PhysioNet/CinC Challenge 2019 data

Section 5 of the paper and Supplementary Section S7. The data are open (doi:10.13026/v64v-d857, CC BY 4.0) and
are not included. This folder holds the code, the list of design patients and aggregate output.

## Files

    code/build_cinc_mixed.py        cohort: eligibility, series, blocks and rotations
    code/run_block.sh               one block: networks, first stage, second stage
    code/application/               fit_population.py (networks), run_application.py (first stage, analytic
                                    calibration, score-scale reference; it also computes a tolerance-null analysis,
                                    which the paper does not report), make_figures.py, prepare_cohort.py
    code/apply_second_stage.py      the second stage in every rotation of a block
    code/offsets_by_rotation.py     fitted law of offsets by rotation (aggregate) and estimated offsets
    code/summarise_cinc.py, code/report_cinc.py     tables, figures and numbers of the paper; report_cinc.py writes
                                    the figure files of the paper, among them the two rows of Figure 5
    code/level_only_screen.py       the two-stage screen on the level score alone (Section 5, on the outcome)
    code/readme_figures.py          the twelve figures of results/figures/, figure_notes.md and the tables by
                                    rotation
    code/cinc2019/                  prepare_cinc.py (reading the data), outcome_test.py (of which report_cinc.py uses the
                                    exact conditional estimate and the exact intervals), list of design patients,
                                    manifest of the data files
    code/simulations/               the modules of simulation_study/simulations that the application uses,
                                    identical copies
    code/config_run.json            settings of the run
    code/matched_inputs.py, match_law.py, rho_tables.py, matched_sim.py, summarise_matched.py
                                    the simulation at the dimensions of the application (Supplementary Section S5.5)
    results/numbers.json            every number of Section 5 and Supplementary Section S7
    results/tab_cinc_*.tex          bodies of the tables of Supplementary Section S7 (blocks, outcome, kinds, rankings);
                                    tab_cinc_lengths.tex, the selections by length of the series, is not printed
    results/level_only.json, level_only_by_rotation.csv     output of level_only_screen.py
    results/paper_figures/          the two files of Figure 5 as report_cinc.py writes them
                                    (cinc_patient_maps_counts, cinc_trajectories_defg); the diagnostics of
                                    Supplementary Section S7 are drawn in fig1 to fig4 of results/figures/
    results/counts_by_block.csv, counts_by_rotation.csv, law_by_rotation.csv, blocks_manifest.csv, cohort_summary.json
    results/figures/                output of readme_figures.py (below)
    matched_simulation/inputs/      rotations.csv, phis.npy, data_summaries.json, matched_law.json, rho_tables.npz,
                                    series_length_counts.csv
    matched_simulation/results/     replicates.csv (one row per simulated cohort), summary_matched.json

## Figures, notes and tables (`results/figures/`)

`figure_notes.md` says what each of the twelve figures shows, with its numbers.

| File | Shows | In the paper |
| --- | --- | --- |
| `fig1_calibration_qq` | quantiles of the whitened residuals before and after the first stage, calibration and screened patients | Supplementary Section S7 (`cinc_calibration_qq`) |
| `fig2_residual_dependence` | residual autocorrelation before and after whitening, with the AR(1) expectation | Supplementary Section S7 (`cinc_residual_dependence`) |
| `fig3_population_fit` | held-out agreement of fitted mean and SD | Supplementary Section S7 (`cinc_population_fit`) |
| `fig4_patient_reference` | estimated offsets of the screened patients with the fitted law of the offsets of typical patients | Supplementary Section S7 (`cinc_patient_reference`) |
| `fig5_patient_map`, `fig6_patient_map_two_stage` | level and volatility scores with the selection boundary, first stage and two-stage analysis; the script writes them, and the stored file is the next one | panels (a) and (b) of Figure 5 |
| `fig5_6_patient_maps` | the two maps side by side | panels (a) and (b) of Figure 5 |
| `fig7_signatures` | reported signatures of the selected patients with their unshrunken estimates; the shaded rectangle is the region of the tolerance-null analysis, which the paper does not report | |
| `fig8_trajectories` | series of three selected patients and of one who is not selected, with fitted mean and SD band | panels (d) to (g) of Figure 5 (`cinc_trajectories_defg`) |
| `fig9_analysis_agreement` | patients selected by each analysis in each rotation | |
| `fig10_discovery_curve` | patients selected against the nominal level | |
| `fig11_outcomes`, `fig11_outcomes_by_kind` | patients with the sepsis label among selected and other patients, and by kind of selection for both analyses | numbers of Section 5 and of the Supplementary Tables on the outcome |
| `fig12_label_among_top` | patients with the sepsis label among the k patients ranked highest in each rotation, by the level score or the radius of the first stage or of the two-stage analysis; patients whose series ends within the first 48 hours of the record | panel (c) of Figure 5; the table of rankings of Supplementary Section S7 |

The analysis has 105 rotations, so the maps show all screened patients in one panel, with the range of the
selection boundary over the rotations. `fig4_patient_reference` shows the reference of the second stage, the law
of the offsets of typical patients. The outcome is a label, so `fig11_outcomes` shows proportions with exact
intervals. Figure 5 of the paper is two files, which `report_cinc.py` writes in `work/report/figures/` and which
are copied to `results/paper_figures/`: `cinc_patient_maps_counts.pdf`, its upper row with panels (a) to (c), and
`cinc_trajectories_defg.pdf`, its lower row with panels (d) to (g). The numbers in panel (b) are the two-stage
selections by the coordinate and sign of the larger score.

Tables, one row per rotation and no patient identifier: `summary_by_rotation.csv` (cohort sizes, working
correlation, first-stage location and scale, SD of the normal scores, fitted law of offsets, final
standardisation, numbers selected by each analysis and by coordinate of larger score), `agreement.csv`,
`discovery_curve.csv`; and `outcome_summary.csv`. `label_among_top.csv` has the counts of Figure 12 for every k,
summed over the rotations, also for the series that end within 60 hours. In these tables `first_stage` and
`two_stage` are the two analyses of the paper, and `score_scale_reference` is the score-scale reference.

## The screen on the level score alone

`level_only_screen.py` applies scalar SLOPE to the two-stage level scores of the screened patients of each
rotation, with the two-sided Gaussian critical values of the BH procedure at the working level 0.9 q of the
two-stage procedure (q = 0.05), and compares its selection with that of group SLOPE on the two-stage pairs.
`results/level_only.json` holds the numbers of Section 5: 185 patients selected on the level score alone, 164 of
the 309 patients of the two-stage analysis not among them, 37 of these 164 with the sepsis label (22.6%), and
1493 of the 21,737 patients selected by neither screen (6.9%).

## Names in the code

| In the code | In the paper |
| --- | --- |
| `fs`, `selected_fs`, `normal_score` | the first stage |
| `stage2`, `selected_stage2`, `ts` in `report_cinc.py`, `apply_second_stage.py`, `second_stage.py` | the second stage; the two-stage procedure at the working level 0.9 q |
| `ts0`, `selected_ts0`, `ss`; `two_stage` in `run_application.py` and in the files it writes | the score-scale reference |
| `analytic` | the analytic calibration |
| `tolerance` | a tolerance-null analysis that the workflow also computes; the paper does not report it |

## Reproducing

    python3 -I code/build_cinc_mixed.py --data <folder with training_setA and training_setB> --out work
    cp code/config_run.json work/config_run.json
    for b in $(ls work/blocks); do bash code/run_block.sh $b; done
    python3 -I code/offsets_by_rotation.py --work work --tables tables
    python3 -I code/summarise_cinc.py --work work
    python3 -I code/report_cinc.py --work work --out work/report
    python3 -I code/level_only_screen.py --work work --out work/level_only
    python3 -I code/readme_figures.py --work work --out work/figures

    python3 -I code/matched_inputs.py --work work --out matched
    python3 -I code/match_law.py matched
    python3 -I code/rho_tables.py matched
    python3 -I code/matched_sim.py --folder matched --tables tables \
        --cells null_pool_proc:800 null_pool:600 null_gauss_proc:400 out_pool_proc_k5:250 out_pool_proc_k4:250 --workers 2
    python3 -I code/summarise_matched.py matched work

`run_block.sh` reads the working folder from the variable `W` (the folder that contains `code/`, `work/` and
`tables/`; by default the folder above `code/`). `tables/` holds the reference functions of the final
standardisation; a function that is not there is computed and stored. The simulation takes about an hour and
three quarters on two cores.

The working folder holds patient-level files (cohorts, fitted values, scores and estimated offsets of every
patient). They are not copied here. Two inputs of the simulation are of that kind and are written by
`matched_inputs.py`: `lengths.npy`, the series lengths of the screened patients, and `pool_resp_current.npy`, the
pooled standardised residuals of the calibration patients of the first rotation of every block.
`matched_law.json` holds the three laws of offsets of the simulation: `pool` and `gauss` are written by
`match_law.py`; `pool_proc` and `gauss_proc` were set by hand so that the law fitted by the second stage in
simulated cohorts is close to the laws fitted in the application (Supplementary Section S5.5).
