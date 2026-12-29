# Simulation study

Section 4 of the paper and Supplementary Sections S5 and S6. The main study has six experiments, 101 cells and
43,900 cell-repetitions (Sections 4.2 to 4.4); the boundary experiment (Section 4.5), the experiment on reported
signatures (Supplementary Section S6) and the null tails of the radius (Supplementary Section S5.3) do not involve
the two-stage calibration and have records of their own.

## Files

    run_main_study.sh                      start, status, finalise and stop of the runs of the main study
    simulations/main_study.py              runner of the main study: arms, batches and experiment H (typical patients
                                           that differ)
    simulations/main_designs.py            experiments R, G, S, K and N: designs, random streams, cohorts, networks
    simulations/simulation_base.py         trajectories, fitted population functions, first stage, pairs
    simulations/calibrated_slope.py        pivots, penalties, SLOPE and group SLOPE, and effects in physical units
                                           (unshrunken_effects, radial_signature)
    simulations/two_stage.py               the reference routine; its `score_scale_pairs` is the score-scale reference
    simulations/second_stage.py            the second stage for cohorts with series of different lengths
    simulations/second_stage_parts/        the second stage (Supplementary Section S4.1)
        stage1_reference.py                    calibration constants shrunk towards the cohort; working correlation
        integrated_stage.py                    the two pivots, their roots and slopes
        rosenblatt_pairs.py                    law of offsets and the pairs referred to it: steps 1 to 5
        predictive_reference.py                final standardisation and reference function F_n: step 6
        reference_regression.py                the reference routine with a linear term
        reference_fit.py                       the reference routine in the form in which the second stage calls it
    simulations/core.py                    random streams, error measures, BH procedure, summaries
    simulations/main_study_finalise.py, main_study_tables.py, main_study_progress.py     summaries of the runs
    simulations/boundary_experiment.py     runner of the boundary experiment
    simulations/signature_experiment.py    runner of the experiment on reported signatures
    simulations/figure_null_tails.py       the null tails of the radius; writes figures/null_tails.pdf and
                                           simulations/results/null_tails.csv
    simulations/check_studentized_tails.py, check_reference_law_shift.py     two numerical checks quoted in Supplementary
                                           Sections S4 and S2; the first prints its result, which is stored in
                                           simulations/results/studentized_tails.txt, and the second writes
                                           simulations/results/reference_law_shift.csv
    simulations/checks/check_final_reference.py     checks of the final standardisation (Supplementary Sections S2, S4.1)
    simulations/report_simulation_study.py figures (ms_robustness, ms_neural, ms_typical, ms_contamination), complete
                                           tables and numbers of the main study, from the summaries
    simulations/report_boundary_signatures.py     Figure 4, the tables of Supplementary Sections S5.6 and S6, every cell
                                           of the boundary experiment and the numbers quoted
    simulations/report_common.py, report_labels.py, report_boundary.py, report_signatures.py, report_style.py
                                           helpers of the two report scripts
    simulations/tests/                     unit tests: SLOPE against BH, the support identity, the GLS decomposition,
                                           the reported signatures; designs, cohorts and arms of the main study
    simulations/results/main_study/<experiment>/summary.csv, manifest.json, completion.json
    simulations/results/main_study/tables_q05.txt, tables_q05.csv, validation.json
    simulations/results/boundary_experiment/, simulations/results/signature_experiment/
                                           summary.csv, manifest.json, completion.json of the two experiments
    simulations/results/reference_tables/  reference functions F_n for every size of reference set used in the paper
                                           (a function that is not there is computed and stored)
    report/                                output of report_simulation_study.py; supplement_tables.tex has the complete
                                           tables at both nominal levels and, last, the table of the second stage in
                                           experiment N. The supplement prints the tables at 0.05, and the file
                                           complete_tables_main_study_q010.pdf at the top of the repository those at
                                           0.10, both in the order R, N, G, S, K, H
    report_boundary_signatures/            output of report_boundary_signatures.py
    figures/                               output of figure_null_tails.py
    short_series/                          the study with series of 12 and 24 epochs (Supplementary Section S5.5)

A manifest holds the cells of an experiment, the seed and the words that name its random streams, and the versions of
Python and of the packages of the run. The files with one row per repetition (`batches/*.csv`) are not copied here.

## Arms in the result files

| Arm | Calibration | In the paper |
| --- | --- | --- |
| `analytic` | Gaussian pair, no calibration | analytic calibration (A) |
| `NS` | first stage only | first stage |
| `TS` | both stages, group SLOPE and BH at 0.9 q | two-stage procedure |
| `TSq` | the same pairs at q | TS_q |
| `PL` | second stage applied to the analytic pair (experiments R and N) | PL |
| `TS0` | normal reference fitted to the first-stage scores | score-scale reference |
| `oracle` | true population functions, correlation and innovation law | benchmark |
| `TS8`, `NS2`, `PL0` | the two-stage pairs at 0.8 q; the first-stage pair formed with the calibration constants and working correlation of the second stage; the score-scale reference applied to the analytic pair | not reported |

Columns `stage2_*` of the summaries are diagnostics of the second stage, `ref_*` describe the reference routine on its
linear scores and `score_ref_*` the routine on the first-stage pairs.

## Reproducing

    bash run_main_study.sh start                 # trial repetitions, then one worker per core but one
    bash run_main_study.sh finalise              # summaries
    python3 -m simulations.report_simulation_study --results simulations/results/main_study --out report
    python3 simulations/checks/check_final_reference.py --package . --tables simulations/results/reference_tables \
        --out simulations/checks/results functions windows pairs far --extra-tables 304 336 416 417 431 432 2500
    python3 -m simulations.boundary_experiment --output simulations/results/boundary_experiment
    python3 -m simulations.signature_experiment --output simulations/results/signature_experiment
    python3 -m simulations.report_boundary_signatures --out report_boundary_signatures
    python3 -m simulations.figure_null_tails
    python3 simulations/check_studentized_tails.py > simulations/results/studentized_tails.txt
    python3 -m simulations.check_reference_law_shift
    python3 -m unittest discover -s simulations/tests -t .

The runs of the main study used Python 3.11.18 with numpy 1.26.4, scipy 1.17.1, pandas 3.0.6, scikit-learn 1.9.1 and
torch 2.2.2; experiment N, which fits the networks, takes most of the time. The boundary experiment and the
experiment on reported signatures used Python 3.13.6 and the package versions in their manifests. The report scripts
and the checks were run with Python 3.13; `check_final_reference.py` takes about two hours on two cores,
`figure_null_tails` about half a minute (it reproduces `null_tails.csv` byte for byte), `check_studentized_tails.py`
about a minute (it reproduces `studentized_tails.txt` byte for byte) and `check_reference_law_shift` about nine minutes.

## Study with series of 12 and 24 epochs (`short_series/`)

    known_truth.py, cohorts.py                             cohorts and analyses (88 configurations)
    pools/                                                 the two empirical innovation laws (pooled standardised residuals)
    summarise_cells.py                                     per-configuration summary
    report_short_series.py                                 tables and numbers of the paper
    results/configurations.csv, replication.csv            per-configuration results; the seven configurations run again
    results/recomputation_check.json                       see below
    report/                                                output of report_short_series.py
    run_short_series.sh                                    the whole sequence

Analyses in the files: `fs` first stage; `ns` score-scale reference; `f2` first-stage pair formed with the
calibration constants and working correlation of the second stage; `ts` two-stage procedure; `tsq` the same pairs
at the level q. Every configuration has one series length, and the study calls the modules of
`simulations/second_stage_parts/` directly. Eleven configurations, 10,000 cohorts, were computed a second time with
the code of this repository on the same random streams: the selections agreed with the stored ones in all 10,000
cohorts for `fs` and `f2` and in 9,999 for `ns`, `ts` and `tsq` (`results/recomputation_check.json`).
