# EduAlign

**Validating curriculum–job alignment against graduate outcomes: An AI and machine learning approach with EduAlign**

This repository contains the analysis code and the summary results for the EduAlign study. EduAlign represents fields of study by the content of real university courses and occupations by the tasks that workers perform, measures how closely they correspond with sentence encoders, and tests these alignment scores against what graduates report about their jobs in national surveys.

The same results are mirrored on Hugging Face: [MohsinElis/edualign](https://huggingface.co/datasets/MohsinElis/edualign).

## Research questions

| | Question | Main scripts |
|---|---|---|
| RQ1 | Do alignment scores reflect the match that graduates report, and are they related to pay and satisfaction? | `01`–`03`, `06`, `09` |
| RQ2 | Does course and task content help to predict mismatch for fields and occupations not seen in training? | `01`–`04`, `08`, `11`, `15` |
| RQ3 | Do the models hold for graduates surveyed later, and when the job is not yet known (United States and Canada)? | `05` |
| RQ4 | Is the curriculum report (which tasks a field's courses cover) dependable? | `00`, `10`, `14` |
| RQ5 | Do errors differ between groups of graduates, and can they be corrected? | `01`–`03`, `07` |

## Repository layout

```
analysis/   one self-contained script per analysis (00–15)
figures/    plotting scripts that redraw the result figures from results/
results/    summary results behind every table and figure (JSON, CSV, NPZ, run logs)
reports/    curriculum reports for the NUS, USC and MIT catalogues
```

## Scripts

Every script in `analysis/` downloads the public data it needs, runs, prints its results and writes them to the current folder. Shared helper functions are repeated at the top of each file so that each script can be run on its own.

| Script | Purpose |
|---|---|
| `00_prepare_atlas.py` | Builds `atlas_field_dwa.csv.gz` from the Course-Skill Atlas (needed by script 10) |
| `01_main_minilm.py`, `02_main_mpnet.py`, `03_main_bge.py` | RQ1, RQ2 and RQ5 with the MiniLM (main), MPNet and BGE encoders |
| `04_known_and_both_unseen.py` | RQ2: random split, unseen combinations, both field and occupation unseen |
| `05_later_graduates_and_canada.py` | RQ3: later graduates, unknown jobs, Canadian survey |
| `06_us_catalogues.py` | Course catalogues from two universities in the United States; number of courses per field |
| `07_fairness_corrections.py` | RQ5: causes and corrections of unequal errors |
| `08_other_models.py` | Logistic regression, CatBoost and a larger LightGBM; names against content |
| `09_generative_ai_ratings.py` | Ratings by two open generative models (GPU) |
| `10_curriculum_report.py` | RQ4: dependability of the curriculum report |
| `11_course_to_task_network_*.py` | Course-to-task network and its controls (GPU) |
| `12_diagnostics_trees.py`, `13_diagnostics_networks_*.py` | Predictions, learning curves, parameter counts and SHAP values |
| `14_field_coverage_*.py` | RQ4: coverage and mismatch of each field |
| `15_codes_alone_unseen_fields_occupations.py` | RQ2: LightGBM with exact codes alone for unseen fields and occupations; refits the other models on the same splits |

## Installation and use

Python 3.13 was used for all runs.

```bash
pip install -r requirements.txt
mkdir work && cd work
python ../analysis/01_main_minilm.py
```

Run each script in its own folder, because most scripts write a file called `results.json`. Scripts 9 and 11 were run on a GPU and the others on a CPU, so networks and generative models may differ in the last digit on other hardware. Each script prints the package versions at the end.

## Figures

All plotting scripts read saved outputs only; none of them retrains a model.

| Script | Figures |
|---|---|
| `make_sankey.py <college_grads_2023.zip> <out>` | Figure 2, directly from the public 2023 survey file |
| `make_splits.py <out>` | Figure 5 (writes `Figure_5.tex`) |
| `make_results.py <results> <out>` | Figures 6, 7, 16 and 18 |
| `make_panels.py <results> <out>` | Figures 8, 10 (ROC, precision–recall, model size), 11, 13, 14 and S1 |
| `make_analysis.py <results> <out>` | Figures 9, 10 (calibration), 12, 15 and 19 |
| `make_report_example.py <reports> <out>` | Figure 17; stops if the example described in the paper no longer holds |

`make_results.py` and `make_panels.py` also need the per-graduate files `pred_mini.npz`, `trees.npz` and `nets_*.npz`, which scripts 1, 12 and 13 create (see *Data*).

`figures/make_statistics.py <results>` recomputes the accuracy measures of the six prediction models and their paired differences from the saved predictions, and `figures/make_statistics_llm.py <results>` does the same for the generative models.

## Data

No survey records and no course texts are redistributed. The scripts download them from their providers, and they remain under the providers' terms:

- National Survey of College Graduates, 2021 and 2023 public-use files (NCSES, National Science Foundation)
- National Graduates Survey, class of 2020 (Statistics Canada, via Borealis)
- O\*NET 30.0 database (U.S. Department of Labor)
- NUSMods API, academic year 2025–26 (National University of Singapore modules)
- USC and MIT course catalogues (Hugging Face)
- Course-Skill Atlas (figshare)

Files with one row per graduate are not included; scripts 1, 12 and 13 recreate them. Online sources can change, so numbers may differ slightly if a provider updates its files.

Two data-handling steps affect the numbers. NUS modules that repeat both the title and the description of another module are used once (6,875 modules, 5,716 distinct). Field and occupation codes of the 2021 survey that do not occur in the 2023 code list keep their own 2021 label, and a code that cannot be matched stops the script.

`SHA256SUMS` lists checksums of every file in `results/` and `reports/`; the Hugging Face mirror carries the same file.

## Citation

If you use this code or these results, please cite the article (citation details will be added on publication). Machine-readable metadata are in `CITATION.cff`.

## License

Code: MIT License (`LICENSE`). Results and reports in `results/` and `reports/`: CC BY 4.0. Third-party data keep their original licences.
