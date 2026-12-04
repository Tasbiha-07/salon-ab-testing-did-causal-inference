# Coimbatore Salon & Spa Chain: A/B Testing & Causal Impact Analysis

## Project Overview
This project evaluates the true causal impact of business initiatives across a 22-outlet salon and spa chain in Coimbatore using roughly 300,000 appointment, service, stylist, and retail transaction records. First, a comprehensive data hygiene pipeline was built to resolve domain-specific logging anomalies: reclassifying late cancellations (under two hours before appointment time) as true no-shows, standardizing inconsistent service naming conventions across branches, and separating anonymous walk-ins from tracked client profiles for accurate retention modeling.

Second, the project establishes a rigorous prospective A/B testing framework for a new booking intervention. It defines a clear primary metric (reclassified no-show rate) alongside guardrail metrics (booking conversion rate, revenue per completed visit, and early cancellation rate) and determines exact sample size and test duration requirements via two-sample statistical power analysis. In analyzing the experimental dataset, randomization integrity is verified through Chi-square Sample Ratio Mismatch (SRM) testing and Standardized Mean Differences (SMD) across baseline covariates, followed by average treatment effect (ATE) estimation with 95% confidence intervals and heterogeneous subgroup segmentation. To demonstrate variance reduction, CUPED (Controlled-experiment Using Pre-Experiment Data) is applied using historical client behavior, quantifying how much shorter the test duration could have been.

Third, to audit last quarter's unrandomized rollout and separate true business lift from seasonal demand, a Difference-in-Differences (DiD) quasi-experiment is conducted against a comparable control region, complete with parallel-trends verification and cluster-robust standard errors. The deliverables include a full Experiment Design Document, a reproducible Python analysis pipeline on GitHub, and an executive Decision Memo outlining clear Go/No-Go/Extend recommendations and threats to causal validity.

---

## Repository Structure
* `generate_data.py` — Generates the 300,000-row multi-outlet historical appointment dataset and the 12,000-row A/B experiment dataset.
* `run_full_project.py` — Runs data cleaning, statistical power analysis, SRM & covariate balance checks, ATE estimation with 95% CIs, CUPED variance reduction, Difference-in-Differences (DiD), and exports the final Word report.
* `Coimbatore_Salon_Causal_Analysis.docx` — Executive Decision Memo, Experiment Design Document, statistical results, and threats to causal validity.
* `charts/` — Diagnostic visualizations (`segment_effects.png` and `did_parallel_trends.png`).

---

## How to Run
```bash
pip install pandas numpy scipy statsmodels matplotlib seaborn python-docx
python generate_data.py
python run_full_project.py