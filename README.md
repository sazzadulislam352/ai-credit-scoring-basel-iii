# AI-Driven Credit Scoring and Default Probability Modeling for Basel III RWA Optimization

**Paper:** Islam, S. (2026). "AI-driven credit scoring and default probability modeling for Basel III risk-weighted asset optimization in banking." *American Journal of Scholarly Research and Innovation*, 5(01), 1–32.

**DOI:** [10.63125/pkpawp97](https://doi.org/10.63125/pkpawp97)

## About

Under Basel III, a bank's capital requirement is only as good as its
probability-of-default (PD) estimates: risk-weighted assets (RWA) are computed
from PDs, and minimum capital is 8% of RWA. The paper shows that AI-driven PD
models — where AI capability, governance maturity, data quality and
explainability readiness jointly drive modeling effectiveness — allocate
capital more accurately than coarse traditional scorecards. This repository
implements the full chain: a gradient-boosting PD model (AUC + calibration),
the published Basel corporate IRB risk-weight function converting PDs to risk
weights, portfolio RWA and capital, and a head-to-head comparison against a
4-bucket traditional scorecard and an oracle using the true PDs.

> **Honesty note:** This is a clean implementation of the method described in
> the published paper, written for reproducibility and teaching. It is **not**
> the original research code, and it runs on clearly labelled **synthetic demo
> data** generated in the script, so its numbers demonstrate the pipeline and
> will not match the paper's reported figures. The IRB function is the
> standard Basel supervisory formula in simplified form (LGD fixed at 45%,
> maturity adjustment omitted).

## Contents

- `credit_scoring_basel3.py` — PD model, Basel IRB risk weights, RWA /
  capital comparison (AI vs scorecard vs oracle).

## Run

```bash
pip install -r requirements.txt
python credit_scoring_basel3.py
```

## Citation

If you use this code, please cite:

> Islam, S. (2026). AI-driven credit scoring and default probability modeling for Basel III risk-weighted asset optimization in banking. *American Journal of Scholarly Research and Innovation*, 5(01), 1–32. https://doi.org/10.63125/pkpawp97

## License

MIT — see `LICENSE`.
