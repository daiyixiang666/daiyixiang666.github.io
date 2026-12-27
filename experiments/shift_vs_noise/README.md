Shift 8 vs noise x8, Section 4.4 of the timestep weighting article. Run on 2026-12-26.

- `PREDICTIONS.md`: plan, predictions and two amendments, all written before the main runs.
- `svn.py`: data, model, training, evaluation. `python svn.py test && python svn.py cls`, then the pilot
  (`run --tag pilot --arms S,N,SW,NW --seeds 0 --lrs 1e-4,3e-4,1e-3,2e-3,3e-3 --steps 5000 --nsample 5000`),
  then `auto --steps 15000 --nsample 10000` (picks each arm's lr from the pilot, trains 3 seeds), then `collect`.
  Needs MNIST in `$EXP_DATA`.
- `diag.py`: post hoc, written after seeing the main results. x error below sigma_e = 1 and sampling stopped at sigma_e ~ 0.3.
- `results.json`: rounded values printed by `collect` and `diag.py`. The first 12 pilot runs predate the stop metrics.
