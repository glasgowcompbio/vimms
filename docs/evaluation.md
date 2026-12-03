# Evaluating Simulations

ViMMS records which chemicals produced each fragmentation event. After running the [simulation overview](simulation_overview.md), pass the completed environment to the evaluator to summarise fragmentation counts, coverage and intensity.

```python
from vimms.Evaluation import evaluate_simulated_env

evaluator = evaluate_simulated_env(env)
report = evaluator.evaluation_report()
print(report["times_fragmented_summary"])
```

## Loading a saved run

With `save_eval=True` and `out_file="run.mzML"`, the environment also writes `run.p`. It contains the chemicals, scans and fragmentation events needed to reproduce the report.

```python
from vimms.Common import load_obj
from vimms.Evaluation import evaluate_simulated_env

saved_run = load_obj("run.p")
report = evaluate_simulated_env(saved_run).evaluation_report()
print(report["times_fragmented_summary"])
```
