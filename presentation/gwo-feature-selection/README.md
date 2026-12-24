# Feature Selection Using the Grey Wolf Optimizer

Class presentation comparing GWO with a Genetic Algorithm (GA) and Particle Swarm Optimization (PSO) for feature selection on a mobile price dataset (20 features), using a KNN classifier.

| Algorithm | Selected features | Accuracy |
|---|---|---|
| GA | 4 / 20 | 0.708 |
| PSO | 7 / 20 | 0.738 |
| GWO | 3 / 20 | 0.885 |

(Results as reported in the slides.)

- `gwo-feature-selection.pptx` – slides
- `code/gwo.py` – animated GWO demo on a simple 2D function
- `code/gwo_feature_selection.py`, `ga_feature_selection.py`, `pso_feature_selection.py` – experiments

```bash
cd code
python gwo_feature_selection.py
```
