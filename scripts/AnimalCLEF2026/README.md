# AnimalCLEF2026

Code for the AnimalCLEF2026 competition. The data are expected in `/data/wildlife_datasets/data`.

| Notebook | Description |
|---|---|
| `prepare.ipynb` | Creates the competition dataset from the AnimalCLEF2025 datasets and TexasHornedLizards, including the public/private split of the test set. |
| `analysis.ipynb` | Statistics of the dataset and its split, and sample images. Figures are saved into `figures/`. |
| `camera_traps.ipynb` | Analyzes how individuals of CzechLynx are seen across camera-trap locations and plots the locations on a map. The map is downloaded into `maps/`. |
| `submissions.ipynb` | Evaluates the participants' submissions on the public and private leaderboards. |
| `population.ipynb` | Compares the estimated and true number of individuals in the submissions of both AnimalCLEF2025 and AnimalCLEF2026. |

The submission notebooks use the code from [AnimalCLEF_baselines](../AnimalCLEF_baselines).
