# AnimalCLEF2025

Code for the [AnimalCLEF2025](https://www.kaggle.com/competitions/animal-clef-2025) competition. The data are expected in `/data/wildlife_datasets/data`.

| Notebook | Description |
|---|---|
| `prepare.ipynb` | Creates the competition dataset from LynxID2025, SalamanderID2025 and SeaTurtleID2022: images are processed, the database/query split is created and metadata are saved. |
| `analyze.ipynb` | Statistics of the dataset and its split, and grids of sample images. Figures are saved into `results/`. |
| `submissions.ipynb` | Evaluates the participants' submissions on the public and private leaderboards and creates the result tables and plots. Uses the code from [AnimalCLEF_baselines](../AnimalCLEF_baselines). |
