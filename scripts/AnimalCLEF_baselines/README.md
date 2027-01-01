# AnimalCLEF baselines

Shared code for evaluating AnimalCLEF submissions, imported by the notebooks in [AnimalCLEF2025](../AnimalCLEF2025) and [AnimalCLEF2026](../AnimalCLEF2026).

- `metrics.py`: scoring functions `score_2025` (BAKS, BAUS and their combination) and `score_2026` (clustering-based score).
- `submissions.py`: loading the submissions from a folder, evaluating them on the public and private parts of the solution and selecting the best submission of each participant.
