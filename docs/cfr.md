# CFR and SSI: Evidence behind animal identification

In identification of individual animals, images of the same individual often share similar backgrounds, locations, or capture conditions. 
As a result, AI models may learn to associate these contextual cues with individual identities rather than relying on the animal’s visual characteristics. 
This can lead to overly optimistic evaluation results and poor generalization to new environments. 
Standard retrieval metrics, such as Recall@k, cannot reveal this problem: they measure whether the correct individual was retrieved, but not what visual information supported the match.

**Counterfactual Foreground Retrieval (CFR)** and the **Shortcut Signal Indicator (SSI)** address this limitation by evaluating retrieval performance across different views of the same image, allowing us to distinguish identity information associated with the animal from information available in its surroundings.

## Understanding CFR and SSI

CFR and SSI evaluate retrieval performance using three views of each image:

- **Full image:** The original image.
- **Foreground:** Only the animal, with the background removed.
- **Shortcut:** Image with removed animal, i.e., background only view.

By comparing retrieval performance across these views, we can check how much identity information is available from the animal itself and how much can be recovered from shortcuts.
The CFR and SSI are then capturing different aspects:

| Metric | What it measures                                                            | Interpretation |
|---|-----------------------------------------------------------------------------|---|
| **CFR** | Retrieval performance supported by full image and animal foreground. | Higher values indicate stronger foreground-supported retrieval. |
| **SSI** | Identity information recoverable from shortcut views relative to the full image. | Higher values indicate stronger shortcut signals. |

For example, a model with **high CFR and low SSI** achieves strong retrieval performance using the animal foreground, while little identity information can be recovered from shortcuts. 
Conversely, **high CFR and high SSI** indicate that both the animal and shortcut views contain useful identity information.

## Computing CFR and SSI

To compute CFR and SSI, you need to infer your model on each image view and compute its Recall@k. 
The different views are available through `dataset[i].cfr_views`. The shortcut view is the same as `.background()` from [segmentation masks](masks.md#removing-the-background). Since the views would be the same as the full image, images without a mask raise an error:

```python
views = dataset[i].cfr_views

full = views["full"]
foreground = views["foreground"]
shortcut = views["shortcut"]
silhouette = views["silhouette"]
```

Removing the animal leaves its outline visible in the shortcut view. The silhouette view allows this shape information to be evaluated separately.

Once you have the Recall@k values, both metrics can be computed using the `wildlife_datasets.metrics` module:

```python
from wildlife_datasets import metrics

recalls = {
    "full": full_recall,
    "foreground": foreground_recall,
    "shortcut": shortcut_recall,
    "silhouette": silhouette_recall,  # Optional
}

cfr_score = metrics.cfr(recalls, random_recall)
ssi_score = metrics.ssi(recalls, random_recall)
```

Each entry in `recalls` is the Recall@k of one view and `random_recall` is the expected Recall@k of a random ranking for the same queries, gallery and k. All values are fractions between 0 and 1. The functions do not compute them; the [example notebook](#example-notebook) shows how to do so.

All views must be evaluated against the same gallery of known individuals with available masks, with self-matches excluded.

Both metrics range from 0 to 1. They are `NaN` when undefined, for example SSI when the recall of the full images is not better than random.

**Note:** For species where shape is an important identification cue, such as whales identified by their flukes, use `silhouette_is_shortcut=False` when computing SSI.

## Example Notebook

For an example evaluation pipeline, please refer to the [CFR evaluation notebook](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/examples/cfr.ipynb). 
It demonstrates how to generate predictions using MegaDescriptor-T-224 and compute Recall@k, random Recall@k, CFR, and SSI.
