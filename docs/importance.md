# Importance of metadata

Images of one individual taken shortly after each other share the background, lighting and pose. A random split puts such images into both the training and testing sets. The model may then only find a nearly identical image instead of recognizing the individual, and its accuracy is overestimated.

WildlifeDatasets unifies the [metadata](metadata.md) of all datasets. The columns `date` and `encounter_id` show which images were taken together, and make it possible to create realistic splits, where the testing images come from other days or encounters than the training images.

## Random and realistic splits

We compare two realistic splits with random splits on ten datasets:

- [Time-proportion split](tutorial_splits.md#time-proportion-split) puts earlier days of each individual into the training set and later days into the testing set.
- [Encounter-proportion split](tutorial_splits.md#encounter-proportion-split) does the same with encounters.

Each of them is compared with its [random resplit](tutorial_splits.md#random-resplit), which has the same number of training and testing images for each individual. The splits therefore differ only in which images are selected. The table shows the top-1 accuracy of the nearest neighbour with features of the pretrained DINOv2 (small).

| Dataset | Random | Time | Random | Encounter |
|---|:-:|:-:|:-:|:-:|
| WildRaptorID | 99.0% | **40.0%** | 98.8% | **49.6%** |
| MacaqueFaces | 82.9% | **37.2%** | 82.9% | **37.2%** |
| SeaStarReID2023 | 64.2% | **34.4%** | 64.2% | **34.4%** |
| Giraffes | 52.7% | **15.6%** | 53.3% | **16.5%** |
| FinID20 | 40.2% | **24.3%** | 40.2% | **24.3%** |
| BelugaID | 32.4% | **3.6%** | 34.5% | **2.9%** |
| SeaTurtleID2022 | 29.6% | **7.9%** | 29.6% | **8.5%** |
| LeopardID102 | 24.9% | **16.5%** | 24.3% | **16.7%** |
| SpottedHyenaID109 | 22.7% | **15.5%** | 24.4% | **15.8%** |
| ReunionTurtles | 16.8% | **13.8%** | 16.8% | **13.8%** |
| **Average** | 46.5% | **20.9%** | 46.9% | **22.0%** |

The realistic splits are harder in all datasets, and the average accuracy drops by more than half. In WildRaptorID, the random split suggests that the problem is almost solved, while the accuracy on later days is only 40%. The difference for ReunionTurtles is only five images.

The time and encounter splits give similar results. In four datasets they are the same, because each individual has at most one encounter per day. They differ the most in WildRaptorID, where individuals often have multiple encounters in one day.

The results use one model, one random split for each dataset and images without cropping, so the background contributes to the accuracy.

??? note "Script to reproduce the results"

    The script needs [WildlifeTools](methods.md) and the [Kaggle setup](installation.md#kaggle-setup). It downloads approximately 11 GB of data.

    ```python
    import timm
    import torchvision.transforms as T
    from wildlife_tools.data import ImageDataset
    from wildlife_tools.features import DeepFeatures
    from wildlife_tools.inference import KnnClassifier
    from wildlife_tools.similarity import CosineSimilarity

    from wildlife_datasets import datasets, metrics, splits

    dataset_classes = [
        datasets.WildRaptorID,
        datasets.MacaqueFaces,
        datasets.SeaStarReID2023,
        datasets.Giraffes,
        datasets.FinID20,
        datasets.BelugaIDv2,
        datasets.SeaTurtleID2022,
        datasets.LeopardID102,
        datasets.SpottedHyenaID109,
        datasets.ReunionTurtles,
    ]


    def compute_accuracy(metadata, similarity, idx_train, idx_test) -> float:
        train = metadata.index.get_indexer(idx_train)
        test = metadata.index.get_indexer(idx_test)
        labels = metadata["identity"].astype(str).to_numpy()

        classifier = KnnClassifier(database_labels=labels[train], k=1)
        y_pred = classifier(similarity[test][:, train])
        return metrics.accuracy(labels[test], y_pred)


    if __name__ == "__main__":
        transform = T.Compose(
            [
                T.Resize([224, 224]),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        backbone = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
            img_size=224,
        )
        extractor = DeepFeatures(backbone, device="cuda", num_workers=8)

        for dataset_class in dataset_classes:
            name = dataset_class.display_name()
            root = f"data/{name}"
            dataset_class.get_data(root)
            dataset = dataset_class(root)
            metadata = dataset.metadata

            features = extractor(ImageDataset(dataset, transform=transform))
            similarity = CosineSimilarity()(features, features)

            for splitter in [splits.TimeProportionSplit(), splits.EncounterProportionSplit()]:
                idx_train, idx_test = splitter.split(metadata)[0]
                idx_train_random, idx_test_random = splitter.resplit_random(metadata, idx_train, idx_test)

                accuracy_random = compute_accuracy(metadata, similarity, idx_train_random, idx_test_random)
                accuracy = compute_accuracy(metadata, similarity, idx_train, idx_test)
                print(name, type(splitter).__name__, round(accuracy_random, 3), round(accuracy, 3))
    ```

## Which split to use

We recommend selecting the split based on the available metadata. The [metadata table](metadata.md) shows which datasets have them.

| Available metadata | Recommended split |
|---|---|
| `date` | [Splits based on time](tutorial_splits.md#splits-based-on-time) |
| `encounter_id` | [Encounter-proportion split](tutorial_splits.md#encounter-proportion-split) |
| `split` | [Predefined splits](tutorial_splits.md#predefined-splits) for comparison with published results |
| none of them | [Similarity-aware split](tutorial_splits.md#random-resplit) based on image features |
