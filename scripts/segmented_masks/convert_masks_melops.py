import argparse
import gzip
import json
import os

import pandas as pd
from pycocotools import mask as mask_utils


def main(input_path: str, output: str) -> None:
    annotations = []
    metadata = []
    with open(input_path) as file:
        for i, line in enumerate(file):
            record = json.loads(line)
            image_id = os.path.splitext(os.path.basename(record["path"]))[0]
            rle = record["segmentation"]
            accepted = rle is not None
            bbox = mask_utils.toBbox(rle).tolist() if accepted else None
            annotations.append(
                {
                    "id": i,
                    "annotation_id": image_id,
                    "area": record["area"],
                    "bbox": bbox,
                    "present": accepted,
                    "segmentation": rle,
                }
            )
            metadata.append(
                {
                    "annotation_id": image_id,
                    "image_id": image_id,
                    "accepted": accepted,
                    "status": "accepted" if accepted else "no_mask",
                    "source_image": record["path"],
                    "source_size_wh": record["size_wh"],
                    "source_crop_xyxy": None,
                    "source_transform": "resize_full_dataset_image",
                    "input_size_wh": record["size_wh"],
                    "confidence": record["confidence"],
                    "mask_area": record["area"],
                }
            )

    payload = {
        "format": "cfr-mask-rle-v1",
        "procedure_version": "sam3-fish-v1",
        "coordinate_frame": "full source image, shape [height, width]",
        "mask_semantics": "whole fish predicted by SAM3 with the prompt 'fish'; null means missing",
        "annotations": annotations,
    }
    os.makedirs(output, exist_ok=True)
    with gzip.open(os.path.join(output, "masks.json.gz"), "wt", encoding="utf-8") as file:
        json.dump(payload, file)
    pd.DataFrame(metadata).to_parquet(os.path.join(output, "metadata.parquet"), index=False)
    print(f"Saved {len(annotations)} masks to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert the generated Melops masks to the published format.")
    parser.add_argument("--input", required=True, help="File created by generate_masks_melops.py.")
    parser.add_argument("--output", required=True, help="Folder for masks.json.gz and metadata.parquet.")
    args = parser.parse_args()
    main(args.input, args.output)
