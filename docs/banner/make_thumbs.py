from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from wildlife_datasets import datasets

HERE = Path(__file__).parent
ROOT = Path("/data/wildlife_datasets/data")

SIZE = 160
SQUARE_PHOTOS = [
    ("turtle", "SeaTurtleIDHeads/images/t024/tAKTOxddqV.JPG", (0.5, 0.5, 1.0)),
    ("tiger", "ATRW/atrw_reid_test/test/000507.jpg", (0.88, 0.4, 0.85)),
    ("lynx", "CzechLynx/CzechLynx/snpa/lynx_117/37700_lynx_117.jpg", (0.3, 0.55, 0.75)),
    (
        "chimp",
        "CTai/chimpanzee_faces-master/datasets_cropped_chimpanzee_faces/data_CTai/face_images/img-id3031-object-2.png",
        (0.5, 0.5, 1.0),
    ),
]
GIRAFFE_IDX = 457
ZEBRA_IDX = 3744
SHARK_IDX = 2656
ZEBRA_SIZE = (240, 224)
MASK_COLOR = np.array([76, 195, 138])


def square(im: Image.Image, cx: float, cy: float, frac: float) -> Image.Image:
    w, h = im.size
    side = int(min(w, h) * frac)
    x0 = int(cx * w - side / 2)
    y0 = int(cy * h - side / 2)
    x0 = max(0, min(w - side, x0))
    y0 = max(0, min(h - side, y0))
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((SIZE, SIZE), Image.LANCZOS)


def around_bbox(im: Image.Image, bbox: list[float], size: tuple[int, int], pad: float) -> Image.Image:
    x, y, bw, bh = bbox
    aspect = size[0] / size[1]
    ch = max(bh, bw / aspect) * pad
    cw = ch * aspect
    w, h = im.size
    if cw > w:
        cw = w
        ch = cw / aspect
    if ch > h:
        ch = h
        cw = ch * aspect
    x0 = x + bw / 2 - cw / 2
    y0 = y + bh / 2 - ch / 2
    x0 = max(0, min(w - cw, x0))
    y0 = max(0, min(h - ch, y0))
    return im.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize(size, Image.LANCZOS)


def with_mask(img: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.array(img).astype(float)
    m = mask.astype(bool)
    arr[m] = 0.55 * arr[m] + 0.45 * MASK_COLOR
    edge = Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.FIND_EDGES)
    edge = edge.filter(ImageFilter.MaxFilter(9))
    e = np.array(edge) > 0
    arr[e] = MASK_COLOR
    return Image.fromarray(arr.astype(np.uint8))


def make_thumbs(out: Path) -> None:
    for name, file, box in SQUARE_PHOTOS:
        im = Image.open(ROOT / file).convert("RGB")
        thumb = square(im, *box)
        thumb.save(out / f"{name}.jpg", quality=88)

    dataset = datasets.GiraffeZebraID(ROOT / "GiraffeZebraID")

    giraffe = dataset.load_item(GIRAFFE_IDX)
    bbox = dataset.metadata.iloc[GIRAFFE_IDX]["bbox"]
    thumb = around_bbox(giraffe.image.convert("RGB"), bbox, (SIZE, SIZE), 1.0)
    thumb.save(out / "giraffe.jpg", quality=88)

    zebra = dataset.load_item(ZEBRA_IDX)
    bbox = dataset.metadata.iloc[ZEBRA_IDX]["bbox"]
    img = with_mask(zebra.image.convert("RGB"), np.array(zebra.mask))
    thumb = around_bbox(img, bbox, ZEBRA_SIZE, 1.06)
    thumb.save(out / "zebra_mask.jpg", quality=88)

    dataset = datasets.WhaleSharkID(ROOT / "WhaleSharkID")
    shark = dataset.load_item(SHARK_IDX)
    x, y, w, h = dataset.metadata.iloc[SHARK_IDX]["bbox"]
    head = [x + 0.4 * w, y, 0.6 * w, h]
    thumb = around_bbox(shark.image.convert("RGB"), head, (SIZE, SIZE), 1.0)
    thumb.save(out / "shark.jpg", quality=88)


out = HERE / "img"
out.mkdir(exist_ok=True)
make_thumbs(out)
