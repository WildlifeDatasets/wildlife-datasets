from pathlib import Path

from visual_abstract import svg
from visual_abstract.icons import IND, photo_img
from visual_abstract.svg import DARK, GREY, LIGHTGREY, add, arrow, circle, lines, path, rect, save_png, text

svg.FONT = "Inter, Helvetica Neue, Helvetica, Arial, sans-serif"

HERE = Path(__file__).parent

W = 1500
H = 400

GREEN = "#2e6b4f"
GREENBG = "#eef4f0"
GREENLINE = "#d3e3d9"
LIGHTLINE = "#d5d9df"
MONO = "DejaVu Sans Mono, Menlo, Consolas, monospace"

CARD_Y = 44
CARD_H = 312
CARD_W = 236
GAP = 30
FLOW_X = W - 36 - 4 * CARD_W - 3 * GAP
ICON_Y = 70
DESC_Y = 258

PHOTOS = ["turtle", "tiger", "giraffe", "lynx", "shark", "chimp"]


# ---------------------------------------------------------------- icons
def mono(x: float, y: float, s: str, size: float, fill: str = DARK, weight: str = "normal") -> None:
    add(
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{MONO}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" xml:space="preserve">{s}</text>'
    )


def icon_zoo(x: float, y: float, img: Path) -> None:
    s = 64
    gap = 11
    x0 = x + (214 - 3 * s - 2 * gap) / 2
    for r in range(2):
        for c in range(3):
            k = r * 3 + c
            file = img / f"{PHOTOS[k]}.jpg"
            photo_img(x0 + c * (s + gap), y + 4 + r * (s + 9), s, IND[k % 4], file, h=s)
    text(x + 107, y + 162, "65 datasets · 3 metadatasets", 15.5, "bold", fill=GREEN, anchor="middle")


def icon_download(x: float, y: float, img: Path) -> None:
    rect(x, y + 6, 214, 156, fill="#2a2f37", rx=10)
    key = "#9cc3ff"
    val = "#f0c674"
    plain = "#d0d4da"
    rows = [
        [("from wildlife_datasets", plain)],
        [("  import datasets", plain)],
        [("", plain)],
        [("datasets.", plain), ("MacaqueFaces", val)],
        [("  .", plain), ("get_data", key), ("(root)", plain)],
    ]
    for i, parts in enumerate(rows):
        cx = x + 12
        for s, c in parts:
            mono(cx, y + 32 + i * 21, s, 14.5, c)
            cx += len(s) * 8.75
    path(f"M{x + 107},{y + 128} V{y + 146}", stroke="#a8d8a0", sw=2.4)
    path(f"M{x + 99},{y + 139} L{x + 107},{y + 147} L{x + 115},{y + 139}", stroke="#a8d8a0", sw=2.4)
    path(f"M{x + 92},{y + 152} H{x + 122}", stroke="#a8d8a0", sw=2.4)


def icon_table(x: float, y: float, img: Path) -> None:
    cols = [0, 70, 132, 214]
    rows = 5
    rh = 26
    top = y + 14
    rect(x, top, 214, rows * rh, fill="white", stroke="#9aa1aa", sw=1.6, rx=6)
    rect(x, top, 214, rh, fill=GREEN, rx=6)
    rect(x, top + rh - 6, 214, 6, fill=GREEN)
    heads = ["identity", "path", "date"]
    for k, h in enumerate(heads):
        text(x + cols[k] + 8, top + 18, h, 15, "bold", fill="white")
    vals = [["Tia", "img/01", "2019"], ["Tia", "img/02", "2021"], ["Rex", "img/03", "2020"], ["Kim", "img/04", "2022"]]
    for r, row in enumerate(vals):
        ry = top + (r + 1) * rh
        if r % 2 == 1:
            rect(x + 1, ry, 212, rh, fill=GREENBG)
        for k, v in enumerate(row):
            text(x + cols[k] + 8, ry + 18, v, 15, fill=DARK)
    for c in cols[1:-1]:
        path(f"M{x + c},{top + rh} V{top + rows * rh}", stroke=LIGHTLINE, sw=1.2)
    label = "dataset.metadata"
    mono(x + 107 - len(label) * 9.03 / 2, top + rows * rh + 24, label, 15, GREEN, "bold")


def icon_metadata(x: float, y: float, img: Path) -> None:
    pw = 120
    ph = 112
    top = y + 14
    photo_img(x, top, pw, GREEN, img / "zebra_mask.jpg", h=ph)
    chips = [("", "2015-03-01"), ("side", "left"), ("bbox", "✓"), ("mask", "✓")]
    cx = x + pw + 8
    cw = 214 - pw - 8
    ch = 23
    step = (ph - ch) / (len(chips) - 1)
    for k, (key, val) in enumerate(chips):
        cy = top + k * step
        rect(cx, cy, cw, ch, fill="white", stroke=GREENLINE, sw=1.2, rx=6)
        if key:
            text(cx + 7, cy + 16, key, 13.5, fill=GREY)
            text(cx + cw - 7, cy + 16, val, 13.5, "bold", fill=GREEN, anchor="end")
        else:
            text(cx + cw / 2, cy + 16, val, 13.5, "bold", fill=GREEN, anchor="middle")
    text(x + 107, y + 162, "+ species, age, sex, …", 15.5, "bold", fill=GREEN, anchor="middle")


STEPS = [
    ("Dataset zoo", ["animal re-ID datasets", "of many species"], icon_zoo),
    ("Download", ["one call fetches and", "extracts the data"], icon_download),
    ("Unified format", ["one DataFrame per", "dataset, labels fixed"], icon_table),
    ("Rich metadata", ["dates, orientation,", "boxes and masks"], icon_metadata),
]


# ---------------------------------------------------------------- drawing
def draw(img: Path) -> None:
    rect(0, 0, 10, H, fill=GREEN)
    lines(54, 120, ["Wildlife", "Datasets"], size=58, lh=62, weight="bold", fill=GREEN)
    lines(58, 232, ["Open-source toolkit for", "animal re-identification"], size=28, lh=36, fill=DARK)
    rect(58, 316, 350, 1.5, fill=LIGHTGREY)
    mono(58, 348, "pip install wildlife-datasets", 20, GREY)

    for k, (title, desc, icon) in enumerate(STEPS):
        x = FLOW_X + k * (CARD_W + GAP)
        rect(x, CARD_Y, CARD_W, CARD_H, fill=GREENBG, stroke=GREENLINE, sw=1.4, rx=16)
        circle(x + 30, CARD_Y + 32, 15, fill=GREEN)
        text(x + 30, CARD_Y + 38, str(k + 1), 17, "bold", fill="white", anchor="middle")
        text(x + 54, CARD_Y + 40, title, 23, "bold", fill=DARK)
        icon(x + (CARD_W - 214) / 2, CARD_Y + ICON_Y - 10, img)
        lines(x + CARD_W / 2, CARD_Y + DESC_Y, desc, size=20, lh=26, fill=GREY, anchor="middle")
        if k < 3:
            ay = CARD_Y + CARD_H / 2
            arrow(x + CARD_W + 5, ay, x + CARD_W + GAP - 4, ay, GREEN, 3, 13)


draw(HERE / "img")
save_png(HERE / "banner.png", W, H)
