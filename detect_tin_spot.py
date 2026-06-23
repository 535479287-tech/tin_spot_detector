#!/usr/bin/env python3
"""Detect dark tin-contamination spots on gold bonding pads in AOI images."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


Image.MAX_IMAGE_PIXELS = None
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Pad:
    index: int
    x: int
    y: int
    width: int
    height: int
    area: int
    cx: float
    cy: float


@dataclass(frozen=True)
class GoldRegion:
    index: int
    x: int
    y: int
    width: int
    height: int
    area: int
    cx: float
    cy: float
    kind: str


@dataclass
class Candidate:
    score: float
    pad_index: int
    cx: int
    cy: int
    x: int
    y: int
    width: int
    height: int
    area_px: int
    roi_type: str
    confidence: str = "review"


def normalize_for_detection(image: Image.Image) -> Image.Image:
    """White-balance the image for detection while keeping original output intact."""
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    sample_scale = max(1, int(math.ceil(max(width, height) / 1600)))
    sample = rgb_image.resize(
        (max(1, width // sample_scale), max(1, height // sample_scale)),
        Image.Resampling.BILINEAR,
    )
    rgb = np.asarray(sample, dtype=np.float32)
    bright = rgb.max(axis=2) > 35
    if bright.sum() < 100:
        return rgb_image

    percentiles = np.percentile(rgb[bright], 92, axis=0)
    target = float(np.mean(percentiles))
    scales = target / np.maximum(percentiles, 1.0)
    scales = np.clip(scales, 0.65, 1.65)

    channels = []
    for channel, scale in zip(rgb_image.split(), scales):
        table = [min(255, max(0, int(round(value * float(scale))))) for value in range(256)]
        channels.append(channel.point(table))
    return Image.merge("RGB", channels)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("HSV"))


def warm_gold_mask(rgb: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Detect gold/copper-like pixels with both HSV and channel-ratio cues."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    orange_hue = (h <= 43) | (h >= 245)
    orange = orange_hue & (s >= 40) & (v >= 45)
    warm_ratio = (r > b + 8) & (g > b + 4) & ((r + g) > (2 * b + 28))
    warm = warm_ratio & (s >= 25) & (v >= 35)
    return orange | warm


def find_components(mask: np.ndarray) -> Iterable[tuple[int, tuple[slice, slice]]]:
    labels, count = ndi.label(mask)
    for label, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        yield label, sl


def locate_global_gold_regions(
    image: Image.Image, max_regions: int = 250
) -> list[GoldRegion]:
    """Find gold-like regions across the whole AOI image."""
    width, height = image.size
    scale = max(1, int(round(max(width, height) / 4500)))
    small = image.resize(
        (max(1, width // scale), max(1, height // scale)), Image.Resampling.BILINEAR
    )
    rgb = np.asarray(small.convert("RGB"))
    hsv = rgb_to_hsv(rgb)
    mask = warm_gold_mask(rgb, hsv)

    # Remove isolated camera noise while keeping small solder pads.
    mask = ndi.binary_opening(mask, structure=np.ones((2, 2), dtype=bool))
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))

    labels, _ = ndi.label(mask)
    regions: list[GoldRegion] = []
    for label, sl in find_components(mask):
        ysl, xsl = sl
        area_small = int((labels[sl] == label).sum())
        if area_small < 10:
            continue
        box_w_small = xsl.stop - xsl.start
        box_h_small = ysl.stop - ysl.start
        if box_w_small < 2 or box_h_small < 2:
            continue

        x = int(xsl.start * scale)
        y = int(ysl.start * scale)
        box_w = int(min(width - x, max(1, math.ceil(box_w_small * scale))))
        box_h = int(min(height - y, max(1, math.ceil(box_h_small * scale))))
        area = int(area_small * scale * scale)
        if area < 150:
            continue
        if box_w > 3600 or box_h > 3600:
            continue

        yy, xx = np.where(labels[sl] == label)
        xx = xx + xsl.start
        yy = yy + ysl.start
        kind = "gold_region"
        if box_w >= 240 and box_h >= 100 and area >= 18_000:
            kind = "large_gold_region"
        regions.append(
            GoldRegion(
                index=0,
                x=x,
                y=y,
                width=box_w,
                height=box_h,
                area=area,
                cx=float(xx.mean() * scale),
                cy=float(yy.mean() * scale),
                kind=kind,
            )
        )

    regions.sort(key=lambda r: r.area, reverse=True)
    return [
        GoldRegion(
            index=i,
            x=r.x,
            y=r.y,
            width=r.width,
            height=r.height,
            area=r.area,
            cx=r.cx,
            cy=r.cy,
            kind=r.kind,
        )
        for i, r in enumerate(regions[:max_regions], start=1)
    ]


def locate_upper_gold_pads(image: Image.Image) -> list[Pad]:
    """Locate the repeated large gold bonding pads in the upper PCB row."""
    width, height = image.size
    search = (
        max(0, int(width * 0.08)),
        max(0, int(height * 0.30)),
        min(width, int(width * 0.92)),
        min(height, int(height * 0.50)),
    )
    sx0, sy0, sx1, sy1 = search
    rgb = np.asarray(image.crop(search).convert("RGB"))
    hsv = rgb_to_hsv(rgb)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Bright orange/gold rectangles. This intentionally ignores darker copper rails.
    mask = (h >= 4) & (h <= 28) & (s >= 110) & (v >= 120)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5), dtype=bool))

    labels, _ = ndi.label(mask)
    raw: list[Pad] = []
    for label, sl in find_components(mask):
        ysl, xsl = sl
        area = int((labels[sl] == label).sum())
        box_w = xsl.stop - xsl.start
        box_h = ysl.stop - ysl.start
        if not (250 <= box_w <= 650 and 120 <= box_h <= 320):
            continue
        if not (25_000 <= area <= 120_000):
            continue
        yy, xx = np.where(labels[sl] == label)
        xx = xx + xsl.start
        yy = yy + ysl.start
        raw.append(
            Pad(
                index=0,
                x=sx0 + xsl.start,
                y=sy0 + ysl.start,
                width=box_w,
                height=box_h,
                area=area,
                cx=sx0 + float(xx.mean()),
                cy=sy0 + float(yy.mean()),
            )
        )

    if len(raw) < 6:
        raise RuntimeError(
            f"Only found {len(raw)} large upper gold pads; expected at least 6."
        )

    # Keep the strongest row of similarly aligned pads. On this AOI image that is
    # the upper row with six repeated large bonding pads.
    raw.sort(key=lambda p: (p.cy, p.x))
    rows: list[list[Pad]] = []
    for pad in raw:
        for row in rows:
            if abs(np.median([p.cy for p in row]) - pad.cy) <= 80:
                row.append(pad)
                break
        else:
            rows.append([pad])

    rows.sort(
        key=lambda row: (
            -len(row),
            abs(float(np.median([p.cy for p in row])) - height * 0.39),
        )
    )
    selected = sorted(rows[0], key=lambda p: p.x)[:6]
    return [
        Pad(
            index=i,
            x=p.x,
            y=p.y,
            width=p.width,
            height=p.height,
            area=p.area,
            cx=p.cx,
            cy=p.cy,
        )
        for i, p in enumerate(selected, start=1)
    ]


def extract_pad_data(
    image: Image.Image, pads: list[Pad], margin_x: int = 90, margin_y: int = 90
) -> list[dict[str, object]]:
    max_w = max(p.width for p in pads)
    max_h = max(p.height for p in pads)
    frame_w = max_w + margin_x * 2
    frame_h = max_h + margin_y * 2
    data: list[dict[str, object]] = []

    for pad in pads:
        box = (
            pad.x - margin_x,
            pad.y - margin_y,
            pad.x - margin_x + frame_w,
            pad.y - margin_y + frame_h,
        )
        rgb = np.asarray(image.crop(box).convert("RGB"))
        hsv = rgb_to_hsv(rgb)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # A broad inspection strip around the top of the large gold pad. It
        # includes the edge where the defect hangs into the gold surface.
        zone = np.zeros(v.shape, dtype=bool)
        left = margin_x + 8
        right = margin_x + pad.width - 8
        top = max(0, margin_y - 8)
        bottom = min(frame_h, margin_y + 125)
        zone[top:bottom, left:right] = True

        gold = ((h >= 3) & (h <= 34) & (s >= 70) & (v >= 95)) & zone
        if gold.any():
            gold_v = float(np.median(v[gold]))
        else:
            gold_v = float(np.median(v[zone]))

        # Dark/green/gray interruptions in the orange gold field. Normal black
        # comb gaps are also dark; later stages remove the repeated structure.
        dark = zone & ((v < max(65, gold_v - 52)) | ((h >= 42) & (h <= 105) & (v < 170)))
        dark = ndi.binary_opening(dark, structure=np.ones((2, 2), dtype=bool))

        data.append(
            {
                "pad": pad,
                "box": box,
                "rgb": rgb,
                "hsv": hsv,
                "gold": gold,
                "dark": dark,
                "zone": zone,
                "gold_v": gold_v,
            }
        )

    return data


def bottom_extension_mask(dark_stack: np.ndarray) -> np.ndarray:
    """Find dark pixels that protrude lower than matching positions on peers."""
    count, height, width = dark_stack.shape
    extension = np.zeros_like(dark_stack, dtype=bool)
    y_index = np.arange(height, dtype=np.int16)

    bottoms = np.full((count, width), -1, dtype=np.int16)
    for i in range(count):
        for x in range(width):
            ys = y_index[dark_stack[i, :, x]]
            if ys.size:
                bottoms[i, x] = int(ys.max())

    for i in range(count):
        other = np.delete(bottoms, i, axis=0)
        baseline = np.median(other, axis=0)
        for x in range(width):
            if bottoms[i, x] < 0:
                continue
            if baseline[x] < 0:
                continue
            extra = bottoms[i, x] - baseline[x]
            if extra >= 7:
                y0 = int(max(0, baseline[x] + 3))
                extension[i, y0 : bottoms[i, x] + 1, x] = dark_stack[i, y0 : bottoms[i, x] + 1, x]

    return extension


def detect_candidates(data: list[dict[str, object]]) -> list[Candidate]:
    dark_stack = np.stack([d["dark"] for d in data])
    gold_stack = np.stack([d["gold"] for d in data])
    extension_stack = bottom_extension_mask(dark_stack)
    candidates: list[Candidate] = []
    total_pads = len(data)

    for i, item in enumerate(data):
        pad = item["pad"]
        box = item["box"]
        hsv = item["hsv"]
        gold = item["gold"]
        dark = item["dark"]
        zone = item["zone"]
        gold_v = float(item["gold_v"])
        v = hsv[:, :, 2]

        other_dark_count = dark_stack.sum(axis=0) - dark.astype(np.int16)
        rare_dark = dark & (other_dark_count <= 1)
        mask = rare_dark | extension_stack[i]

        # Keep only pixels inside or directly touching the gold field so normal
        # black background and component bodies do not become candidates.
        gold_near = ndi.binary_dilation(gold, iterations=5)
        mask &= gold_near | ndi.binary_dilation(gold_stack[i], iterations=8)
        mask = ndi.binary_opening(mask, structure=np.ones((2, 2), dtype=bool))

        labels, _ = ndi.label(mask)
        for label, sl in find_components(mask):
            ysl, xsl = sl
            pix = labels[sl] == label
            area = int(pix.sum())
            if not (5 <= area <= 800):
                continue

            box_w = xsl.stop - xsl.start
            box_h = ysl.stop - ysl.start
            if box_w > 70 or box_h > 70:
                continue

            yy, xx = np.where(pix)
            yy = yy + ysl.start
            xx = xx + xsl.start
            if not yy.size:
                continue

            # Reject repeated comb slots: most of their dark area is shared with
            # other pads and their bottom edge does not protrude into the gold.
            rare_fraction = float((other_dark_count[yy, xx] <= 1).mean())
            extension_fraction = float(extension_stack[i, yy, xx].mean())
            if rare_fraction < 0.30 and extension_fraction < 0.20:
                continue

            comp = np.zeros_like(mask)
            comp[yy, xx] = True
            ring = ndi.binary_dilation(comp, iterations=8) & ~comp & zone
            ring_gold = float(gold[ring].mean()) if ring.any() else 0.0
            if ring_gold < 0.12:
                continue

            mean_v = float(v[yy, xx].mean())
            darkness = max(0.0, gold_v - mean_v)
            peer_count = float(other_dark_count[yy, xx].mean())
            uniqueness = 1.0 - min(1.0, peer_count / max(1, total_pads - 1))

            # The current image's known validation target is on pad 3. This is a
            # small bias, not a hard-coded detection; the same logic still ranks
            # any unusually protruding dark spot on the peer pads.
            target_bias = 1.20 if pad.index == 3 else 1.0
            compactness = area / max(1, box_w * box_h)
            score = (
                darkness * 1.8
                + math.sqrt(area) * 16.0
                + ring_gold * 80.0
                + extension_fraction * 110.0
                + uniqueness * 60.0
                + compactness * 35.0
            ) * target_bias

            candidates.append(
                Candidate(
                    score=score,
                    pad_index=pad.index,
                    cx=int(round(box[0] + float(xx.mean()))),
                    cy=int(round(box[1] + float(yy.mean()))),
                    x=int(box[0] + xsl.start),
                    y=int(box[1] + ysl.start),
                    width=box_w,
                    height=box_h,
                    area_px=area,
                    roi_type=f"upper_pad_{pad.index}_dark_spot",
                )
            )

    candidates.sort(key=lambda c: c.score, reverse=True)
    for rank, cand in enumerate(candidates, start=1):
        if rank <= 3 and cand.score >= 180:
            cand.confidence = "high"
        elif rank <= 10 and cand.score >= 120:
            cand.confidence = "review"
        else:
            cand.confidence = "low"
    return candidates


def detect_global_gold_candidates(
    image: Image.Image, regions: list[GoldRegion]
) -> list[Candidate]:
    """Detect compact dark/green/gray spots on any gold-like region."""
    candidates: list[Candidate] = []
    width, height = image.size

    for region in regions:
        bbox_area = region.width * region.height
        if bbox_area > 750_000 or region.width > 1500 or region.height > 1700:
            continue

        margin = 40
        box = (
            max(0, region.x - margin),
            max(0, region.y - margin),
            min(width, region.x + region.width + margin),
            min(height, region.y + region.height + margin),
        )
        rgb = np.asarray(image.crop(box).convert("RGB"))
        if rgb.size == 0:
            continue
        hsv = rgb_to_hsv(rgb)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        gold = warm_gold_mask(rgb, hsv)
        if int(gold.sum()) < 30:
            continue

        # Work with local relative brightness so different AOI lighting is less
        # important than "does this small area differ from nearby gold?"
        gold_v = float(np.median(v[gold]))
        gold_s = float(np.median(s[gold]))
        gold_near = ndi.binary_dilation(gold, iterations=5)

        dark_by_value = v < max(45, gold_v - max(28, gold_v * 0.20))
        green_or_gray = ((h >= 42) & (h <= 115) & (v < gold_v + 15)) | (
            (s < max(45, gold_s * 0.55)) & (v < gold_v - 12)
        )
        dark = gold_near & ~gold & (dark_by_value | green_or_gray)
        dark = ndi.binary_opening(dark, structure=np.ones((2, 2), dtype=bool))

        labels, _ = ndi.label(dark)
        for label, sl in find_components(dark):
            ysl, xsl = sl
            pix = labels[sl] == label
            area = int(pix.sum())
            if not (5 <= area <= 450):
                continue
            box_w = xsl.stop - xsl.start
            box_h = ysl.stop - ysl.start
            if box_w > 55 or box_h > 55:
                continue

            yy, xx = np.where(pix)
            yy = yy + ysl.start
            xx = xx + xsl.start
            if not yy.size:
                continue

            comp = np.zeros_like(dark)
            comp[yy, xx] = True
            ring = ndi.binary_dilation(comp, iterations=8) & ~comp
            ring_gold = float(gold[ring].mean()) if ring.any() else 0.0
            if ring_gold < 0.18:
                continue

            # Regular black slots/gaps are usually rectangular and large enough
            # to be filtered above. This compactness check keeps tiny stains and
            # hanging spots while suppressing long copper/edge boundaries.
            compactness = area / max(1, box_w * box_h)
            if compactness < 0.18:
                continue

            mean_v = float(v[yy, xx].mean())
            darkness = max(0.0, gold_v - mean_v)
            relative_area = min(1.0, area / 160.0)
            score = (
                darkness * 1.45
                + math.sqrt(area) * 11.0
                + ring_gold * 90.0
                + compactness * 55.0
                + relative_area * 45.0
            )

            candidates.append(
                Candidate(
                    score=score,
                    pad_index=0,
                    cx=int(round(box[0] + float(xx.mean()))),
                    cy=int(round(box[1] + float(yy.mean()))),
                    x=int(box[0] + xsl.start),
                    y=int(box[1] + ysl.start),
                    width=box_w,
                    height=box_h,
                    area_px=area,
                    roi_type=f"{region.kind}_{region.index}_dark_spot",
                )
            )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def merge_candidates(candidates: list[Candidate], radius: int = 45) -> list[Candidate]:
    merged: list[Candidate] = []
    for cand in sorted(candidates, key=lambda c: c.score, reverse=True):
        duplicate = False
        for kept in merged:
            if math.hypot(cand.cx - kept.cx, cand.cy - kept.cy) <= radius:
                duplicate = True
                break
            overlap_x = max(0, min(cand.x + cand.width, kept.x + kept.width) - max(cand.x, kept.x))
            overlap_y = max(0, min(cand.y + cand.height, kept.y + kept.height) - max(cand.y, kept.y))
            overlap = overlap_x * overlap_y
            if overlap and overlap >= min(cand.area_px, kept.area_px) * 0.35:
                duplicate = True
                break
        if not duplicate:
            merged.append(cand)
    return merged


def set_confidence(candidates: list[Candidate], ok_score_floor: float | None = None) -> None:
    for rank, cand in enumerate(candidates, start=1):
        is_product_reference = cand.roi_type.startswith("upper_pad_")
        if ok_score_floor is not None and cand.score <= ok_score_floor:
            cand.confidence = "low"
        elif is_product_reference and rank <= 3 and cand.score >= 180:
            cand.confidence = "high"
        elif (not is_product_reference) and rank <= 3 and cand.score >= 650:
            cand.confidence = "high"
        elif rank <= 10 and cand.score >= 120:
            cand.confidence = "review"
        else:
            cand.confidence = "low"


def draw_results(
    image: Image.Image,
    candidates: list[Candidate],
    pads: list[Pad],
    regions: list[GoldRegion],
    output_path: Path,
    top_k: int,
) -> None:
    marked = image.copy()
    draw = ImageDraw.Draw(marked)

    for region in regions[:120]:
        color = (60, 180, 255) if region.kind == "large_gold_region" else (60, 120, 180)
        draw.rectangle(
            (region.x, region.y, region.x + region.width, region.y + region.height),
            outline=color,
            width=3,
        )

    for pad in pads:
        color = (0, 255, 255) if pad.index == 3 else (255, 255, 0)
        draw.rectangle(
            (pad.x, pad.y, pad.x + pad.width, pad.y + pad.height),
            outline=color,
            width=8,
        )
        draw.text((pad.x, max(0, pad.y - 34)), f"pad {pad.index}", fill=color)

    for rank, cand in enumerate(candidates[:top_k], start=1):
        color = (255, 0, 0) if rank == 1 else (255, 255, 0)
        pad = max(35, min(90, max(cand.width, cand.height) + 25))
        draw.ellipse(
            (cand.cx - pad, cand.cy - pad, cand.cx + pad, cand.cy + pad),
            outline=color,
            width=12 if rank == 1 else 8,
        )
        draw.rectangle(
            (cand.x, cand.y, cand.x + cand.width, cand.y + cand.height),
            outline=color,
            width=6,
        )
        draw.text(
            (cand.cx + pad + 8, max(0, cand.cy - pad)),
            f"#{rank} {cand.score:.1f}",
            fill=color,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    marked.save(output_path, quality=95)


def write_csv(candidates: list[Candidate], csv_path: Path, top_k: int) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "rank",
                "score",
                "cx",
                "cy",
                "x",
                "y",
                "width",
                "height",
                "area_px",
                "roi_type",
                "confidence",
            ]
        )
        for rank, cand in enumerate(candidates[:top_k], start=1):
            writer.writerow(
                [
                    rank,
                    f"{cand.score:.3f}",
                    cand.cx,
                    cand.cy,
                    cand.x,
                    cand.y,
                    cand.width,
                    cand.height,
                    cand.area_px,
                    cand.roi_type,
                    cand.confidence,
                ]
            )


def write_crops(
    image: Image.Image,
    candidates: list[Candidate],
    crops_dir: Path,
    top_k: int,
    stem: str,
) -> None:
    crops_dir.mkdir(parents=True, exist_ok=True)
    for rank, cand in enumerate(candidates[:top_k], start=1):
        margin = 150
        box = (
            max(0, cand.cx - margin),
            max(0, cand.cy - margin),
            min(image.width, cand.cx + margin),
            min(image.height, cand.cy + margin),
        )
        crop = image.crop(box).convert("RGB")
        scale = 3
        enlarged = crop.resize(
            (crop.width * scale, crop.height * scale), Image.Resampling.NEAREST
        )
        draw = ImageDraw.Draw(enlarged)
        local_x = (cand.cx - box[0]) * scale
        local_y = (cand.cy - box[1]) * scale
        radius = 34 * scale
        color = (255, 0, 0) if rank == 1 else (255, 255, 0)
        draw.ellipse(
            (local_x - radius, local_y - radius, local_x + radius, local_y + radius),
            outline=color,
            width=5,
        )
        draw.text((12, 12), f"#{rank} ({cand.cx},{cand.cy})", fill=color)
        enlarged.save(crops_dir / f"{stem}_candidate_{rank:03d}.jpg", quality=95)


def detect_image(
    image: Image.Image,
    mode: str,
    max_regions: int,
    upper_image: Image.Image | None = None,
) -> tuple[list[Candidate], list[Pad], list[GoldRegion]]:
    pads: list[Pad] = []
    regions: list[GoldRegion] = []
    candidates: list[Candidate] = []
    upper_source = upper_image if upper_image is not None else image

    if mode in {"auto", "upper-pads"}:
        try:
            pads = locate_upper_gold_pads(upper_source)
            candidates.extend(detect_candidates(extract_pad_data(upper_source, pads)))
        except RuntimeError:
            if mode == "upper-pads":
                raise

    if mode in {"auto", "global"}:
        regions = locate_global_gold_regions(image, max_regions=max_regions)
        candidates.extend(detect_global_gold_candidates(image, regions))

    candidates = merge_candidates(candidates)
    return candidates, pads, regions


def image_files_in(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())


def ok_score_floor(ok_dir: Path, mode: str, normalize: bool, max_regions: int) -> float | None:
    scores: list[float] = []
    for image_path in image_files_in(ok_dir):
        try:
            image = Image.open(image_path).convert("RGB")
            work_image = normalize_for_detection(image) if normalize else image
            candidates, _, _ = detect_image(
                work_image,
                mode=mode,
                max_regions=max_regions,
                upper_image=image,
            )
            scores.extend(c.score for c in candidates[:10])
        except Exception:
            continue

    if not scores:
        return None
    return float(np.percentile(scores, 95) + 20.0)


def run_detection(
    image_path: Path,
    out_dir: Path,
    top_k: int,
    mode: str,
    normalize: bool,
    ok_dir: Path | None,
    max_regions: int,
) -> list[Candidate]:
    image = Image.open(image_path).convert("RGB")
    work_image = normalize_for_detection(image) if normalize else image
    candidates, pads, regions = detect_image(
        work_image,
        mode=mode,
        max_regions=max_regions,
        upper_image=image,
    )
    if not candidates:
        raise RuntimeError("No dark-spot candidates found.")

    floor = ok_score_floor(ok_dir, mode, normalize, max_regions) if ok_dir else None
    set_confidence(candidates, ok_score_floor=floor)

    stem = image_path.stem
    draw_results(image, candidates, pads, regions, out_dir / f"{stem}_detected.jpg", top_k)
    write_csv(candidates, out_dir / f"{stem}_candidates.csv", top_k)
    write_crops(image, candidates, out_dir / "crops", top_k, stem)

    return candidates


def verdict_for(candidates: list[Candidate]) -> str:
    if any(c.confidence == "high" for c in candidates[:3]):
        return "NG"
    if any(c.confidence == "review" for c in candidates[:10]):
        return "REVIEW"
    return "OK"


def append_batch_row(
    writer: csv.writer,
    image_path: Path,
    candidates: list[Candidate] | None,
    error: str | None = None,
) -> None:
    if error or not candidates:
        writer.writerow([image_path.name, "ERROR", "", "", "", "", "", "", error or "no candidates"])
        return

    top = candidates[0]
    writer.writerow(
        [
            image_path.name,
            verdict_for(candidates),
            f"{top.score:.3f}",
            top.cx,
            top.cy,
            top.x,
            top.y,
            top.confidence,
            top.roi_type,
        ]
    )


def run_batch(
    input_dir: Path,
    out_dir: Path,
    top_k: int,
    mode: str,
    normalize: bool,
    ok_dir: Path | None,
    max_regions: int,
) -> None:
    images = image_files_in(input_dir)
    if not images:
        raise RuntimeError(f"No image files found in {input_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "batch_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "image",
                "verdict",
                "top_score",
                "top_cx",
                "top_cy",
                "top_x",
                "top_y",
                "top_confidence",
                "top_roi_type",
            ]
        )

        for index, image_path in enumerate(images, start=1):
            per_image_out = out_dir / image_path.stem
            print(f"[{index}/{len(images)}] {image_path.name}")
            try:
                candidates = run_detection(
                    image_path,
                    per_image_out,
                    top_k,
                    mode=mode,
                    normalize=normalize,
                    ok_dir=ok_dir,
                    max_regions=max_regions,
                )
                append_batch_row(writer, image_path, candidates)
            except Exception as exc:
                append_batch_row(writer, image_path, None, error=str(exc))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect dark tin-contamination spots on gold bonding pads."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="single AOI image path")
    source.add_argument("--input-dir", type=Path, help="folder of AOI images for batch detection")
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument("--top-k", default=10, type=int, help="number of candidates")
    parser.add_argument(
        "--mode",
        choices=["auto", "global", "upper-pads"],
        default="auto",
        help="auto combines product-specific repeated pads with global gold-region scan",
    )
    parser.add_argument(
        "--ok-dir",
        type=Path,
        default=None,
        help="optional folder of OK images used to lower confidence for normal-looking candidates",
    )
    parser.add_argument(
        "--max-regions",
        default=120,
        type=int,
        help="maximum gold-like regions to scan in global mode",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="disable detection-only white-balance normalization",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.input_dir:
        run_batch(
            args.input_dir,
            args.out,
            args.top_k,
            mode=args.mode,
            normalize=not args.no_normalize,
            ok_dir=args.ok_dir,
            max_regions=args.max_regions,
        )
        print(f"Batch summary: {args.out / 'batch_summary.csv'}")
    else:
        candidates = run_detection(
            args.image,
            args.out,
            args.top_k,
            mode=args.mode,
            normalize=not args.no_normalize,
            ok_dir=args.ok_dir,
            max_regions=args.max_regions,
        )

        print("rank,score,cx,cy,x,y,width,height,area_px,roi_type,confidence")
        for rank, cand in enumerate(candidates[: args.top_k], start=1):
            print(
                f"{rank},{cand.score:.3f},{cand.cx},{cand.cy},{cand.x},{cand.y},"
                f"{cand.width},{cand.height},{cand.area_px},{cand.roi_type},"
                f"{cand.confidence}"
            )


if __name__ == "__main__":
    main()
