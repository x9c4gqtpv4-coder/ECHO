"""Local review previews; never edits masters or approves image quality.

JPEGs are intentionally 8-bit viewing copies. Each original is opened and
reduced separately; whole SKU image arrays are never held in memory together.
"""
from __future__ import annotations

import hashlib
import html
from io import BytesIO
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps


_REFERENCE_NOTE = "参考图仅用于场景风格；未经确认，不作为同一人物的肤色标准。"
_FONTS = ("/System/Library/Fonts/STHeiti Medium.ttc",
          "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
          "C:/Windows/Fonts/msyh.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def _font(size):
    for path in _FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size), True
    return ImageFont.load_default(size=size), False


def _image_size(path):
    path = Path(path).resolve(strict=True)
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1 or image.width*image.height > 32_000_000:
            raise ValueError("Preview requires a single image of at most 32 megapixels")
        size = image.size
        if image.getexif().get(274, 1) in (5, 6, 7, 8):
            size = size[::-1]
    return path, size


def _small(path, bounds, crop=None):
    with Image.open(path) as original:
        # JPEG decoder can reduce before allocation. PNG is decoded once here.
        if crop is None:
            original.draft("RGB", bounds)
        image = ImageOps.exif_transpose(original)
        if crop is not None:
            x, y, width, height = crop
            box = (int(x*image.width), int(y*image.height),
                   min(image.width, math.ceil((x+width)*image.width)),
                   min(image.height, math.ceil((y+height)*image.height)))
            image = image.crop(box)
        image.thumbnail(bounds, Image.Resampling.LANCZOS)
        profile = original.info.get("icc_profile")
        if profile:
            image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(BytesIO(profile)),
                                             ImageCms.createProfile("sRGB"), outputMode="RGB")
        else:
            if image.mode in {"CMYK", "LAB"}:
                raise ValueError("Preview needs a valid profile for CMYK/LAB")
            image = image.convert("RGB")
        return image.copy()


def _publish_image(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".preview-", suffix=".jpg", dir=path.parent)
    os.close(descriptor)
    staged = Path(name)
    try:
        image.save(staged, "JPEG", quality=94, subsampling=0,
                   icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _publish_text(text, path):
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix=".gallery-", suffix=".html", dir=path.parent)
    os.close(descriptor)
    staged = Path(name)
    try:
        staged.write_text(text, encoding="utf-8")
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _check_destinations(paths):
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Review artifact already exists: {path}")


def _box(value):
    try:
        box = tuple(float(v) for v in value)
    except (ValueError, TypeError):
        raise ValueError("Region requires normalized (x, y, width, height)") from None
    if (len(box) != 4 or not all(math.isfinite(v) for v in box)
            or min(box[:2]) < 0 or min(box[2:]) <= 0
            or box[0]+box[2] > 1+1e-12 or box[1]+box[3] > 1+1e-12):
        raise ValueError("Region must be a positive normalized box within the image")
    return box


def _crop_regions(regions, crop_mask_paths, image_size):
    boxes, warnings = {}, []
    for name, region in (regions or {}).items():
        boxes[str(name)] = _box(region)
    for name, path in (crop_mask_paths or {}).items():
        name = str(name)
        if name in boxes:
            raise ValueError("A region cannot have both a manual box and a mask")
        with Image.open(path) as mask:
            if mask.size != image_size or getattr(mask, "n_frames", 1) != 1:
                raise ValueError("Crop mask must match the canonical source dimensions")
            # Masks are review selectors, not edit opacity; use their opaque core.
            support = mask.convert("L").point(lambda value: 255 if value >= 128 else 0)
            bounds = support.getbbox()
        if bounds is None:
            warnings.append(f"empty_crop_mask:{name}")
            continue
        left, top, right, bottom = bounds
        margin = max(4, round(max(right-left, bottom-top)*.1))
        left, top = max(0, left-margin), max(0, top-margin)
        right, bottom = min(image_size[0], right+margin), min(image_size[1], bottom+margin)
        boxes[name] = (left/image_size[0], top/image_size[1],
                       (right-left)/image_size[0], (bottom-top)/image_size[1])
    if len(boxes) > 16:
        raise ValueError("At most 16 review crops are supported per image")
    return boxes, warnings


def _comparison(paths, labels, *, crop=None, detail=False):
    width, height = (460, 590) if detail else (520, 700)
    gap, header, footer = 12, 54, 38
    canvas = Image.new("RGB", (len(paths)*width+(len(paths)-1)*gap, height+header+footer), "#f5f4f1")
    draw = ImageDraw.Draw(canvas)
    font, chinese = _font(24)
    small_font, _ = _font(16)
    localized = {"source": "原图", "corrected": "校色结果", "reference": "场景参考",
                 "base": "核心校色", "refined": "精细候选"}
    for index, (path, label) in enumerate(zip(paths, labels)):
        x = index*(width+gap)
        draw.text((x+18, 15), localized[label] if chinese else label.upper(), fill="#252525", font=font)
        thumb = _small(path, (width, height), crop=crop)
        canvas.paste(thumb, (x+(width-thumb.width)//2, header+(height-thumb.height)//2))
        thumb.close()
    note = "JPEG 审核预览；原尺寸成品另存。" if chinese else "JPEG review preview; full-resolution master saved separately."
    if "reference" in labels:
        note += " 参考人物不视为同人肤色标准。" if chinese else " Reference subject is not a same-person skin standard."
    draw.text((16, height+header+10), note, fill="#626262", font=small_font)
    return canvas


def create_image_previews(source, output, reference, preview_dir, *, base=None,
                          regions=None, crop_mask_paths=None, label=None):
    """Create triptych and optional detail panels; return a JSON-safe record.

    ``regions`` maps labels to normalized (x,y,width,height) in the source.
    ``crop_mask_paths`` maps labels to same-size grayscale mask files. Detail
    panels compare source/base/refined only: another person's reference face
    is never presented as a spatially corresponding skin target.
    """
    source, size = _image_size(source)
    output, out_size = _image_size(output)
    reference, _ = _image_size(reference)
    if size != out_size:
        raise ValueError("Corrected output must have the same canonical dimensions as source")
    if base is not None:
        base, base_size = _image_size(base)
        if base_size != size:
            raise ValueError("Base output must have the same canonical dimensions as source")
    boxes, warnings = _crop_regions(regions, crop_mask_paths, size)
    destination = Path(preview_dir).resolve()
    identifier = hashlib.sha256((str(source)+"\0"+str(output)).encode()).hexdigest()[:12]
    triptych = destination / f"comparison-{identifier}.jpg"
    details = [{"name": name, "bbox": list(box),
                "path": str(destination / f"detail-{identifier}-{index:02d}.jpg"),
                "panels": ["source", "base", "refined"] if base else ["source", "corrected"]}
               for index, (name, box) in enumerate(boxes.items(), 1)]
    _check_destinations([triptych, *(Path(detail["path"]) for detail in details)])
    canvas = _comparison([source, output, reference], ["source", "corrected", "reference"])
    _publish_image(canvas, triptych)
    canvas.close()
    for detail in details:
        paths = [source, base, output] if base else [source, output]
        canvas = _comparison(paths, detail["panels"], crop=detail["bbox"], detail=True)
        _publish_image(canvas, detail["path"])
        canvas.close()
    return {"label": str(label or source.stem), "source": str(source), "output": str(output),
            "reference": str(reference), "base": str(base) if base else None,
            "triptych": str(triptych), "details": details, "warnings": warnings,
            "original_size": list(size), "preview_bit_depth": 8,
            "accepted": False, "reference_scope": "style_reference_not_confirmed_same_subject"}


def _local_link(path, directory):
    return html.escape(quote(os.path.relpath(Path(path).resolve(), directory), safe="/"), quote=True)


def build_gallery(records, preview_dir, *, title="ECHO 校色测试", reference_note=_REFERENCE_NOTE):
    """Build a contact sheet and standalone local HTML for 1..64 records."""
    records = list(records)
    if not 1 <= len(records) <= 64:
        raise ValueError("Review gallery requires 1..64 image records")
    directory = Path(preview_dir).resolve()
    sheet_path, html_path = directory / "contact-sheet.jpg", directory / "index.html"
    _check_destinations([sheet_path, html_path])
    for record in records:
        _image_size(record["triptych"])
    columns, cell_width, cell_height = min(2, len(records)), 700, 410
    canvas = Image.new("RGB", (columns*cell_width, math.ceil(len(records)/columns)*cell_height+64), "#f5f4f1")
    draw = ImageDraw.Draw(canvas)
    font, chinese = _font(22)
    draw.text((18, 18), str(title) if chinese else "ECHO review contact sheet", fill="#222222", font=font)
    for index, record in enumerate(records):
        x, y = (index%columns)*cell_width, 64+(index//columns)*cell_height
        caption = record["label"] if chinese else f"Image {index+1:02d}"
        draw.text((x+14, y+6), str(caption)[:48], fill="#333333", font=font)
        thumb = _small(record["triptych"], (cell_width-20, cell_height-44))
        canvas.paste(thumb, (x+(cell_width-thumb.width)//2, y+40))
        thumb.close()
    _publish_image(canvas, sheet_path)
    canvas.close()
    cards = []
    for record in records:
        link = lambda path: _local_link(path, directory)
        links = " · ".join(f'<a href="{link(record[key])}">{text}</a>' for key, text in
                           (("source", "原图"), ("output", "原尺寸成品"), ("reference", "参考图")))
        details = "".join(f'<figure><figcaption>{html.escape(str(item["name"]))}</figcaption>'
                          f'<a href="{link(item["path"])}"><img loading="lazy" src="{link(item["path"])}" alt="局部对比"></a></figure>'
                          for item in record.get("details", []))
        cards.append(f'<section><h2>{html.escape(str(record["label"]))}</h2><p>{links}</p>'
                     f'<a href="{link(record["triptych"])}"><img loading="lazy" src="{link(record["triptych"])}" alt="原图、校色结果、场景参考三联图"></a>'
                     f'{details}</section>')
    document = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                f'<title>{html.escape(str(title))}</title><style>'
                'body{margin:0;background:#f5f4f1;color:#282828;font:16px/1.65 system-ui,sans-serif}'
                'main{max-width:1500px;margin:auto;padding:24px}section{background:white;padding:20px;margin:26px 0;border-radius:10px}'
                'h1{margin:0 0 8px}h2{font-size:20px}a{color:#315f78}img{display:block;width:100%;height:auto}'
                'figure{margin:24px 0 0}figcaption{font-weight:600;margin:8px 0}.note{color:#666}'
                '</style><main>'
                f'<h1>{html.escape(str(title))}</h1><p class="note">{html.escape(str(reference_note))}</p>'
                '<p class="note">以下均为待确认候选。JPEG 对比图供查看，交付精度以原尺寸成品为准。</p>'
                f'<p><a href="{_local_link(sheet_path, directory)}">查看全套总览</a></p>'
                + ''.join(cards) + '</main></html>')
    _publish_text(document, html_path)
    return {"html": str(html_path), "contact_sheet": str(sheet_path), "image_count": len(records), "accepted": False}
