"""Composite and check raster figure edits using Pillow."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from PIL import Image, ImageChops, ImageDraw


def read_image(path, mode="RGBA"):
    with Image.open(path) as source:
        if source.getexif().get(274, 1) != 1:
            raise ValueError(f"{path}: normalize EXIF orientation and coordinates first")
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError(f"{path}: expected a single frame")
        return source.convert(mode)


def save_png(image, path, profile=None):
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError(f"{path}: lossless PNG output required")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        image.save(temp_path, format="PNG", icc_profile=profile)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def nonzero(mask):
    return mask.point([0] + [255] * 255)


def permitted(size, edit_path, protect_path):
    edit = read_image(edit_path, "L")
    if edit.size != size:
        raise ValueError("edit mask must match parent dimensions")
    if protect_path:
        protect = read_image(protect_path, "L")
        if protect.size != size:
            raise ValueError("protect mask must match parent dimensions")
        edit.paste(0, (0, 0), nonzero(protect))
    if edit.getbbox() is None:
        raise ValueError("no editable pixels remain")
    return edit


def digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def pixel_audit(parent, result, edit):
    if parent.size != result.size:
        raise ValueError("result dimensions differ from parent")
    channels = ImageChops.difference(parent, result).split()
    changed = ImageChops.lighter(
        ImageChops.lighter(channels[0], channels[1]),
        ImageChops.lighter(channels[2], channels[3]),
    )
    changed = nonzero(changed)
    locked = ImageChops.multiply(changed, ImageChops.invert(nonzero(edit)))
    if locked.getbbox():
        raise ValueError(f"{locked.histogram()[255]} changed locked pixels in {locked.getbbox()}")
    if changed.getbbox() is None:
        raise ValueError("no actual pixel change")
    return {
        "dimensions": list(parent.size),
        "editable_pixels": nonzero(edit).histogram()[255],
        "changed_pixels": changed.histogram()[255],
        "changed_bbox": list(changed.getbbox()),
        "changed_locked_pixels": 0,
    }


def image_audit(parent_path, result_path, mask, protect):
    parent, result = read_image(parent_path), read_image(result_path)
    edit = permitted(parent.size, mask, protect)
    return pixel_audit(parent, result, edit) | {
        "parent_sha256": digest(parent_path),
        "result_sha256": digest(result_path),
    }


def compose(args):
    parent = read_image(args.parent)
    edit = permitted(parent.size, args.mask, args.protect)
    candidate = read_image(args.candidate)
    if Path(args.output).resolve() in {
        Path(path).resolve()
        for path in (args.parent, args.candidate, args.mask, args.protect)
        if path
    }:
        raise ValueError("choose a new output path")
    box = tuple(args.box or (0, 0, *parent.size))
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= parent.width and 0 <= y0 < y1 <= parent.height):
        raise ValueError("candidate box is outside the parent")
    if candidate.size != (x1 - x0, y1 - y0):
        raise ValueError("align candidate pixels to their parent box first")
    mx0, my0, mx1, my1 = edit.getbbox()
    if not (x0 <= mx0 and y0 <= my0 and mx1 <= x1 and my1 <= y1):
        raise ValueError("candidate box does not cover the effective edit mask")
    # Match profiles externally if the two inputs carry different profiles.
    parent_profile = parent.info.get("icc_profile")
    candidate_profile = candidate.info.get("icc_profile")
    if candidate_profile and candidate_profile != parent_profile:
        raise ValueError("convert the candidate to the parent color space before compositing")
    result = parent.copy()
    result.paste(candidate, box, edit.crop(box))
    stats = pixel_audit(parent, result, edit)
    save_png(result, args.output, parent_profile)
    return stats | {
        "parent_sha256": digest(args.parent),
        "result_sha256": digest(args.output),
    }


def compare(args):
    panels = []
    for before_path, after_path, label in args.pair:
        before, after = read_image(before_path), read_image(after_path)
        if before.size != after.size:
            raise ValueError("a comparison pair must share dimensions")
        for panel in (before, after):
            panel.thumbnail((args.panel_width, args.panel_width), Image.Resampling.LANCZOS)
        panels.append((before, after, label))
    column = max(before.width for before, _, _ in panels)
    gutter, header = 18, 42
    width = 2 * column + 3 * gutter
    height = gutter + sum(before.height + header + gutter for before, _, _ in panels)
    sheet = Image.new("RGB", (width, height), (250, 250, 249))
    draw = ImageDraw.Draw(sheet)
    top = gutter
    for before, after, label in panels:
        right = 2 * gutter + column
        label_ascii = label.encode("ascii", "replace").decode()
        draw.text((gutter, top), f"Before | {label_ascii}", fill="#202124")
        draw.text((right, top), "After", fill="#202124")
        sheet.paste(before, (gutter, top + header), before.getchannel("A"))
        sheet.paste(after, (right, top + header), after.getchannel("A"))
        top += before.height + header + gutter
    save_png(sheet, args.output)


def check_result(args):
    case = json.loads(Path(args.case).read_text(encoding="utf-8"))
    result_path = Path(args.result).resolve()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("case_id") != case["case_id"]:
        raise ValueError("case_id does not match")
    type_map = {
        "path": (str,), "string": (str,), "integer": (int,),
        "number": (int, float), "boolean": (bool,), "array": (list,), "object": (dict,),
    }
    for key, rule in case["output_contract"].items():
        if key not in result:
            if rule.get("required", True):
                raise ValueError(f"missing result field: {key}")
            continue
        value = result[key]
        kind = rule.get("type")
        if kind in type_map and type(value) not in type_map[kind]:
            raise ValueError(f"{key}: expected {kind}")
        if "value" in rule and value != rule["value"]:
            raise ValueError(f"{key}: expected fixed value {rule['value']!r}")
        if kind == "path":
            relpath = Path(value)
            root = result_path.parent
            path = (root / relpath).resolve()
            if relpath.is_absolute() or root not in path.parents:
                raise ValueError(f"{key}: expected a relative path inside output directory")
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"{key}: missing or empty output {relpath}")
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
                with Image.open(path) as image:
                    image.verify()
    return {"case_id": result["case_id"], "validated": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("compose", "audit"):
        command = commands.add_parser(action)
        command.add_argument("parent")
        command.add_argument("candidate" if action == "compose" else "result")
        command.add_argument("mask")
        command.add_argument("--protect")
        if action == "compose":
            command.add_argument("output")
            command.add_argument("--box", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    comparison = commands.add_parser("compare")
    comparison.add_argument("output")
    comparison.add_argument("--pair", nargs=3, required=True, action="append",
                            metavar=("BEFORE", "AFTER", "LABEL"))
    comparison.add_argument("--panel-width", type=int, default=1200)
    result = commands.add_parser("check-result")
    result.add_argument("case")
    result.add_argument("result")
    args = parser.parse_args()
    try:
        if args.command == "compose":
            report = compose(args)
        elif args.command == "audit":
            report = image_audit(args.parent, args.result, args.mask, args.protect)
        elif args.command == "compare":
            compare(args)
            return
        else:
            report = check_result(args)
        print(json.dumps(report, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"{args.command}: {exc}")


if __name__ == "__main__":
    main()
