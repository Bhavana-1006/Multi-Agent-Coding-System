"""Execute 16 diverse Rangoli prompts end-to-end, validate every PNG, and create a visual contact sheet."""

import os
import sys
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PIL import Image, ImageDraw
from execution.rangoli_generator import parse_rangoli_constraints, build_rangoli_script_from_spec
from execution.pytest_runner import run_script_in_sandbox
from execution.visual_validator import validate_rangoli_image

PROMPTS = [
    # 10 user-requested example prompts
    "Draw a flower Rangoli with 8 petals, each having a different colour.",
    "Create a lotus Rangoli with 12 symmetrical petals.",
    "Generate a peacock Rangoli with detailed feathers.",
    "Draw a butterfly Rangoli with colourful wings.",
    "Create a geometric Rangoli with 8-fold rotational symmetry.",
    "Generate a traditional Indian dotted Rangoli using a 7×7 dot grid.",
    "Draw a circular Rangoli with multiple layers of floral patterns.",
    "Create a Diwali Rangoli with flowers, diyas and decorative elements.",
    "Generate a heart-shaped Rangoli with decorative borders.",
    "Draw a complex symmetrical Kolam design.",
    # 6 unseen natural-language prompts
    "Create a spiral mandala Rangoli with 10-fold symmetry in cyan and purple.",
    "Draw a lotus Rangoli with 16 petals in red, gold, and white with decorative border.",
    "Generate a flower Rangoli with 6 petals and 4 glowing diyas around the rim.",
    "Draw a diamond sikku kolam using a 9x9 dot grid.",
    "Create a geometric star Rangoli with 6-fold symmetry and 4 layers.",
    "Draw a heart-shaped Rangoli with red and pink flowers and sparkles.",
]


def main():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "generated_rangoli", "batch_16"))
    os.makedirs(out_dir, exist_ok=True)
    results = []
    thumbs = []

    for idx, prompt in enumerate(PROMPTS, 1):
        spec = parse_rangoli_constraints(prompt)
        code = build_rangoli_script_from_spec(spec)
        prefix = f"sample_{idx:02d}_{spec['primary_motif']}"
        res = run_script_in_sandbox(
            code=code,
            timeout=25.0,
            save_png=True,
            png_output_dir=out_dir,
            png_prefix=prefix,
        )
        png_path = res.get("png_path")
        val = validate_rangoli_image(png_path=png_path, design_spec=spec, code=code)
        ok = bool(res["success"] and val["valid"])
        status = "PASS" if ok else "FAIL"
        print(
            f"[{idx:02d}/16] {status} | motif={spec['primary_motif']:14s} | "
            f"{val['width']}x{val['height']} | fg={val['foreground_ratio']:.2f} | "
            f"hues={val['distinct_hue_buckets']:2d} | {prompt}"
        )
        if not ok:
            print(f"       ERR: {res.get('error') or ''} | {val.get('summary')}")
        results.append({
            "index": idx,
            "prompt": prompt,
            "motif": spec["primary_motif"],
            "shape": spec["shape"],
            "petal_count": spec["petal_count"],
            "distinct_colors": spec["distinct_petal_colors"],
            "success": ok,
            "png_path": png_path,
            "validation": val,
        })
        if png_path and os.path.isfile(png_path):
            im = Image.open(png_path).convert("RGB").resize((360, 360), Image.Resampling.LANCZOS)
            thumbs.append((idx, spec["primary_motif"], im))

    # Build 4x4 contact sheet for quick visual inspection
    if thumbs:
        cols, rows = 4, 4
        cell_w, cell_h = 370, 396
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 18, 28))
        draw = ImageDraw.Draw(sheet)
        for idx, motif, im in thumbs:
            r = (idx - 1) // cols
            c = (idx - 1) % cols
            x0, y0 = c * cell_w + 5, r * cell_h + 5
            sheet.paste(im, (x0, y0))
            draw.text((x0 + 8, y0 + 365), f"#{idx:02d} {motif}", fill=(255, 220, 120))
        sheet_path = os.path.join(out_dir, "contact_sheet_16.png")
        sheet.save(sheet_path)
        print(f"\nSaved contact sheet: {sheet_path}")

    passed = sum(1 for r in results if r["success"])
    print(f"\nSUMMARY: {passed}/{len(results)} passed visual validation.")
    report_path = os.path.join(out_dir, "report_16.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
