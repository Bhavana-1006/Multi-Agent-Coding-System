"""Execute 16 diverse traditional Chukkala Muggu prompts, compare geometry signatures,
validate every PNG, and generate a 4x4 visual contact sheet."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from PIL import Image, ImageDraw
from execution.pytest_runner import run_script_in_sandbox
from execution.rangoli_generator import build_rangoli_script_from_spec, parse_rangoli_constraints
from execution.visual_validator import validate_rangoli_image

PROMPTS = [
    "Draw a 3×3 Chukkala Muggu with straight connecting lines.",
    "Draw a 5×5 Chukkala Muggu using straight connecting lines.",
    "Generate a 7×7 Chukkala Muggu with curved interlocking loops.",
    "Create a 9×9 diamond-shaped dot-grid Muggu.",
    "Draw a 5-4-3-2-1 diamond-shaped traditional Muggu.",
    "Create a 7-6-5-4-3-2-1 diamond dot Muggu.",
    "Generate a continuous-loop Sikku Kolam using a 5×5 dot grid.",
    "Generate a continuous-loop Sikku Kolam using a 7×7 dot grid.",
    "Generate a 9×9 continuous-loop Sikku Kolam.",
    "Generate a floral Chukkala Muggu using 7×7 dots.",
    "Generate a floral Chukkala Muggu using 9×9 dots.",
    "Draw a star-shaped traditional Muggu on a 5×5 grid.",
    "Draw a star-shaped traditional Muggu on a 7×7 grid.",
    "Draw a symmetrical Telugu Sankranti Muggu.",
    "Create a traditional 9×9 Telugu Sankranti Muggu.",
    "Draw a custom 1-3-5-7-5-3-1 dot arrangement Chukkala Muggu.",
]


def main():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "generated_rangoli", "chukkala_16"))
    os.makedirs(out_dir, exist_ok=True)
    results = []
    thumbs = []
    geom_sigs = []

    for idx, prompt in enumerate(PROMPTS, 1):
        spec = parse_rangoli_constraints(prompt)
        code = build_rangoli_script_from_spec(spec)
        prefix = f"muggu_{idx:02d}_{spec['muggu_pattern']}"
        res = run_script_in_sandbox(
            code=code,
            timeout=25.0,
            save_png=True,
            png_output_dir=out_dir,
            png_prefix=prefix,
        )
        png_path = res.get("png_path")
        meta = {}
        for line in (res.get("stdout") or "").splitlines():
            if line.startswith("__MUGGU_META__:"):
                meta = json.loads(line.split("__MUGGU_META__:", 1)[1].strip())
                break
        val = validate_rangoli_image(png_path=png_path, design_spec=spec, code=code)
        has_paths = int(meta.get("path_count", 0)) > 0 and int(meta.get("unique_coord_count", 0)) >= 2
        ok = bool(res["success"] and val["valid"] and has_paths)
        sig = meta.get("geometry_signature", "NONE")
        geom_sigs.append(sig)
        status = "PASS" if ok else "FAIL"
        print(
            f"[{idx:02d}/16] {status} | pat={spec['muggu_pattern']:19s} | arr={spec['dot_arrangement']:15s} | "
            f"dots={meta.get('dot_count', 0):2d} | paths={meta.get('path_count', 0):3d} | "
            f"coords={meta.get('unique_coord_count', 0):4d} | sig={sig} | {os.path.basename(png_path or '')}"
        )
        if not ok:
            print(f"       ERR: {res.get('error') or res.get('stderr')} | {val.get('summary')}")
        results.append({
            "index": idx,
            "prompt": prompt,
            "muggu_pattern": spec["muggu_pattern"],
            "dot_arrangement": spec["dot_arrangement"],
            "dot_row_counts": spec["dot_row_counts"],
            "line_style": spec["line_style"],
            "continuous_loop": spec["continuous_loop"],
            "meta": meta,
            "png_path": png_path,
            "valid": ok,
        })
        if png_path and os.path.isfile(png_path):
            im = Image.open(png_path).convert("RGB").resize((360, 360), Image.Resampling.LANCZOS)
            thumbs.append((idx, f"{spec['muggu_pattern']} ({meta.get('dot_count', 0)}d)", im))

    unique_sigs = len(set(geom_sigs))
    print(f"\nUNIQUE GEOMETRY SIGNATURES: {unique_sigs}/{len(PROMPTS)}")

    # Pairwise pixel difference check between the 4 key user examples (idx 2, 3, 5, 9)
    key_indices = [2, 3, 5, 9]
    arrays = {}
    for k in key_indices:
        p = results[k - 1]["png_path"]
        if p and os.path.isfile(p):
            arrays[k] = np.asarray(Image.open(p).convert("RGB").resize((256, 256)), dtype=np.float32)
    print("KEY PAIRWISE MEAN PIXEL DIFFS (0=identical, >10=clearly distinct):")
    for i in range(len(key_indices)):
        for j in range(i + 1, len(key_indices)):
            a, b = key_indices[i], key_indices[j]
            diff = float(np.mean(np.abs(arrays[a] - arrays[b])))
            print(f"  Prompt #{a:02d} vs #{b:02d}: mean_abs_diff = {diff:.2f}")

    if thumbs:
        cols, rows = 4, 4
        cell_w, cell_h = 370, 396
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 18, 28))
        draw = ImageDraw.Draw(sheet)
        for idx, label, im in thumbs:
            r = (idx - 1) // cols
            c = (idx - 1) % cols
            x0, y0 = c * cell_w + 5, r * cell_h + 5
            sheet.paste(im, (x0, y0))
            draw.text((x0 + 8, y0 + 365), f"#{idx:02d} {label}", fill=(255, 220, 120))
        sheet_path = os.path.join(out_dir, "contact_sheet_chukkala_16.png")
        sheet.save(sheet_path)
        print(f"Saved contact sheet: {sheet_path}")

    report_path = os.path.join(out_dir, "report_chukkala_16.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    passed = sum(1 for r in results if r["valid"])
    print(f"SUMMARY: {passed}/{len(results)} passed visual & geometry validation.")


if __name__ == "__main__":
    main()
