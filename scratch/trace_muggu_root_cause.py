import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from execution.rangoli_generator import parse_rangoli_constraints, is_rangoli_requirement

prompts = [
    "Draw a 5×5 dot-grid Chukkala Muggu.",
    "Generate a 7×7 traditional Telugu Muggu.",
    "Create a 9×9 diamond-shaped dot-grid Muggu.",
    "Draw a 5-4-3-2-1 dot arrangement Muggu.",
    "Generate a continuous-loop Sikku Kolam.",
    "Draw a 5×5 Chukkala Muggu using straight connecting lines.",
    "Generate a 7×7 Chukkala Muggu with curved interlocking loops.",
    "Create a 5-4-3-2-1 diamond-shaped traditional Muggu.",
    "Generate a 9×9 continuous-loop Sikku Kolam.",
    "Draw a symmetrical Telugu Sankranti Muggu.",
    "Generate a floral Chukkala Muggu using 9×9 dots.",
    "Draw a traditional 7×7 Chukkala Muggu.",
    "Draw a star-shaped traditional Muggu on a 7×7 grid.",
    "Create a 7-6-5-4-3-2-1 diamond dot Muggu.",
    "Draw a 3×3 Chukkala Muggu with straight lines.",
]

for i, p in enumerate(prompts, 1):
    s = parse_rangoli_constraints(p)
    print(
        f"{i:02d}. motif={s['primary_motif']:14s} | pat={str(s['muggu_pattern']):20s} | "
        f"arr={str(s['dot_arrangement']):10s} | rows={str(s['dot_row_counts']):28s} | "
        f"dyn={str(s['uses_dynamic_engine']):5s} | {p}"
    )
