import json
import re
from typing import List
from Agents.base_agent import BaseAgent
from execution.rangoli_generator import (
    is_rangoli_requirement,
    parse_rangoli_constraints,
)
from execution.visual_sandbox import is_visual_or_standalone_requirement
from schemas.state import ProjectState
from llm.client import generate

class PlanningAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="PlanningAgent",
            description="Decomposes tasks and creates a step-by-step implementation plan."
        )

    def run(self, state: ProjectState) -> ProjectState:
        self.log("Creating implementation plan and subtasks...")
        
        req_context = state.raw_requirement
        if state.structured_requirement:
            req_context += f"\nSummary: {state.structured_requirement.summary}"
            req_context += f"\nInputs: {state.structured_requirement.inputs}"
            req_context += f"\nOutputs: {state.structured_requirement.outputs}"
            req_context += f"\nConstraints: {state.structured_requirement.constraints}"
            req_context += f"\nEdge Cases: {state.structured_requirement.edge_cases}"
            
        visual_note = ""
        if is_rangoli_requirement(state.raw_requirement):
            rc = state.rangoli_design or parse_rangoli_constraints(state.raw_requirement)
            state.rangoli_design = rc
            rows, cols = rc["rows"], rc["cols"]
            category = rc["category"] or "dot_based_muggu"
            motif = rc.get("primary_motif") or category
            decor = ", ".join(rc.get("decorations") or []) or "traditional border accents"
            color_note = (
                "distinct multicolor palette for every petal"
                if rc.get("distinct_petal_colors")
                else (", ".join(rc.get("color_names") or []) or "vibrant traditional colors")
            )
            motif_plans = {
                "chukkala_muggu": (
                    f"compute exact centered dot coordinates for {rc.get('dot_arrangement')} arrangement "
                    f"(row counts={rc.get('dot_row_counts')}), generate authentic '{rc.get('muggu_pattern')}' "
                    f"connecting paths using {rc.get('line_style')} geometry "
                    f"({'continuous closed kambi loops' if rc.get('continuous_loop') else 'symmetrical dot-anchored lines/curves'}), "
                    "overlay crisp pulli reference dots, and validate path connectivity and non-blank PNG output"
                ),
                "peacock": f"compose an ornate peacock body, crested neck/head, beak, eye, and detailed fanned tail feathers with ocelli eye-spots, framed by a floral mandala base and {decor}",
                "butterfly": f"draw symmetrical layered forewings and hindwings with {color_note}, wing veins, jewel spots, segmented body, curled antennae, and {decor}",
                "heart": f"construct a smooth parametric heart frame with concentric inner heart layers, beaded scalloped border along the heart contour, interior floral rosettes, and {decor}",
                "diwali": f"layer an outer marigold garland, concentric flower/lotus petals, {rc.get('diya_count', 8)} glowing terracotta diyas with multi-layered flames and radial glow halos, and sparkling stars",
                "lotus": f"draw an outer scalloped bead rim, green outer sepals, and {rc.get('layers', 3)} concentric rings of {rc.get('petal_count', 12)} pointed symmetrical lotus petals with shaded veins and glowing core",
                "flower": f"layer {rc.get('layers', 3)} concentric rings of {rc.get('petal_count', 8)} smooth petals using {color_note}, outer leaves, beaded border, and radiant center core",
                "dot_grid_muggu": f"create the exact centered {rows}x{cols} pulli dot grid, draw symmetrical outer scalloped border and corner accents, weave diagonal/orthogonal connectors and cell diamonds",
                "sikku_kolam": f"place the pulli dot lattice ({rows}x{cols} or diamond layout), draw smooth interlaced kambi/sikku figure-eight loops weaving around dots with crossover depth strokes",
                "geometric": f"draw an outer enclosing ring with radial tick marks, construct nested rotated polygons and star polygons matching {rc.get('symmetry_label') or 'rotational symmetry'}, fill radial facets and vertex jewels",
                "spiral": f"draw {rc.get('symmetry_folds') or 8} symmetrical radiating logarithmic spirals layered with nested floral mandala petals and decorative border",
                "mandala": f"compose {rc.get('layers', 3)} concentric radial mandala rings combining spirals, petals, and {decor}",
            }
            plan_desc = motif_plans.get(motif, motif_plans["flower"])
            visual_note = (
                f"\nNote: This is an AI-based Rangoli visual drawing task "
                f"(motif: `{motif}`, category: `{category}`, shape: `{rc.get('shape', 'circle')}`). "
                f"Plan 4-6 concise steps to {plan_desc}, and render with Matplotlib `plt.show()` "
                "(never print ASCII dots in the terminal)."
            )
        elif is_visual_or_standalone_requirement(state.raw_requirement):
            visual_note = (
                "\nNote: This is a standalone/visual browser task. Keep the plan simple (3-5 steps): "
                "implement the logic and print the output via `print(...)` (or `<svg>...</svg>` / `turtle.done()` / `plt.show()` for anything visual/graphical/simulated) "
                "inside `if __name__ == '__main__':`. Do NOT plan complex `(None, False)` validation tuples."
            )

        prompt = f"""Based on the following software requirements, generate a concise, ordered list of development steps to implement the solution cleanly and handle all edge cases:

Requirements:
{req_context}{visual_note}

Output format: Return ONLY a numbered list of concrete steps (e.g. 1. Define signature..., 2. Handle base cases...).
"""
        response = generate(
            prompt=prompt,
            system_prompt="You are a Lead Software Architect specializing in clean code and algorithmic planning."
        )
        
        steps = [line.strip() for line in response.split("\n") if line.strip() and re.match(r"^\d+[\.\)]", line.strip())]
        if not steps:
            steps = [s.strip() for s in response.split("\n") if s.strip()]
            
        state.plan = steps
        state.action_history.append(self.name)
        state.step_count += 1
        self.log(f"Generated plan with {len(steps)} steps.")
        return state
