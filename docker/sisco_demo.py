#!/usr/bin/env python3
"""Headless SiSCo demo: the six teaming problems of the paper's Table I through the
unchanged SiSCo pipeline (sisco_vis.SiSCo_Vis.synthesize_signals -> TaskMaster prompt,
ObjectVSS, InstVSS and NLSS LLM calls; sisco_vis.SiSCo_Vis.display_signal rasterisation).

The LLM is whatever OpenAI-compatible server OPENAI_BASE_URL points to (run_demo.sh starts
a local Ollama server; the paper used GPT-4-Turbo through the paid OpenAI API).
The OpenCV window calls are replaced by recorders so the upstream display code runs
without a display; frames and SVGs are written to DEMO_OUT (default: a new tempfile dir).

Per problem the demo checks: the TaskMaster answer has [ObjectVSS] and [InstructionVSS]
blocks, the object SVG rasterises to the 180x180 icon, the instruction SVG rasterises and
its <start_position>/<goal_position>/<orientation> parse, and display_signal composes
the frames without an exception. RESULT: PASS when all problems complete (DEMO_MIN_OK).
"""
import json
import os
import re
import sys
import tempfile
import time
import traceback

import cv2
import FreeSimpleGUI
import numpy as np

# PySimpleGUI 4.60.5 (pinned upstream) is no longer on PyPI; FreeSimpleGUI is its LGPL fork.
sys.modules.setdefault("PySimpleGUI", FreeSimpleGUI)

REPO = os.environ.get("SISCO_ROOT", "/opt/sisco")
sys.path.insert(0, REPO)

import sisco_vis  # noqa: E402  (upstream module, needs the path set above)
import utils as sisco_utils  # noqa: E402

# Table I of the paper: structure, object description, colour, goal position, orientation, instruction.
TABLE_I = [
    ("S", "Cuboid", "Red", [496, 262], "90 deg", "from bottom"),
    ("Z", "Rocket", "Red", [452, 306], "45", "from bottom"),
    ("U", "Wall-E Robot", "Red", [396, 336], "same", "from left"),
    ("O", "Cylinder", "Green", [598, 170], "no change", "from bottom"),
    ("R", "Mobile", "Green", [612, 414], "-pi/4", "insert from right"),
    ("K", "House", "Green", [496, 152], "45 degrees", "slide up from bottom"),
]


class FrameRecorder:
    """Stands in for cv2.imshow / cv2.waitKey / cv2.destroyAllWindows."""

    def __init__(self, frames_per_run):
        self.frames = []
        self.layers = None
        self.frames_per_run = frames_per_run

    def imshow(self, _name, image):
        self.frames.append(np.copy(image))

    def wait_key(self, _delay=0):
        # 'q' after one full fade-in (13 frames with delta 0.08) ends display_signal.
        return ord("q") if len(self.frames) >= self.frames_per_run else -1

    @staticmethod
    def destroy_all_windows():
        return None


def main():
    out_dir = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="sisco_demo_")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(out_dir)  # svg_to_cv writes its scratch '.output.png' to the working directory
    temperature = float(os.environ.get("DEMO_TEMPERATURE", "0.0"))
    only = os.environ.get("DEMO_PROBLEMS", "")
    problems = [p for p in TABLE_I if not only or p[0] in only.split(",")]
    min_ok = int(os.environ.get("DEMO_MIN_OK", str(len(problems))))
    print(f"[demo] {len(problems)} Table I problems, temperature={temperature}, outputs in {out_dir}")

    recorder = FrameRecorder(frames_per_run=13)
    cv2.imshow = recorder.imshow
    cv2.waitKey = recorder.wait_key
    cv2.destroyAllWindows = recorder.destroy_all_windows
    original_animated = sisco_vis.animated_image

    def recording_animated(visual_signals, *args, **kwargs):
        recorder.layers = [np.copy(v) for v in visual_signals]
        return original_animated(visual_signals, *args, **kwargs)

    sisco_vis.animated_image = recording_animated
    vis = sisco_vis.SiSCo_Vis(model=os.environ.get("SISCO_MODEL_KEY", "4.0-turbo"))
    print(f"[demo] SiSCo model name sent to the server: {vis.llms.model}")

    summary = []
    for struct, desc, color, goal, ori, inst in problems:
        rec = {"structure": struct, "object": f"{color} {desc}", "goal_table_I": goal,
               "orientation_table_I": ori, "instruction": inst}
        tag = f"{struct}_{desc.replace(' ', '_')}"
        props = {"structure": struct, "object_description": desc, "object_color": color,
                 "orientation": ori, "instruction": inst, "goal_position": goal}
        t0 = time.time()
        try:
            obj_rsp, inst_rsp, nlis_rsp = vis.synthesize_signals(props, temperature=temperature, nli_=True)
            rec["llm_seconds"] = round(time.time() - t0, 1)
            for name, text in (("object", obj_rsp), ("instruction", inst_rsp), ("nlss", nlis_rsp)):
                with open(os.path.join(out_dir, f"{tag}_{name}.txt"), "w", encoding="utf-8") as fh:
                    fh.write(text or "")
            rec["nlss_bullets"] = len(re.findall(r"^\s*[*\-\u2022]\s+", nlis_rsp or "", re.M))
            obj_svgs = sisco_utils.get_svg_files(obj_rsp)
            inst_svgs = sisco_utils.get_svg_files(inst_rsp)
            rec["object_svg"] = bool(obj_svgs)
            rec["instruction_svg"] = bool(inst_svgs)
            if not obj_svgs or not inst_svgs:
                raise ValueError("no <svg>...</svg> block in an LLM answer")
            icon = sisco_utils.svg_to_cv(obj_svgs[0], show=False)
            if icon is None:
                raise ValueError("object SVG could not be rasterised")
            rec["object_icon_shape"] = list(icon.shape)
            cv2.imwrite(os.path.join(out_dir, f"{tag}_object.png"), icon)
            (sx, sy), (gx, gy), angle = sisco_utils.get_start_goal_orientation(inst_rsp)
            rec.update(start=[sx, sy], goal=[gx, gy], orientation_deg=angle,
                       goal_error_px=round(float(np.hypot(gx - goal[0], gy - goal[1])), 1))
            recorder.frames, recorder.layers = [], None
            vis.display_signal(obj_rsp, inst_rsp)  # upstream rasterisation and animation
            rec["frames"] = len(recorder.frames)
            if not recorder.frames or recorder.layers is None:
                raise RuntimeError("display_signal produced no frame")
            cv2.imwrite(os.path.join(out_dir, f"{tag}_last_frame.png"), recorder.frames[-1])
            _, start_icon, trajectory, goal_icon = recorder.layers
            full = cv2.add(cv2.add(start_icon, trajectory), goal_icon)
            cv2.imwrite(os.path.join(out_dir, f"{tag}_signal.png"), full)
            rec["ok"] = True
        except Exception as exc:  # report the failing stage and continue with the next problem
            rec["ok"] = False
            rec["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc(limit=2)
        summary.append(rec)
        print("[demo] " + json.dumps(rec))

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    n_ok = sum(r["ok"] for r in summary)
    errs = [r["goal_error_px"] for r in summary if "goal_error_px" in r]
    mean_err = f"{np.mean(errs):.1f}" if errs else "-"
    verdict = "PASS" if n_ok >= min_ok else "FAIL"
    print(f"[demo] RESULT: {verdict} ({n_ok}/{len(summary)} problems synthesised and rasterised end to end, "
          f"need {min_ok}; mean |goal - Table I goal| = {mean_err} px over {len(errs)})")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
