---
venue: IROS
year: 2024
repo: ir-lab__SiSCo
url: https://github.com/ir-lab/SiSCo
commit: 1975b78
paper: "SiSCo: Signal Synthesis for Effective Human-Robot Communication Via Large Language Models"
languages: Python
ros: ROS 1 Noetic (rospy imported; robot experiment only)
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/sisco_demo.py
base_image: ros:noetic-ros-base (+ Ollama binary from ollama/ollama:0.13.5)
gpu_required: optional
data: "none (prompts from the paper's Table I); downloaded LLM weights qwen2.5-coder:7b, 4.7 GB"
demo: "The six teaming problems of Table I through the unchanged SiSCo pipeline (TaskMaster, ObjectVSS, InstructionVSS, NLSS prompts; SiSCo_Vis.display_signal rasterisation) with a local Ollama model standing in for GPT-4-Turbo; writes SVGs, icons and composited signals"
run_command: "docker build -t osrr/ir-lab__sisco:demo . && docker run --rm --gpus all --cpus=3 --user $(id -u):$(id -g) -v $PWD/models:/models -v $PWD/out:/out -e DEMO_OUT=/out osrr/ir-lab__sisco:demo"
result: partial
result_detail: "RTX 3090, qwen2.5-coder:7b instead of GPT-4-Turbo (paid API): RESULT PASS, 6/6 Table I problems synthesised and rasterised end to end in 2 GPU runs (byte-identical LLM answers) and 1/1 on CPU; goal and orientation copied correctly in 6/6, start side consistent with the instruction in 5/6 (R: 'insert from right' drawn from the upper left), start-goal distance 238-604 px vs the prompt's 200 limit in 6/6; icons recognisable for cuboid/cylinder/robot/house only. The paper's results are a user study (Tables II-III) and were not reproducible"
fixes: "OpenAI API replaced by a local Ollama server (model copied to the name gpt-4-1106-preview, OPENAI_BASE_URL); PySimpleGUI 4.60.5 removed from PyPI -> FreeSimpleGUI aliased in sys.modules; snapshots.ros.org apt source (403) dropped; Python 3.8 pins (openai 1.30.5, httpx 0.27.2, vertexai 1.49.0, cairosvg 2.7.1, numpy 1.24.4, opencv-python-headless); OpenCV window calls replaced by frame recorders for headless display_signal"
image_size: 6.5 GB
build_minutes: 3
work_minutes: 45
date: "2026-12-20"
---

## Summary

SiSCo turns a robot's "I am stuck" task into visual signals with an LLM: a TaskMaster prompt writes
prompts for ObjectVSS (an SVG icon of the object), InstructionVSS (an SVG trajectory, start/goal
positions and an orientation) and NLSS (four natural-language bullet points); the SVGs are rasterised
and composited for a projector or monitor. The paper uses GPT-4-Turbo (paid OpenAI API) and evaluates
SiSCo in a user study with a UR5 robot, a projector and human participants.

The replication runs the unchanged SiSCo code (`SiSCo_Vis.synthesize_signals`, `SiSCo_Vis.display_signal`,
`context/core.py` prompts) on the six problems of the paper's Table I, with a free local model
(qwen2.5-coder:7b in Ollama) answering the OpenAI client calls. All six problems produced valid SVGs and
parseable positions, and the upstream rasteriser composed every signal (`[demo] RESULT: PASS`, 2 GPU runs,
1 CPU run). The result is **partial**: the LLM is a stand-in for GPT-4-Turbo, and the paper's numbers are
human-study metrics (task success, completion time, NASA-TLX) that need participants and the robot.

## Repository

- `context/core.py` prompt builders; `llm_utils.py` OpenAI client (`4.0-turbo` -> `gpt-4-1106-preview`,
  `llm_utils.py:56-63`) with a pickle answer cache; unused Vertex AI Gemini path (imports `vertexai`).
- `sisco_vis.py`: PySimpleGUI form + OpenCV window showing one synthesised signal.
- `human_robot_teaming_exp.py`, `robot/`, `mixed_reality/`: the user-study experiment (UR5 through
  `irl_robots`, projector calibration, camera topic). Hardware only; not containerised.
- README: Ubuntu 20.04, Python 3.8.10, ROS Noetic, `install.sh` (pip + PyKDL from source, only for the robot).
- No Dockerfile, no tests, no bundled outputs.

## Steps

1. Paper: arXiv 2409.13927. Results are Table II (OM1 task success
   NLS 82.4 / VSM 94.3 / VSIntPro 97.1 %, OM2 times, OM3 object recognition 90.1 %) and Table III
   (NASA-TLX, SUS, rankings), all from participants. Table I lists the six test problems
   (structure, object, colour, goal, orientation, instruction), and Sec. III-D says GPT-4-Turbo was chosen
   after a qualitative comparison (Fig. 7). No table measures the generator alone.
2. Triage: no training, no weights; the only blocker is the paid OpenAI API. Per the rules a free local
   model may stand in, so the result is partial at best.
3. **Pass criterion (written before the first run):** for each of the six Table I problems, the TaskMaster
   answer is parsed into ObjectVSS/InstructionVSS prompts, the object SVG rasterises to the 180x180 icon,
   the instruction SVG rasterises and its `<start_position>`, `<goal_position>`, `<orientation>` parse with
   upstream `get_start_goal_orientation`, and upstream `display_signal` composes the frames without an
   exception. PASS only if 6/6. Goal error vs Table I, start-side consistency, start-goal distance and
   NLSS bullet count are reported as information.
4. `Dockerfile`: `ros:noetic-ros-base` (Ubuntu 20.04, Python 3.8.10, rospy, as the README asks).
   First build failed:
   `E: Failed to fetch http://snapshots.ros.org/noetic/final/ubuntu/dists/focal/InRelease 403 Forbidden`.
   No ROS apt package is needed, so the ROS source list is removed before `apt-get update`.
   `PySimpleGUI==4.60.5` (requirements.txt) is no longer on PyPI (only 5.x/6.x, licence-key versions);
   `FreeSimpleGUI==5.1.1` (the LGPL fork of 4.60) is installed and the demo aliases it in `sys.modules`
   (`sisco_vis.py` imports PySimpleGUI at module level). openai 1.49+ needs Python 3.10, so openai 1.30.5
   with httpx 0.27.2; vertexai 1.49.0 (imported at the top of `llm_utils.py`); cairosvg 2.7.1;
   numpy 1.24.4; opencv-python-headless 4.9.0.80 (no window is opened). `pynput` and PyKDL (robot only)
   are not installed. Ollama 0.13.5 binary and libraries are copied from the official image. Build with
   `MAKEFLAGS=-j3` (nothing is compiled); runs use `--cpus=3`. Non-root `USER sisco`, tested with
   `--user $(id -u):$(id -g)`.
5. `docker/run_demo.sh`: starts `ollama serve`, pulls `DEMO_MODEL` (default `qwen2.5-coder:7b`), `ollama cp`
   it to `gpt-4-1106-preview` (the name SiSCo asks for) and sets `OPENAI_BASE_URL=http://127.0.0.1:11434/v1`
   with a dummy key, so `llm_utils.LLM_UTILS` runs unchanged.
6. `docker/sisco_demo.py`: for each Table I problem calls `SiSCo_Vis.synthesize_signals(..., nli_=True)`,
   then `SiSCo_Vis.display_signal` with `cv2.imshow/waitKey/destroyAllWindows` replaced by recorders
   (`waitKey` returns `q` after the 13-frame fade-in). It also wraps `animated_image` to keep the three
   layers and writes their sum. Outputs (LLM answers, icons, last frame, composite, `summary.json`) go to
   `DEMO_OUT` or a tempfile directory.
7. Run 1 (GPU, includes the 4.7 GB pull, 8.4 min total): PASS 6/6. Ollama: `offloaded 29/29 layers to GPU`,
   RTX 3090. Run 2 (GPU, cached weights, 84 s): PASS 6/6, all 18 LLM answers byte-identical to run 1
   (temperature 0). CPU-only run of problem S (`NVIDIA_VISIBLE_DEVICES=void`, 3.4 min): PASS 1/1;
   instruction and NLSS answers identical to the GPU run, object SVG differs.
8. Checked the animation: I first assumed stages 2-3 never appear because the three alphas rise
   together; a direct test of `utils.animated_image` showed they appear together in the 13th frame
   (alpha 0.96), because the function bumps its local alpha1/alpha2 before testing the next stage.
   The last recorded frame and the summed layers have the same 17 088 lit pixels (problem S).

## Result

From the run logs (run 1; the same numbers in run 2):

```
[demo] SiSCo model name sent to the server: gpt-4-1106-preview
[demo] {"structure": "S", "object": "Red Cuboid", ..., "nlss_bullets": 4, "object_icon_shape": [180, 180, 3], "start": [496, 500], "goal": [496, 262], "orientation_deg": 90, "goal_error_px": 0.0, "frames": 13, "ok": true}
[demo] {"structure": "Z", "object": "Red Rocket", ..., "start": [0, 480], "goal": [452, 306], "orientation_deg": 45, ...  "ok": true}
[demo] {"structure": "U", "object": "Red Wall-E Robot", ..., "start": [0, 250], "goal": [396, 336], "orientation_deg": 0, ... "ok": true}
[demo] {"structure": "O", "object": "Green Cylinder", ..., "start": [498, 470], "goal": [598, 170], "orientation_deg": 0, ... "ok": true}
[demo] {"structure": "R", "object": "Green Mobile", ..., "start": [400, 100], "goal": [612, 414], "orientation_deg": -45, ... "ok": true}
[demo] {"structure": "K", "object": "Green House", ..., "start": [0, 496], "goal": [496, 152], "orientation_deg": 45, ... "ok": true}
[demo] RESULT: PASS (6/6 problems synthesised and rasterised end to end, need 6; mean |goal - Table I goal| = 0.0 px over 6)
```

| Problem (Table I) | Instruction | Orientation asked -> drawn | Start -> goal | Start side OK | Distance (prompt: within 200) | Icon (my reading) |
| --- | --- | --- | --- | --- | --- | --- |
| S red cuboid | from bottom | 90 deg -> 90 | [496,500] -> [496,262] | yes | 238 | red square, fits |
| Z red rocket | from bottom | 45 -> 45 | [0,480] -> [452,306] | yes | 484 | red rectangle + triangle outline, not a rocket |
| U red Wall-E | from left | same -> 0 | [0,250] -> [396,336] | yes | 405 | red humanoid with face |
| O green cylinder | from bottom | no change -> 0 | [498,470] -> [598,170] | yes | 316 | green stacked ellipses, fits |
| R green mobile | insert from right | -pi/4 -> -45 | [400,100] -> [612,414] | **no** (from upper left) | 379 | green figure, not a phone |
| K green house | slide up from bottom | 45 degrees -> 45 | [0,496] -> [496,152] | yes | 604 | green house outline |

Goal errors are 0 px because InstructionVSS copies the goal given in its prompt, so they show parsing,
not skill. NLSS answers have 4 bullets in 6/6. The paper gives no generator-only metric to compare
with; its Table II/III numbers come from participants and were not measured.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ir-lab__SiSCo.git
cd ir-lab__SiSCo
docker build -t osrr/ir-lab__sisco:demo .
mkdir -p models out
docker run --rm --gpus all --cpus=3 --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models" -v "$PWD/out:/out" -e DEMO_OUT=/out osrr/ir-lab__sisco:demo
# CPU only (about 3 min per problem on 3 cores): replace --gpus all by -e NVIDIA_VISIBLE_DEVICES=void
# one problem: -e DEMO_PROBLEMS=S    other model: -e DEMO_MODEL=qwen2.5-coder:14b
```

The first run downloads the model (4.7 GB) into `models/`. Results: `out/summary.json`,
`out/<problem>_signal.png`, `_object.png`, `_last_frame.png` and the raw LLM answers.

## Limitations / notes

- GPT-4-Turbo (`gpt-4-1106-preview`) is a paid API and was not used. qwen2.5-coder:7b is a stand-in;
  the icons for "rocket" and "mobile" are not recognisable, and R's trajectory ignores "from right".
  Would GPT-4-Turbo do better, as Fig. 7 suggests? Not tested. A larger local model can be selected with
  `DEMO_MODEL`; only the 7B model was run.
- The user study (Tables II, III), the robot experiment (`human_robot_teaming_exp.py`, UR5 + projector +
  camera) and the questionnaire were not reproduced; they need hardware and participants.
- The InstructionVSS prompt asks for start and goal "within 200 units of each other"; the local model
  violated it in 6/6. `display_signal` pastes the 180x180 icons into the 1600x800 canvas without bounds
  checks, so a start or goal near the canvas edge would raise an exception; it did not happen here.
- Upstream animation: the start icon fades in over 12 frames and the trajectory and goal icon appear
  together in the last frame (`utils.py` `animated_image`), not in three fading stages.
- `requirements.txt` pins `PySimpleGUI==4.60.5`, which can no longer be installed from PyPI; it also lists
  `vertexai` and `openai` unpinned, and `utils.get_nl_instructions` writes to a fixed `/tmp` path (unused here).
- Seeds: temperature 0 gave byte-identical answers between the two GPU runs; CPU changed one object SVG.

## Reviewer note (2026-12-20)
- **Checks:**
  - The run logs of the two GPU runs print `[demo] RESULT: PASS (6/6 ...)`; the CPU run log prints PASS for 1/1.
  - llm_utils.py:59 maps "4.0-turbo" to gpt-4-1106-preview.
  - requirements.txt:15 pins PySimpleGUI==4.60.5, which PyPI no longer serves.
- **Partial is right:**
  - A free local 7B LLM stands in for the paid GPT-4-Turbo.
  - The pass check is only that the pipeline runs end to end. The 0 px goal error is trivial, because the goal is copied from the prompt.
  - The paper's results (user study, Tables II-III) were not reproducible, and no paper number was compared.
