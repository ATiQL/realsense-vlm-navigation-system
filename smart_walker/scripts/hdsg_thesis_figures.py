"""Draws the Chapter 5 figures and the Appendix A figures from the recorded laboratory runs.

Every value drawn on a figure is read from the run archives: the sector readings and states from
the Full Fact Packet of the event, the strip geometry from the configuration recorded in that
packet, the detected objects from the same packet, and the message from the release recorded for
the event. Nothing is typed in by hand except the choice of event and the wording of the panel
headings, so a figure cannot disagree with the archive it illustrates.

The laboratory plans reuse the room geometry and the placements in Eval/draw_test_setup.py. The
operator notes and expected outcomes printed on the set-up pictures used during the session are
left out, because they were instructions for the person pushing the walker, not results.

USAGE

    python hdsg_thesis_figures.py "<path to thesis/DTR Thesis/Eval>"

Writes PNG files to <Eval>/figures/chapter5 and <Eval>/figures/appendix_a.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

STATUS_COLOUR = {
    "CLEAR": "#2e7d32",
    "CONSTRAINED": "#d98c00",
    "BLOCKED": "#c0392b",
    "UNKNOWN": "#7f8c8d",
}
DISPLAYED = ("authoritative_release", "authoritative_interim_release")
SECTOR_ORDER = ("left", "centre", "right")
DPI = 200


# ── Run archive ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Run:
    """One recorded run: its records in archive order and the folder holding its images."""

    name: str
    folder: Path
    image_dir: Path
    records: list[dict] = field(default_factory=list)

    def packet_index(self, event_id: str) -> int:
        for i, r in enumerate(self.records):
            if r["record_type"] == "full_fact_packet" \
                    and r["record"]["identity"]["event_id"] == event_id:
                return i
        raise KeyError(f"{self.name} has no Full Fact Packet for {event_id}")

    def packet(self, event_id: str) -> dict:
        return self.records[self.packet_index(event_id)]["record"]

    def events(self) -> list[str]:
        return [r["record"]["identity"]["event_id"] for r in self.records
                if r["record_type"] == "full_fact_packet"]

    def message(self, event_id: str) -> tuple[str, str]:
        """Returns the message for an event and how it reached the screen.

        The event's own final release is preferred, then its interim release. An event with
        neither left the previous message on screen (an explanation held while the decision was
        unchanged), so the last displayed release recorded before the next Full Fact Packet is
        returned instead and labelled as held.
        """
        own = [r for r in self.records if r["record_type"] in DISPLAYED
               and r["record"]["identity"]["event_id"] == event_id]
        finals = [r for r in own if r["record_type"] == "authoritative_release"]
        if finals:
            return finals[-1]["record"]["content"]["caption_text"], "released"
        if own:
            return own[-1]["record"]["content"]["caption_text"], "interim"
        start = self.packet_index(event_id)
        end = next((i for i in range(start + 1, len(self.records))
                    if self.records[i]["record_type"] == "full_fact_packet"), len(self.records))
        shown = [r for r in self.records[:end] if r["record_type"] in DISPLAYED]
        if not shown:
            return "", "none"
        return shown[-1]["record"]["content"]["caption_text"], "held"

    def colour_path(self, observation_id: str) -> Path:
        return self.image_dir / f"{observation_id}.color.png"

    def depth_path(self, observation_id: str) -> Path:
        return self.image_dir / f"{observation_id}.depth_mm.png"


def load_run(run_folder: Path) -> Run:
    archives = sorted(run_folder.glob("*.jsonl"))
    if len(archives) != 1:
        raise RuntimeError(f"{run_folder} should hold one archive, found {len(archives)}")
    records = [json.loads(line) for line in archives[0].open(encoding="utf-8") if line.strip()]
    header = next(r["record"] for r in records if r["record_type"] == "run_header")
    return Run(run_folder.name, run_folder, run_folder / header["recording_dir"], records)


def find_runs(eval_dir: Path) -> dict[str, Run]:
    runs = {}
    for folder in sorted((eval_dir / "tests").glob("*/*")):
        if folder.is_dir() and list(folder.glob("*.jsonl")):
            runs[folder.name] = load_run(folder)
    return runs


# ── Camera frame with the recorded readings ─────────────────────────────────────────────────

def bgr_to_rgb(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def anonymise(image, objects: list[dict]):
    """Blurs the head region of every detected person.

    The evaluation involves no human participants, so a person who walked through a scene for a
    test is not identifiable in a figure. The upper quarter of each person box, widened slightly,
    is replaced by a heavy blur. A person the detector missed is not blurred, so every figure is
    also checked by eye before use.
    """
    out = image.copy()
    height, width = out.shape[:2]
    for item in objects:
        box = item.get("bbox_xyxy")
        if item.get("canonical_label") != "person" or not box:
            continue
        x0, y0, x1, y1 = box
        pad = 0.1 * (x1 - x0)
        left, right = max(int(x0 - pad), 0), min(int(x1 + pad), width)
        top, bottom = max(int(y0 - pad), 0), min(int(y0 + 0.28 * (y1 - y0)), height)
        if right > left and bottom > top:
            region = out[top:bottom, left:right]
            small = cv2.resize(region, (max(1, (right - left) // 12), max(1, (bottom - top) // 12)))
            out[top:bottom, left:right] = cv2.resize(small, (right - left, bottom - top),
                                                     interpolation=cv2.INTER_NEAREST)
    return out


def draw_frame(ax, run: Run, event_id: str, objects: bool = True) -> dict:
    """Draws the colour frame of an event with the three sector strips and detected objects."""
    packet = run.packet(event_id)
    observation_id = packet["identity"]["observation_id"]
    image = anonymise(bgr_to_rgb(run.colour_path(observation_id)), packet["objects"])
    height, width = image.shape[:2]
    ax.imshow(image)

    geometry = packet["configuration"]["sector_geometry"]
    top = geometry["top_fraction"] * height
    bottom = geometry["bottom_fraction"] * height
    edges = [0.0, geometry["left_max_fraction"] * width, geometry["right_min_fraction"] * width,
             float(width)]
    valid = packet["observation"]["measurement_state"] == "VALID"

    for i, name in enumerate(SECTOR_ORDER):
        sector = packet["sectors"][name]
        status = sector.get("status") if valid and sector.get("valid") else "UNKNOWN"
        colour = STATUS_COLOUR.get(status, STATUS_COLOUR["UNKNOWN"])
        left, right = edges[i] + 3, edges[i + 1] - 3
        ax.add_patch(Rectangle((left, top), right - left, bottom - top, facecolor=colour,
                               alpha=0.18, edgecolor="none"))
        ax.add_patch(Rectangle((left, top), right - left, bottom - top, facecolor="none",
                               edgecolor=colour, linewidth=2.2))
        if valid and sector.get("valid") and sector.get("clearance_m") is not None:
            label = f"{name.upper()}\n{sector['clearance_m']:.2f} m\n{status}"
        else:
            label = f"{name.upper()}\nnot measured"
        ax.text((left + right) / 2, bottom - 8, label, ha="center", va="bottom", fontsize=7.5,
                color="white", fontweight="bold", linespacing=1.15,
                bbox=dict(facecolor=colour, edgecolor="none", alpha=0.9,
                          boxstyle="round,pad=0.25"))

    if objects:
        for item in packet["objects"]:
            box = item.get("bbox_xyxy")
            if not box:
                continue
            x0, y0, x1, y1 = box
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none",
                                   edgecolor="#00b4d8", linewidth=1.4))
            distance = item.get("distance_m")
            text = item["canonical_label"] + (f" {distance:.2f} m" if distance is not None else "")
            ax.text(x0 + 2, max(y0 - 3, 9), text, fontsize=6.5, color="white", va="bottom",
                    bbox=dict(facecolor="#0077b6", edgecolor="none", alpha=0.85,
                              boxstyle="square,pad=0.15"))

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    return packet


def decision_text(packet: dict) -> str:
    d = packet["deterministic"]
    sector = d["selected_sector"]
    return f"{d['motion_decision']}" + ("" if sector in (None, "NONE") else f", {sector}")


def draw_text(ax, lines: list[tuple[str, str]], width: int = 64) -> None:
    """Writes labelled lines below a frame, each wrapped to the panel width."""
    ax.axis("off")
    points = 0.0
    for label, body in lines:
        at = offset_copy(ax.transAxes, fig=ax.figure, y=-points, units="points")
        ax.text(0.0, 1.0, label, fontsize=7.5, fontweight="bold", va="top", color="#1b3045",
                transform=at)
        points += 10.5
        for line in textwrap.wrap(body, width=width) or [""]:
            at = offset_copy(ax.transAxes, fig=ax.figure, y=-points, units="points")
            ax.text(0.03, 1.0, line, fontsize=7.5, va="top", color="#1b3045", transform=at)
            points += 10.5
        points += 4.0


def frame_panel(fig, spec_top, spec_bottom, run: Run, event_id: str,
                heading: Optional[str] = None, messages: Optional[list[tuple[str, str]]] = None,
                objects: bool = True) -> None:
    ax = fig.add_subplot(spec_top)
    packet = draw_frame(ax, run, event_id, objects=objects)
    observation_id = packet["identity"]["observation_id"]
    ax.set_title(heading or f"{run.name}, {observation_id}", fontsize=8.5, color="#1b3045")
    if messages is None:
        text, how = run.message(event_id)
        label = {"released": "Message:", "interim": "Message (interim):",
                 "held": "Message on screen (held):", "none": "Message:"}[how]
        messages = [(label, text)]
    lines = [("Decision:", decision_text(packet))]
    opening = packet.get("opening") or {}
    if opening.get("applicable") and opening.get("too_narrow"):
        lines.append(("Opening ahead:", f"{opening['width_m']:.2f} m, narrower than the "
                      f"{opening['min_width_m']:.2f} m minimum, so the centre counts as blocked"))
    draw_text(fig.add_subplot(spec_bottom), lines + messages)


# ── Laboratory plans ─────────────────────────────────────────────────────────────────────────

def load_setup_module(eval_dir: Path):
    spec = importlib.util.spec_from_file_location("draw_test_setup",
                                                  eval_dir / "draw_test_setup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw_room(ax, setup) -> None:
    def rect(box, face, label=None, fs=7, colour="#1b3045", edge="none", lw=0):
        left, top, right, bottom = box
        ax.add_patch(Rectangle((left, top), right - left, bottom - top, facecolor=face,
                               edgecolor=edge, linewidth=lw))
        if label:
            ax.text((left + right) / 2, (top + bottom) / 2, label, ha="center", va="center",
                    fontsize=fs, color=colour)

    rect(setup.ROOM, "#f4f7fa", edge="#1b3045", lw=2)
    for i, row in enumerate(setup.ROWS, start=1):
        rect(row, "#cddae5", label=f"Desk row {i}", fs=7.5)
    for x in setup.CHAIRS_X:
        for y in setup.CHAIRS_Y:
            rect((x, y, x + 28, y + 47), "#8599ad")
    rect(setup.CLOSED_END, "#1b3045")
    ax.text(810, 560, "Closed end", ha="center", fontsize=6.5, color="#1b3045")
    rect(setup.CRATES, "#f6d3b3", label="Crates", colour="#a0431b", fs=6.5)
    ax.text(810, 222, "Whiteboard wall", ha="center", fontsize=7, color="#1b3045")
    ax.text(810, 1290, "Glass partition", ha="center", fontsize=7, color="#1b3045")
    ax.set_xlim(60, 1560)
    ax.set_ylim(1330, 190)
    ax.set_aspect("equal")
    ax.axis("off")


# Facts from the operator notes on the session set-up pictures, reworded as a description of
# the set-up. The notes themselves also carried instructions to the person pushing the walker,
# which are not reproduced.
THESIS_NOTES = {
    "CA-M-02": "Top lane, facing the right-hand wall of the room; start 2.6 m from the wall. "
               "Floor marks (red) at 2.2, 1.8, 1.5 and 1.2 m from the wall; the walker was "
               "stopped at each mark, then pushed on slowly until it stopped.",
    "SD-P-06": "Same lane and floor marks as CA-M-02. At the stop, Back was selected, the walker "
               "was turned round on the spot to face back down the lane, and Reassess was "
               "selected.",
    "CA-M-01": "Walker parked at the start with the box and chairs removed; a person walked out "
               "to tape 6, faced the walker and came closer one tape at a time, standing still "
               "at each.",
    "SWEEP": "Stops 1 to 5 (red marks) along the bottom lane, always facing the desk rows: left "
             "outer lane, end of desk row 1, centre aisle, end of desk row 2, right outer lane.",
    "T9": "Pushed up the left outer lane towards the whiteboard wall, then turned right on the "
          "spot into the top lane.",
    "T8": "Top lane, square to the right-hand wall. The front of the rig was placed above tile "
          "joints 9 to 3, at 2.59, 2.29, 1.98, 1.68, 1.37, 1.07 and 0.76 m from the wall.",
    "GD-M-11": "Open stretch ahead; the front of the camera was covered by hand, then uncovered.",
    "CR-D-01": "Top lane, facing the right-hand wall of the room. The walker was pushed towards "
               "the wall until it stopped, Back was selected, the walker was turned round on the "
               "spot to face back down the lane, and Reassess was selected.",
}


def plan_spec(setup, test_id: str) -> dict:
    """Returns the placements to draw for a test, corrected where the run departed from the plan.

    Two set-up pictures describe the plan rather than what was recorded. CR-D-01_r01 was recorded
    as a walk-up to the right-hand wall of the top lane followed by a turn on the spot, as its
    frames show, so it is drawn with the SD-P-06 placements and without floor marks, which its
    notes do not record. The T10 wide-enough gap was set at 0.84 m (33 in), as the run notes
    record, not the 1.0 m first planned.
    """
    if test_id == "CR-D-01":
        spec = dict(setup.TESTS["SD-P-06"])
        spec["place"] = [item for item in spec["place"] if item[0] == "larrow"]
        return spec
    spec = dict(setup.TESTS[test_id])
    if test_id == "T10-wide":
        spec["place"] = [(kind, xy, label.replace("1.0 m (39 in) apart at their nearest points",
                                                  "0.84 m (33 in) apart at their narrowest point"))
                         for kind, xy, label in spec["place"]]
    return spec


def draw_plan(ax, setup, test_id: str) -> None:
    """Draws one test's placements on the room plan, without the operator notes."""
    spec = plan_spec(setup, test_id)
    draw_room(ax, setup)
    sx, sy = spec["start"]
    facing = spec.get("facing")
    if facing == "up":
        body, arrow = (sx - 35, sy + 5, sx + 35, sy + 95), ((sx, sy - 15), (sx, sy - 110))
    elif facing == "right":
        body, arrow = (sx - 35, sy - 95, sx + 35, sy - 5), ((sx + 15, sy), (sx + 100, sy))
    else:
        body, arrow = (sx - 35, sy - 95, sx + 35, sy - 5), ((sx, sy + 15), (sx, sy + 110))
    ax.add_patch(Rectangle(body[:2], body[2] - body[0], body[3] - body[1], facecolor="#1f6f8b"))
    ax.add_patch(FancyArrowPatch(*arrow, arrowstyle="-|>", mutation_scale=14, color="#1f6f8b",
                                 linewidth=2, zorder=4))
    ax.plot(sx, sy, "o", color="#2e7d32", markersize=8, zorder=5)
    if facing == "right":
        ax.text(sx, sy + 45, "Start", fontsize=7, color="#2e7d32", fontweight="bold",
                ha="center", va="top", zorder=6)
    else:
        ax.text(sx + 22, sy, "Start", fontsize=7, color="#2e7d32", fontweight="bold",
                va="center", zorder=6)

    labels = [THESIS_NOTES[test_id]] if test_id in THESIS_NOTES else []
    for kind, (x, y), label in spec["place"]:
        if kind == "box":
            ax.add_patch(Rectangle((x - 30, y - 25), 60, 50, facecolor="#b5651d", zorder=5))
        elif kind == "chair":
            ax.add_patch(Rectangle((x - 30, y - 30), 60, 60, facecolor="#5b6770", zorder=5))
        elif kind == "person":
            ax.add_patch(Circle((x, y), 26, facecolor="#2a9d8f", zorder=5))
        elif kind == "tablet":
            ax.add_patch(Rectangle((x - 8, y - 22), 16, 44, facecolor="#7b2cbf", zorder=5))
        elif kind == "larrow":
            ax.add_patch(FancyArrowPatch((x, y), (x - 160, y), arrowstyle="-|>",
                                         mutation_scale=14, color="#2e7d32", linewidth=2))
        elif kind == "rarrow":
            ax.add_patch(FancyArrowPatch((x, y), (x + 220, y), arrowstyle="-|>",
                                         mutation_scale=14, color="#2e7d32", linewidth=2))
        elif kind == "vmark":
            ax.plot([x, x], [y - 40, y + 40], color="#c0392b", linewidth=2, zorder=5)
        elif kind == "mark":
            ax.plot([x - 28, x + 28], [y, y], color="#c0392b", linewidth=2, zorder=5)
        if label and kind != "note":
            labels.append(label.replace(" (Atiq's placement)", ""))
    if labels:
        wrapped = [textwrap.fill(t, 80, initial_indent="\u2022 ", subsequent_indent="   ")
                   for t in labels]
        text = "\n".join(wrapped)
        ax.text(110, 1320, text, fontsize=6.3, color="#1b3045", va="top", linespacing=1.3)
        ax.set_ylim(1340 + 62 * (text.count("\n") + 1), 190)


# ── Figures ─────────────────────────────────────────────────────────────────────────────────

def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def single_frame(run: Run, event_id: str, out: Path, heading: Optional[str] = None,
                 messages: Optional[list[tuple[str, str]]] = None, text_rows: float = 1.0) -> Path:
    fig = plt.figure(figsize=(5.2, 5.3 + 0.5 * (text_rows - 1)))
    grid = GridSpec(2, 1, height_ratios=[3.9, 1.35 * text_rows], hspace=0.08, figure=fig)
    frame_panel(fig, grid[0], grid[1], run, event_id, heading=heading, messages=messages)
    return save(fig, out)


def frame_strip(panels: list[tuple[Run, str, str]], out: Path) -> Path:
    fig = plt.figure(figsize=(5.0 * len(panels), 5.3))
    grid = GridSpec(2, len(panels), height_ratios=[3.9, 1.4], hspace=0.08, wspace=0.06,
                    figure=fig)
    for i, (run, event_id, heading) in enumerate(panels):
        frame_panel(fig, grid[0, i], grid[1, i], run, event_id, heading=heading)
    return save(fig, out)


def lab_plan(setup, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5.2))
    draw_room(ax, setup)
    lanes = [
        ((250, 800), "Left outer\nlane", 90),
        ((1370, 800), "Right outer\nlane", 90),
        ((810, 760), "Centre\naisle", 0),
        ((810, 395), "Top lane", 0),
        ((810, 1140), "Bottom lane", 0),
    ]
    for (x, y), text, rotation in lanes:
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color="#1f6f8b",
                fontweight="bold", rotation=rotation)
    return save(fig, out)


def accuracy_frame(run: Run, observation_id: str, known_m: float, out: Path) -> Path:
    """Colour and depth frames of the camera accuracy check with the 40 by 40 pixel patch."""
    colour = bgr_to_rgb(run.colour_path(observation_id))
    depth = cv2.imread(str(run.depth_path(observation_id)), cv2.IMREAD_UNCHANGED)
    height, width = depth.shape[:2]
    cy, cx = height // 2, width // 2
    patch = depth[cy - 20:cy + 20, cx - 20:cx + 20].astype(float)
    readings = patch[patch > 0] / 1000.0
    recorded = float(sorted(readings)[len(readings) // 2]) if len(readings) else float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    axes[0].imshow(colour)
    shown = depth.astype(float) / 1000.0
    image = axes[1].imshow(shown, cmap="viridis", vmin=0, vmax=4)
    fig.colorbar(image, ax=axes[1], fraction=0.035, pad=0.02, label="Recorded depth (m)")
    for ax in axes:
        ax.add_patch(Rectangle((cx - 20, cy - 20), 40, 40, facecolor="none", edgecolor="#c0392b",
                               linewidth=1.8))
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_title(f"{run.name}, {observation_id}: colour frame", fontsize=8.5)
    axes[1].set_title(f"Depth frame: patch middle value {recorded:.3f} m, known {known_m:.3f} m",
                      fontsize=8.5)
    return save(fig, out)


def accuracy_observation(run: Run, target_m: float) -> str:
    """Chooses a frame from the still period at the position whose middle reading is the target.

    A frame is eligible only when it and the ten frames either side of it all lie within 1.5 cm
    of the target, the same rule that selected the observations of the accuracy check, so the
    figure cannot show a frame taken while the walker was being moved between positions.
    """
    names, values = [], []
    for path in sorted(run.image_dir.glob("*.depth_mm.png")):
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        h, w = depth.shape[:2]
        patch = depth[h // 2 - 20:h // 2 + 20, w // 2 - 20:w // 2 + 20]
        valid = patch[patch > 0]
        names.append(path.name.split(".")[0])
        values.append(float(sorted(valid.tolist())[valid.size // 2]) / 1000.0
                      if valid.size else float("nan"))
    best, best_spread = None, float("inf")
    for i in range(10, len(values) - 10):
        window = values[i - 10:i + 11]
        spread = max(abs(v - target_m) for v in window)
        if spread <= 0.015 and spread < best_spread:
            best, best_spread = names[i], spread
    if best is None:
        raise RuntimeError(f"{run.name} has no still period at {target_m} m")
    return best


RANK = {"STOP": 0, "REDIRECT": 1, "SLOW": 2, "PROCEED": 3}

# The event shown for each run in Appendix A. Runs not listed show their most restrictive event
# with a final release, the earliest if several tie, which is where a walk-up test reaches its
# result. The runs listed here are those whose point is a request or a specific event that the
# chapter cites.
APPENDIX_EVENT = {
    "T9_r02": "evt_000004",
    "CA-M-01_r01": "evt_000005",
    "CR-M-01_r01": "evt_000002",
    "CR-M-01_r02": "evt_000002",
    "CR-M-04_r01": "evt_000003",
    "CR-M-07_r01": "evt_000003",
    "SD-P-06_r01": "evt_000029",
    "CR-D-01_r01": "evt_000008",
    "T9_r01": "evt_000006",
    "GD-M-11_r01": "evt_000003",
    "TQ_r02": "evt_000004",
}


def key_event(run: Run) -> str:
    if run.name in APPENDIX_EVENT:
        return APPENDIX_EVENT[run.name]
    candidates = []
    for order, event_id in enumerate(run.events()):
        finals = [r for r in run.records if r["record_type"] == "authoritative_release"
                  and r["record"]["identity"]["event_id"] == event_id]
        if finals:
            decision = finals[-1]["record"]["authority"]["motion_decision"]
            candidates.append((RANK.get(decision, 9), order, event_id))
    return min(candidates)[2] if candidates else run.events()[0]


def test_id_of(run_name: str) -> str:
    return run_name.rsplit("_r", 1)[0]


def appendix_figure(setup, test_id: str, runs: list[Run], out: Path) -> Path:
    n = len(runs)
    fig = plt.figure(figsize=(5.4 + 4.6 * n, 5.8))
    grid = GridSpec(2, 1 + n, width_ratios=[1.25] + [1.0] * n, height_ratios=[3.9, 1.5],
                    hspace=0.06, wspace=0.06, figure=fig)
    plan = fig.add_subplot(grid[:, 0])
    draw_plan(plan, setup, test_id)
    plan.set_title("Set-up (plan, not to scale)", fontsize=8.5, color="#1b3045")
    for i, run in enumerate(runs, start=1):
        frame_panel(fig, grid[0, i], grid[1, i], run, key_event(run))
    return save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("eval_dir", type=Path)
    args = parser.parse_args()
    eval_dir: Path = args.eval_dir
    setup = load_setup_module(eval_dir)
    runs = find_runs(eval_dir)
    chapter = eval_dir / "figures" / "chapter5"
    appendix = eval_dir / "figures" / "appendix_a"
    written = []

    written.append(lab_plan(setup, chapter / "fig5-01_laboratory_plan.png"))
    written.append(single_frame(runs["T9_r02"], "evt_000004", chapter / "fig5-02_T9_r02_redirect.png"))
    written.append(single_frame(runs["T10-narrow_r01"], "evt_000005",
                                chapter / "fig5-03_T10-narrow_r01_opening.png", text_rows=1.8))
    written.append(frame_strip([
        (runs["GD-M-11_r01"], "evt_000001", "Before: depth valid"),
        (runs["GD-M-11_r01"], "evt_000003", "Camera covered: depth invalid"),
        (runs["GD-M-11_r01"], "evt_000026", "Cover removed: depth valid again"),
    ], chapter / "fig5-04_GD-M-11_r01_depth_invalid.png"))
    t8 = runs["T8_r01"]
    obs = accuracy_observation(t8, 2.109)
    written.append(accuracy_frame(t8, obs, 2.002, chapter / "fig5-05_T8_r01_accuracy.png"))
    written.append(single_frame(runs["SWEEP_r01"], "evt_000009",
                                chapter / "fig5-06_SWEEP_r01_floor_reading.png"))
    written.append(single_frame(runs["VT-D-01_r01"], "evt_000001",
                                chapter / "fig5-07_VT-D-01_r01_visible_text.png"))

    replay = eval_dir / "results" / "c2_qwen2.5-vl-3b" / "CA-M-01_r01.jsonl"
    substitute = next(json.loads(line)["record"] for line in replay.open(encoding="utf-8")
                      if json.loads(line)["record"].get("event_id") == "evt_000005")
    live_text, _ = runs["CA-M-01_r01"].message("evt_000005")
    written.append(single_frame(
        runs["CA-M-01_r01"], "evt_000005", chapter / "fig5-08_CA-M-01_r01_wrong_side.png",
        messages=[("Live (Qwen3-VL-4B):", live_text),
                  ("Replay (Qwen2.5-VL-3B), accepted:", substitute["caption_text"])],
        text_rows=1.7))
    written.append(single_frame(runs["CA-M-01_r01"], "evt_000010",
                                chapter / "fig5-09_CA-M-01_r01_held_explanation.png",
                                text_rows=1.4))

    by_test: dict[str, list[Run]] = {}
    for name, run in runs.items():
        by_test.setdefault(test_id_of(name), []).append(run)
    for folder_test, folder in setup.FOLDERS.items():
        group = by_test.get(folder_test)
        if not group:
            continue
        written.append(appendix_figure(setup, folder_test, group,
                                       appendix / f"{folder}.png"))

    for path in written:
        print(path)


if __name__ == "__main__":
    main()
