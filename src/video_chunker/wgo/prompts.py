"""The instructions used on WGO-Bench. Every system that takes a text prompt gets the same text.

PPT  (headline)  pick / place instruction + the episode's task
PP               pick / place instruction alone
RT               WGO's annotation rules + the episode's task
R                WGO's annotation rules alone

The rules are the "Rules:" list of the Refiner prompt (below), without its last line about label wording.
REFINER_PROMPT reproduces the subtask-annotation prompt of Macrodata's Refiner (refiner/robotics/subtask_annotation,
Apache-2.0), the pipeline described in the WGO-Bench write-up; it is used with timestamped contact sheets.
"""
from ..prompt import build_prompt

PICK_PLACE = "Separate segments for picking up and for placing each object."
WGO_RULES = """- Segment only completed robot manipulation events, not every visible movement.
- Good boundaries happen when a held object changes, an object is placed or released, a tool starts/stops changing a surface, a container/door/lid opens or closes, or contents move between containers.
- Do not split approach, grasp adjustment, small repositioning, and retreat unless the world state changes.
- Do not merge separate pick/place/open/close/pour/wipe events when they complete different states.
- Most segments should be 2-10 seconds. Shorter segments are okay only for fast pick, place, open, close, or release events.
- Use the visible timestamps for start_sec and end_sec."""
KINDS = {"PPT": (PICK_PLACE, True), "PP": (PICK_PLACE, False), "RT": (WGO_RULES, True), "R": (WGO_RULES, False)}

REFINER_PROMPT = """Reconstruct the sequence of manipulation events in this robot video from the timestamped contact sheets.

Return only JSON with this shape:
{"segments":[{"start_sec":0.0,"end_sec":1.0,"subtask":"short action description"}]}

Rules:
- Segment only completed robot manipulation events, not every visible movement.
- Good boundaries happen when a held object changes, an object is placed or released, a tool starts/stops changing a surface, a container/door/lid opens or closes, or contents move between containers.
- Do not split approach, grasp adjustment, small repositioning, and retreat unless the world state changes.
- Do not merge separate pick/place/open/close/pour/wipe events when they complete different states.
- Most segments should be 2-10 seconds. Shorter segments are okay only for fast pick, place, open, close, or release events.
- Use the visible timestamps for start_sec and end_sec.
- Ignore label wording quality; prioritize temporally correct boundaries.
"""


def prompt(kind: str, task: str) -> str:
    """The text block for one episode (the video is attached separately)."""
    if kind == "refiner":
        return REFINER_PROMPT + (f"\nEpisode instruction: {task}\n" if task else "")
    instruction, with_task = KINDS[kind]
    return build_prompt(instruction, task if with_task else "", fields=[])
