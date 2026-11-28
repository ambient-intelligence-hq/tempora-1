"""Segment a video from the command line.

    video-chunker talk.mp4 --instruction "Segment by the talk sections" \
        --field person_speaking="name of the person speaking" --field slide_title
    video-chunker robot.mp4 --instruction "Separate segments for picking up and for placing each object." \
        --task "put the cups in the sink" --no-thinking --out chunks.json
"""
import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video-chunker", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--instruction", default="", help="what to segment, in plain language")
    ap.add_argument("--task", default="", help="optional: what the person or robot is trying to do")
    ap.add_argument("--field", action="append", default=[], metavar="NAME[=DESCRIPTION]",
                    help="a metadata field to fill for every chunk (repeatable)")
    ap.add_argument("--model", default=None, help="Hugging Face repo or local path (default: the released model)")
    ap.add_argument("--no-thinking", action="store_true", help="answer directly, without a reasoning pass")
    ap.add_argument("--show-reasoning", action="store_true")
    ap.add_argument("--out", help="write the result JSON here instead of stdout")
    a = ap.parse_args(argv)

    from .model import VideoChunker
    names = [f.split("=", 1)[0] for f in a.field]
    descs = [f.split("=", 1)[1] if "=" in f else "" for f in a.field]
    vc = VideoChunker(a.model, thinking=not a.no_thinking)
    res = vc.chunk(a.video, a.instruction, a.task, names, descs if any(descs) else None)
    if res.chunks is None:
        print("The model's answer was not valid JSON:\n" + res.text, file=sys.stderr)
        sys.exit(1)
    out = {"chunks": [c.to_dict() for c in res.chunks]}
    if a.show_reasoning and res.reasoning:
        print(res.reasoning.strip(), file=sys.stderr)
    s = json.dumps(out, indent=2, ensure_ascii=False)
    if a.out:
        open(a.out, "w").write(s + "\n")
    else:
        print(s)


if __name__ == "__main__":
    main()
