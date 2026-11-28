"""Benchmark row configs (configs/wgo/*.yaml). One file = one row of the results table.

    name: Gemini 4 Carbon, native video, reasoning off   # row label
    system: Gemini 4 Carbon                              # grouping for the table
    runner: vllm | server | api_video | api_sheets | pegasus
    model: google/gemini-4-carbon                        # gateway model id, HF repo or local path
    prompt: PPT                                          # prompts.py kind (refiner for contact sheets)
    runs: 1                                              # independent runs; the table reports their mean
    params: {...}                                        # runner settings (see each runner's PARAMS)
    pricing: {gateway: true} | {input_per_m: .., output_per_m: ..} | {per_video_hour: ..}
    order: 10                                            # position in the table
"""
import glob
import os
from dataclasses import dataclass, field


@dataclass
class RowConfig:
    slug: str
    name: str
    system: str
    runner: str
    model: str
    prompt: str = "PPT"
    runs: int = 1
    params: dict = field(default_factory=dict)
    pricing: dict = field(default_factory=dict)
    order: int = 100
    notes: str = ""


def load_config(path: str) -> RowConfig:
    import yaml
    d = yaml.safe_load(open(path))
    model = os.path.expandvars(str(d.pop("model")))
    return RowConfig(slug=os.path.splitext(os.path.basename(path))[0], model=model, **d)


def load_configs(folder: str) -> list[RowConfig]:
    return sorted((load_config(p) for p in glob.glob(os.path.join(folder, "*.yaml"))), key=lambda c: c.order)
