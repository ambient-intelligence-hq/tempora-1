from video_chunker import build_prompt
from video_chunker.wgo.prompts import prompt
from video_chunker.wgo.runners.pegasus import instruction_text


def test_single_line_instruction():
    assert build_prompt("Segment by the talk sections", fields=["person_speaking"]) == (
        'Instruction: Segment by the talk sections\n'
        'metadata_fields: ["person_speaking"]\n'
        'Return JSON: {"chunks":[{"start":sec,"end":sec,"label":...}]}')


def test_field_descriptions():
    p = build_prompt("Segment by speaker", fields=["name"], field_descriptions=["full name"])
    assert 'metadata_fields_description: ["full name"]' in p.splitlines()


def test_no_instruction_no_fields_is_just_the_return_line():
    assert build_prompt() == 'Return JSON: {"chunks":[{"start":sec,"end":sec,"label":...}]}'


def test_wgo_ppt():
    assert prompt("PPT", "put the cup in the sink") == (
        "Instruction: Separate segments for picking up and for placing each object.\n"
        "Task: put the cup in the sink\n"
        "metadata_fields: []\n"
        'Return JSON: {"chunks":[{"start":sec,"end":sec,"label":...}]}')
    assert "Task:" not in prompt("PP", "put the cup in the sink")
    assert "Task:" not in prompt("PPT", "")


def test_wgo_rules_start_on_their_own_line():
    lines = prompt("RT", "wipe the table").splitlines()
    assert lines[0] == "Instruction:" and lines[1].startswith("- Segment only completed")
    assert "Task: wipe the table" in lines


def test_refiner_prompt_appends_the_task():
    assert prompt("refiner", "stack the cups").endswith("\nEpisode instruction: stack the cups\n")


def test_pegasus_description_drops_the_output_format_lines():
    d = instruction_text("PPT", "stack the cups")
    assert d == ("Instruction: Separate segments for picking up and for placing each object.\n"
                 "Task: stack the cups")
