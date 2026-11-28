"""The prompt format the model was trained on.

The user turn is the video followed by a short text block:

    Instruction: <what to segment, in plain language>
    Task: <optional: what the person or robot is trying to do>
    metadata_fields: ["field_a", "field_b"]
    metadata_fields_description: ["what field_a holds", "what field_b holds"]     (optional)
    Return JSON: {"chunks":[{"start":sec,"end":sec,"label":...}]}

A multi-line instruction (a list of rules, for example) starts on the line after "Instruction:".
"""
import json

RETURN_LINE = 'Return JSON: {"chunks":[{"start":sec,"end":sec,"label":...}]}'


def build_prompt(instruction: str = "", task: str = "", fields=(), field_descriptions=None) -> str:
    instruction, task, fields = instruction.strip(), task.strip(), list(fields)
    lines = []
    if instruction:
        lines.append(f"Instruction:\n{instruction}" if "\n" in instruction else f"Instruction: {instruction}")
    if task:
        lines.append(f"Task: {task}")
    if instruction or fields:
        lines.append("metadata_fields: " + json.dumps(fields))
        if field_descriptions:
            if len(field_descriptions) != len(fields):
                raise ValueError("field_descriptions needs one entry per field")
            lines.append("metadata_fields_description: " + json.dumps(list(field_descriptions)))
    lines.append(RETURN_LINE)
    return "\n".join(lines)
