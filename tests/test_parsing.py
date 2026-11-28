from video_chunker import parse_chunks
from video_chunker.parsing import extract_json_chunks


def test_plain_object():
    c = parse_chunks('{"chunks":[{"start":5,"end":9,"label":"b"},{"start":0,"end":5,"label":"a"}]}')
    assert [(x.start, x.end, x.label) for x in c] == [(0, 5, "a"), (5, 9, "b")]


def test_fenced_and_list_and_segments_key():
    assert len(parse_chunks('Here:\n```json\n{"chunks":[{"start":0,"end":1,"label":"a"}]}\n```')) == 1
    assert len(parse_chunks('[{"start":0,"end":1,"label":"a"}]')) == 1
    assert extract_json_chunks('{"segments":[{"start_sec":0,"end_sec":1,"subtask":"a"}]}')[0]["subtask"] == "a"


def test_invalid_json_is_none_and_bad_chunks_are_dropped():
    assert parse_chunks("no json here") is None
    c = parse_chunks('{"chunks":[{"start":3,"end":2,"label":"backwards"},{"start":"x","end":1},'
                     '{"start":0,"end":1,"label":"ok"}]}')
    assert [x.label for x in c] == ["ok"]


def test_fields_next_to_label_move_into_metadata():
    c = parse_chunks('{"chunks":[{"start":0,"end":4,"label":"Tamp","detailed_step_instruction":"Press down",'
                     '"metadata":{"tool":"tamper"}}]}')[0]
    assert c.metadata == {"tool": "tamper", "detailed_step_instruction": "Press down"}
    assert c.to_dict()["metadata"]["tool"] == "tamper"
