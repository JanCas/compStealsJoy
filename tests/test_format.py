import pytest

from compStealsJoy._format import checksum, fingerprint, read_json, schemas_match, write_json


def test_fingerprint_includes_interpretation_and_membership():
    metadata = {"data_sha256": checksum(b"table"), "target_column": "outcome"}
    split = {"ids": {"train": ["a", "b"]}}
    original = fingerprint(metadata, split)
    assert fingerprint({**metadata, "fingerprint": original}, split) == original
    assert fingerprint({**metadata, "target_column": "other"}, split) != original
    assert fingerprint(metadata, {"ids": {"train": ["b", "a"]}}) != original


def test_json_round_trip(tmp_path):
    path = tmp_path / "dataset.json"
    value = {"version": 1, "name": "測定", "ids": ["a", "b"]}
    write_json(path, value)
    assert read_json(path) == value


@pytest.mark.parametrize("content", ['{"a":1,"a":2}', '{"x":NaN}', "[]", "{"])
def test_rejects_malformed_metadata(tmp_path, content):
    path = tmp_path / "dataset.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        read_json(path)


def test_dictionary_schema_matching_ignores_only_reader_index_width():
    saved = [{"name": "category", "dtype": "dictionary<values=string, indices=int8, ordered=1>",
              "nullable": True}]
    widened = [{**saved[0], "dtype": "dictionary<values=string, indices=int32, ordered=1>"}]
    assert schemas_match(saved, widened)
    assert not schemas_match(saved, [{**widened[0], "nullable": False}])
    assert not schemas_match(saved, [{**widened[0], "name": "different"}])
    assert not schemas_match(saved, [{**widened[0], "dtype": widened[0]["dtype"].replace("string", "int64")}])
    assert not schemas_match(saved, [{**widened[0], "dtype": widened[0]["dtype"].replace("ordered=1", "ordered=0")}])
