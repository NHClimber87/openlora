"""Network-free unit tests for the pure manifest + data-gen helpers."""

import json

from openlora.manifest import (
    load_manifest,
    make_pair,
    read_jsonl,
    save_manifest,
    split_train_eval,
    update_adapter,
    write_jsonl,
)
from openlora.data_gen import (
    extract_code_blocks,
    extract_python_docstrings,
    extract_sections,
)


def test_make_pair_shape():
    pair = make_pair("  sys ", "  hi ", " yo ")
    assert pair["messages"][0] == {"role": "system", "content": "sys"}
    assert pair["messages"][1] == {"role": "user", "content": "hi"}
    assert pair["messages"][2] == {"role": "assistant", "content": "yo"}


def test_jsonl_roundtrip(tmp_path):
    recs = [make_pair("s", f"q{i}", f"a{i}") for i in range(3)]
    path = tmp_path / "sub" / "train.jsonl"
    write_jsonl(path, recs)
    assert path.exists()
    back = read_jsonl(path)
    assert back == recs


def test_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n   \n{"b": 2}\n')
    assert read_jsonl(path) == [{"a": 1}, {"b": 2}]


def test_split_train_eval_80_20():
    pairs = list(range(10))
    train, eval_ = split_train_eval(pairs, 0.8)
    assert train == list(range(8))
    assert eval_ == [8, 9]
    # disjoint and complete
    assert sorted(train + eval_) == pairs


def test_split_train_eval_rejects_bad_frac():
    for bad in (0.0, 1.0, -0.1, 1.5):
        try:
            split_train_eval([1, 2, 3], bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for train_frac={bad}")


def test_load_manifest_missing_returns_empty(tmp_path):
    m = load_manifest(tmp_path / "nope.json")
    assert m == {"adapters": {}}


def test_load_manifest_backfills_adapters_key(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"version": 1}))
    m = load_manifest(path)
    assert m["adapters"] == {}
    assert m["version"] == 1


def test_update_adapter_creates_then_merges(tmp_path):
    manifest = {"adapters": {}}
    update_adapter(manifest, "demo", {"status": "data-ready", "record_count": 5})
    update_adapter(manifest, "demo", {"status": "trained", "rank": 16})
    demo = manifest["adapters"]["demo"]
    assert demo["status"] == "trained"  # later write wins
    assert demo["record_count"] == 5  # earlier field preserved
    assert demo["rank"] == 16


def test_update_adapter_on_fresh_manifest_no_keyerror():
    # The original bug: .update() on a missing adapter key KeyError'd.
    manifest = {}
    update_adapter(manifest, "new", {"status": "trained"})
    assert manifest["adapters"]["new"]["status"] == "trained"


def test_save_and_load_manifest_roundtrip(tmp_path):
    path = tmp_path / "lora" / "manifest.json"
    manifest = {"adapters": {"a": {"status": "trained", "base_model": "x"}}}
    save_manifest(path, manifest)
    assert load_manifest(path) == manifest


def test_extract_sections():
    md = "intro\n## First\nbody one\nmore\n## Second\nbody two\n"
    sections = extract_sections(md, "##")
    assert sections["First"].startswith("body one")
    assert sections["Second"] == "body two"
    assert "intro" not in sections  # text before first header is dropped


def test_extract_code_blocks():
    md = "text\n```python\nprint(1)\n```\nmid\n```\nplain\n```\n"
    blocks = extract_code_blocks(md)
    assert ("python", "print(1)") in blocks
    assert ("text", "plain") in blocks  # empty lang -> 'text'


def test_extract_python_docstrings():
    src = (
        'def foo(x):\n    """Return x doubled and then some more text here."""\n    return x * 2\n\n'
        "class Bar:\n    '''A bar thing with a sufficiently long docstring.'''\n    pass\n"
    )
    pairs = dict(extract_python_docstrings(src))
    assert any(sig.startswith("def foo(x):") for sig in pairs)
    assert any(sig.startswith("class Bar:") for sig in pairs)


def test_extract_python_docstrings_skips_trivial():
    src = 'def f():\n    """ok"""\n    pass\n'  # docstring "ok" is < 12 chars
    assert extract_python_docstrings(src) == []
