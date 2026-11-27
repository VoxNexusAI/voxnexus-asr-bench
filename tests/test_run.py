"""End-to-end checks of `run` + `score` on a tiny generated leaf, with a stand-in adapter (no model needed)."""
import json
import os

import numpy as np
import pytest
import yaml

from bench import evaluate, langs, prep, run


class EchoAdapter:
    """Returns the reference of each audio, looked up by its length (the test audios all differ in length)."""
    def __init__(self, by_len):
        self.by_len = by_len

    def transcribe(self, audios, sampling_rate, lang):
        return [self.by_len[len(a)] for a in audios]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root, leaf = tmp_path / "data", "toy/en/test"
    rows, by_len = [], {}
    for i, text in enumerate(["hello world", "white paper", "good morning"]):
        n = 16000 + 1600 * i
        prep.write_flac(str(root / "toy/en/test/audio" / f"{i}.flac"), (np.sin(np.arange(n) / 9.0) * 3000).astype(np.int16))
        rows.append({"id": f"u{i}", "audio_filepath": f"audio/{i}.flac", "duration": n / 16000, "text": text})
        by_len[n] = text.replace("white paper", "whitepaper")
    prep.write_manifest(str(root / leaf), rows)
    bench = tmp_path / "toy.yaml"
    bench.write_text(yaml.safe_dump({"name": "toy", "version": "v1", "lang": "en", "metric": "WER",
                                     "groups": {"g": {"c": [leaf]}}}))
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({"model": "echo", "adapter": "echo", "args": {}, "chunk_length_s": 30}))
    monkeypatch.setattr(run, "load_adapter", lambda name, args: EchoAdapter(by_len))
    return {"root": str(root), "bench": str(bench), "recipe": recipe, "out": str(tmp_path / "out")}


def test_run_and_score(setup):
    s = setup
    for i in range(2):
        run.run(str(s["recipe"]), s["bench"], s["root"], s["out"], i, 2)
    rep = evaluate.evaluate(s["bench"], s["root"], s["out"])
    assert rep["score"] == 0.0                        # "whitepaper" vs "white paper": compound merging
    assert rep["run"]["recipe"]["resolved"]["adapter"] == "echo"
    envs = rep["run"]["environments"]
    assert len(envs) == 2 and all(e["python"] for e in envs)


def test_resume_with_same_recipe_is_allowed(setup):
    s = setup
    run.run(str(s["recipe"]), s["bench"], s["root"], s["out"])
    run.run(str(s["recipe"]), s["bench"], s["root"], s["out"])          # finished shard is skipped, no error


def test_resume_with_other_recipe_is_refused(setup):
    s = setup
    run.run(str(s["recipe"]), s["bench"], s["root"], s["out"])
    r = yaml.safe_load(s["recipe"].read_text()); r["chunk_length_s"] = 15
    s["recipe"].write_text(yaml.safe_dump(r))
    with pytest.raises(RuntimeError, match="different recipe"):
        run.run(str(s["recipe"]), s["bench"], s["root"], s["out"])


def test_missing_shard_is_refused(setup):
    s = setup
    run.run(str(s["recipe"]), s["bench"], s["root"], s["out"], 0, 2)
    with pytest.raises(ValueError, match="missing shards"):
        evaluate.evaluate(s["bench"], s["root"], s["out"])


def test_language_plugin_errors(monkeypatch):
    with pytest.raises(ValueError, match="no language plugin"):
        langs.get("xx")
    import sys
    for m in [m for m in sys.modules if m.startswith("bench.langs.") ]:   # force a fresh import of the plugin
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.setattr(langs, "_CACHE", {})
    monkeypatch.setitem(sys.modules, "regex", None)                      # a dependency of the en plugin is missing
    with pytest.raises(ModuleNotFoundError):
        langs.get("en")


def test_audio_fingerprint_catches_changed_samples(setup):
    from bench import benchmark, data
    s = setup
    b = benchmark.load(s["bench"]); leaf = b.leaves[0]
    benchmark.write_fingerprints(s["bench"], {leaf: {**data.fingerprint(data.read_manifest(s["root"], leaf)),
                                                     "audio_sha256": data.audio_fingerprint(s["root"], leaf)}})
    assert data.verify(benchmark.load(s["bench"]), s["root"], audio=True, workers=1) == ([], [])
    f = os.path.join(s["root"], leaf, "audio", "1.flac")                  # change one sample of one file
    x, _ = __import__("soundfile").read(f, dtype="int16"); x[100] += 1
    prep.write_flac(f, x)
    problems, warnings = data.verify(benchmark.load(s["bench"]), s["root"], audio=True, workers=1)
    assert len(problems) == 1 and "audio" in problems[0] and not warnings
    d = yaml.safe_load(open(s["bench"])); d["audio_tool_dependent"] = ["toy/"]       # resampled corpus: warning only
    open(s["bench"], "w").write(yaml.safe_dump(d))
    problems, warnings = data.verify(benchmark.load(s["bench"]), s["root"], audio=True, workers=1)
    assert not problems and len(warnings) == 1
    # rewriting the fingerprint without --audio keeps the audio pin only while n / seconds / references are unchanged
    benchmark.write_fingerprints(s["bench"], {leaf: data.fingerprint(data.read_manifest(s["root"], leaf))})
    assert "audio_sha256" in benchmark.load(s["bench"]).fingerprints[leaf]
