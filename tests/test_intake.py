"""Metadata-only fixtures to test fail-closed automatic training intake; never train on these."""
import json
import tempfile
import unittest
from pathlib import Path
from scripts.train_when_ready import inspect_exports, ready_for_research

class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file = Path(self.temp.name) / "SwarAI-private-paired-recordings.json"

    def row(self, speaker, number, consent=True):
        return dict(speaker=speaker, sentence_id=str(number), consent=consent,
                    normal="fixture-only", whisper="fixture-only")

    def write(self, rows):
        self.file.write_text(json.dumps({"format":"swarai-pairs-v1", "pairs":rows}),encoding="utf8")

    def test_speaker_and_count_gate(self):
        self.write([self.row(s,i) for s in ("a","b","c") for i in range(20)])
        self.assertTrue(ready_for_research(inspect_exports([self.file]),20))
        self.write([self.row("a",i) for i in range(60)])
        self.assertFalse(ready_for_research(inspect_exports([self.file]),20))

    def test_missing_consent_rejected(self):
        self.write([self.row("a",1,False)])
        with self.assertRaises(ValueError): inspect_exports([self.file])

    def test_duplicate_rejected(self):
        self.write([self.row("a",1),self.row("a",1)])
        with self.assertRaises(ValueError): inspect_exports([self.file])

if __name__ == "__main__":
    unittest.main()

def test_private_paths_block_source_and_sync(tmp_path,monkeypatch):
    import pytest
    from ml.private_paths import require_private_path,isolated_run_env
    repo=tmp_path/'project'
    with pytest.raises(ValueError):require_private_path(repo/'dataset',repo)
    with pytest.raises(ValueError):require_private_path(tmp_path/'OneDrive - University'/'data',repo)
    sync=tmp_path/'custom-sync';monkeypatch.setenv('OneDrive',str(sync))
    with pytest.raises(ValueError):require_private_path(sync/'data',repo)
    run=tmp_path/'non-synced'/'run001'
    assert require_private_path(run,repo)==run.resolve()
    env=isolated_run_env(run)
    assert Path(env['SWAR_REAL_WEIGHTS'])==run.resolve()/'weights'
    assert Path(env['SWAR_REAL_RESULTS'])==run.resolve()/'results'

def test_real_model_activation_explicit(tmp_path,monkeypatch):
    import hashlib,json
    from backend import service
    weights=tmp_path/'weights';weights.mkdir()
    results=tmp_path/'results';(results/'baseline').mkdir(parents=True)
    ck=weights/'baseline.pt';ck.write_bytes(b'fixture-only')
    (results/'baseline'/'metrics.json').write_text(json.dumps({'Evaluation':'held-out-speakers','Data domain':'real-consented-pair','Utterances':20,'Speakers':1,'WER':.3,'CER':.2,'Speaker cosine':.5,'Checkpoint SHA256':hashlib.sha256(ck.read_bytes()).hexdigest()}))
    monkeypatch.setenv('SWAR_REAL_WEIGHTS',str(weights))
    monkeypatch.setenv('SWAR_REAL_RESULTS',str(results))
    monkeypatch.delenv('SWAR_ENABLE_REAL_MODELS',raising=False)
    assert not service.validated_checkpoint('baseline')
    monkeypatch.setenv('SWAR_ENABLE_REAL_MODELS','1')
    assert service.validated_checkpoint('baseline')
