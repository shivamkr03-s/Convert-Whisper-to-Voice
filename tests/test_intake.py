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
