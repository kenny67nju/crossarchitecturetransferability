from pathlib import Path
import sys
import json
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from summarize_rebuild import summarize


class SummaryTest(unittest.TestCase):
    def test_missing_candidates_prevent_headline(self):
        plan=json.loads((Path(__file__).resolve().parents[1]/'configs/rebuild_20261121.json').read_text())
        with tempfile.TemporaryDirectory() as folder:
            report=summarize(plan,Path(folder))
            self.assertFalse(report['complete'])
            self.assertNotIn('headline',report)
            self.assertEqual(report['coverage']['MV']['missing'],595)


if __name__=='__main__':unittest.main()
