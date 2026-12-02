import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from artifacts import CORE, write_manifest, verify_run, require_same_splits

class ArtifactTests(unittest.TestCase):
    def test_changed_data_or_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'data.csv'; data.write_text('original')
            for name in CORE: (root/name).write_text('original')
            write_manifest(root,data,Path(__file__),{})
            verify_run(root,data)
            (root/'model.joblib').write_text('replacement')
            with self.assertRaises(ValueError): verify_run(root,data)
            (root/'model.joblib').write_text('original')
            data.write_text('changed')
            with self.assertRaises(ValueError): verify_run(root,data)
    def test_equal_counts_different_rows_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a'; b=Path(tmp)/'b'; a.mkdir(); b.mkdir()
            (a/'splits.csv').write_text('row_index,split\n0,train\n1,validation\n')
            (b/'splits.csv').write_text('row_index,split\n0,validation\n1,train\n')
            with self.assertRaises(ValueError): require_same_splits(a,b)
