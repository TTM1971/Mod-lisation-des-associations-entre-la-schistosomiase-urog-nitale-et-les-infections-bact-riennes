import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from provenance_utils import verifier_manifestes, md5_file

class TestProvenance(unittest.TestCase):
    def test_manifeste_detecte_modification_et_melange(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'sorties';src=root/'src';out.mkdir();src.mkdir()
            cfg=root/'config.py';cfg.write_text('seed=1')
            script=src/'test_script.py';script.write_text('print(1)')
            (out/'a.csv').write_text('x\n1\n');(out/'b.csv').write_text('x\n2\n')
            manifest=out/'manifeste_execution.jsonl'
            def record(name,run):
                return {'fichier':name,'run_id':run,'script':script.name,
                        'empreinte_code':md5_file(script,12),
                        'empreinte_config':md5_file(cfg,12),
                        'empreinte_fichier':md5_file(out/name)}
            manifest.write_text('\n'.join(json.dumps(record(n,'run1')) for n in ['a.csv','b.csv']))
            args=(out,manifest,{'a.csv','b.csv'},src,cfg)
            self.assertEqual(verifier_manifestes(*args),[])
            (out/'b.csv').write_text('x\n999\n')
            self.assertTrue(any('Contenu modifié' in e for e in verifier_manifestes(*args)))
            (out/'b.csv').write_text('x\n2\n')
            manifest.write_text('\n'.join(json.dumps(record(n,r)) for n,r in [('a.csv','run1'),('b.csv','run2')]))
            self.assertTrue(any('Identifiants' in e for e in verifier_manifestes(*args)))
            self.assertEqual(verifier_manifestes(*args, exiger_execution_unique=False), [])
            (out/'a.csv').write_text('x\n777\n')
            self.assertTrue(any('Contenu modifié' in e for e in
                                verifier_manifestes(*args, exiger_execution_unique=False)))
            (out/'a.csv').write_text('x\n1\n')
            manifest.write_text('\n'.join(json.dumps(record(n,'run1')) for n in ['a.csv','b.csv']))
            cfg.write_text('seed=2')
            self.assertTrue(any('Configuration modifiée' in e for e in verifier_manifestes(*args)))

if __name__ == '__main__':unittest.main()
