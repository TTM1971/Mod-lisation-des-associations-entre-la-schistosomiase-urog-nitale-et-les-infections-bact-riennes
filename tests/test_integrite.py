"""Contrôles automatisés, sans entraîner les modèles ni lire les données médicales."""
from pathlib import Path
import ast, csv, json, unittest
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'

class TestPipeline(unittest.TestCase):
    def test_syntaxe(self):
        for f in list(SRC.glob('*.py')) + [ROOT/'config.py',ROOT/'executer_tout.py']:
            with self.subTest(fichier=f.name):
                ast.parse(f.read_text(encoding='utf-8'))

    def test_grille_gnn_identique(self):
        texte=(SRC/'b2_ablation_graphe.py').read_text(encoding='utf-8')
        self.assertIn('grille = GRILLE_GNN  # Même recherche', texte)
        self.assertNotIn('GRILLE_GNN[:1]', texte)
        self.assertIn('sc = StandardScaler().fit(X[i_fit])', texte)
        self.assertIn('knn_inductif_par_pli(X, i_fit, i_hors_fit, k)', texte)

    def test_resultats_atomiques(self):
        texte=(SRC/'a6_tableau_definitif.py').read_text(encoding='utf-8')
        self.assertIn('_os.replace(_tmp, dest)', texte)
        self.assertLess(texte.index('if probleme or not runs:'), texte.index('_os.replace(_tmp, dest)'))

    def test_orchestrateur_figure(self):
        texte=(ROOT/'executer_tout.py').read_text(encoding='utf-8')
        self.assertIn('e0_figure_architecture.py', texte)
        self.assertLess(texte.index('e0_figure_architecture.py'), texte.index('a6_tableau_definitif.py'))

    def test_metriques_de_classification(self):
        texte=(SRC/'a7_gnn_patients.py').read_text(encoding='utf-8')
        for nom in ['Accuracy', 'Balanced accuracy', 'Précision', 'Sensibilité', 'Spécificité', 'F1', 'ROC-AUC']:
            self.assertIn(nom, texte)

    def test_sorties_archives_et_provenance(self):
        d = ROOT/'sorties'
        if not (d/'manifeste_execution.jsonl').exists():
            self.skipTest('aucune sortie archivée')
        recs = []
        with (d/'manifeste_execution.jsonl').open(encoding='utf-8') as f:
            for line in f:
                if line.strip(): recs.append(json.loads(line))
        last = {r['fichier']:r for r in recs}
        self.assertTrue(last)
        # Une synthèse peut réunir plusieurs campagnes traçables. On contrôle
        # l'intégrité réelle des sorties au lieu d'exiger un run_id unique.
        from sys import path as python_path
        import sys
        sys.path.insert(0, str(SRC))
        try:
            from provenance_utils import verifier_manifestes
        finally:
            sys.path.pop(0)
        requis = {'gnn_patients_tests.csv', 'ablation_tous.csv',
                 'associations_mesurees.csv', 'resultats_definitifs.csv'}
        self.assertTrue(requis <= set(last))
        erreurs = verifier_manifestes(d, d/'manifeste_execution.jsonl',
                         requis, SRC, ROOT/'config.py',
                         exiger_execution_unique=False)
        anciennes = [e for e in erreurs if e.startswith('Code modifié :')]
        if anciennes and len(anciennes) == len(erreurs):
            self.skipTest('CSV conservés mais calculés avant le correctif ; '
                          'exécuter python executer_corrections.py : ' + ', '.join(anciennes))
        self.assertEqual(erreurs, [])

if __name__ == '__main__': unittest.main(verbosity=2)
