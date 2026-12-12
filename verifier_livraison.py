#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit non destructif du pipeline livré, sans lancer d'entraînements."""
from pathlib import Path
import ast, csv, json, zipfile
from collections import Counter

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
OUT = ROOT / 'sorties'
EXPECTED = {
 'preparation': ['donnees/brut/data.xlsx','donnees/propre/data_nettoye.xlsx','sorties/journal_nettoyage.csv'],
 'biologique': ['sorties/associations_mesurees.csv','sorties/graphe_biologique.png','sorties/graphe_associations.png','sorties/trois_questions.csv','sorties/graphe_affections_resultats_corrige.csv','sorties/exp2_exp4_global.csv','sorties/exp2_tests.csv'],
 'multi_jeux': ['sorties/signature_tous_jeux.csv','sorties/comparaison_modeles.csv','sorties/comparaison_homophilie.csv','sorties/ablation_tous.csv','sorties/raretee_etiquettes.csv'],
 # On exige les sorties du mode NORMAL (h1_*), et non celles du mode d'essai
 # (h1_smoke_*), qui n'entraînent les GNN que 2 époques sur 1 répétition :
 # ces chiffres-là ne mesurent rien et ne doivent jamais servir de résultat.
 'phase_initiale_reconstruite': ['src/h1_experience_initiale.py','sorties/h1_comparaison_initiale.csv','sorties/h1_metadata.json'],
 'experience_plan_groupe_exclu': ['src/a7_gnn_patients.py','sorties/gnn_patients.csv','sorties/gnn_patients_tests.csv','sorties/gnn_patients_controles.csv'],
 'fin_de_chaine': ['sorties/raretee_replique.csv','sorties/topologie_chemins.csv','sorties/synthese_comparaison.csv','sorties/comparaison_jeux.png','sorties/resultats_definitifs.csv','sorties/journal_execution.txt'],
}

def check():
    print('AUDIT DE COMPLETUDE — aucun entraînement lancé\n')
    ok = True
    for bloc, fichiers in EXPECTED.items():
        present = [f for f in fichiers if (ROOT/f).is_file()]
        absent = [f for f in fichiers if not (ROOT/f).is_file()]
        print(f'{bloc}: {len(present)}/{len(fichiers)} sorties présentes')
        for f in absent: print('  NON PRESENT:',f)
        if absent: ok = False
    scripts = list(SRC.glob('*.py'))
    for f in scripts + [ROOT/'config.py', ROOT/'executer_tout.py']:
        ast.parse(f.read_text(encoding='utf-8-sig'), filename=str(f))
    print(f'\nSyntaxe Python : {len(scripts)+2} fichiers vérifiés')
    m = OUT/'manifeste_execution.jsonl'
    entries=[]
    if m.exists():
        for line in m.read_text(encoding='utf-8').splitlines():
            try: entries.append(json.loads(line))
            except ValueError: print('Ligne de manifeste illisible')
    runs=Counter(e.get('run_id','?') for e in entries)
    print(f'Manifeste : {len(entries)} inscriptions ; identifiants : {dict(runs)}')
    if len(runs) > 1:
        print('  INFO : campagnes distinctes conservées ; audit par fichier et empreintes.')
    import sys
    sys.path.insert(0, str(SRC))
    from provenance_utils import verifier_manifestes
    # Les résultats archivés provenant de scripts maintenant corrigés sont
    # volontairement invalidés jusqu'à réexécution des seules étapes touchées.
    attendus = {f for group in EXPECTED.values() for f in group
                if f.startswith('sorties/') and f.endswith(('.csv', '.png'))
                and f not in ('sorties/journal_execution.txt',)}
    attendus = {Path(f).name for f in attendus}
    attendus.add('pr_ajuste_groupes.csv')
    erreurs = verifier_manifestes(OUT, m, attendus, SRC, ROOT/'config.py',
                                   exiger_execution_unique=False)
    for err in erreurs: print('  PROVENANCE :', err)
    if erreurs: ok = False
    # Un fichier d'essai dans le dossier de sorties est un piège : ses chiffres
    # ressemblent à des résultats sans en être. On refuse la livraison.
    essais = sorted(p.name for p in OUT.glob('*_smoke_*'))
    if essais:
        print(f'  ATTENTION : {len(essais)} sortie(s) du mode d\'essai présentes : '
              + ', '.join(essais))
        print("  Les GNN n'y sont entraînés que 2 époques : ces valeurs ne sont pas "
              "des résultats. Les supprimer ou relancer sans --smoke.")
        ok = False
    if (OUT/'associations_mesurees.csv').exists():
        with (OUT/'associations_mesurees.csv').open(encoding='utf-8-sig',newline='') as h:
            rows=list(csv.DictReader(h))
        print('Associations :', len(rows),'tests ; première relation :',rows[0]['de'],'→',rows[0]['vers'])
    print('\nBILAN:', 'LIVRAISON COHÉRENTE ET TRACÉE' if ok else 'AUDIT INCOMPLET : VOIR LES ANOMALIES CI-DESSUS')
    return 0 if ok else 2

if __name__=='__main__':
    raise SystemExit(check())
