# -*- coding: utf-8 -*-
"""Recalcule uniquement les étapes touchées par la révision méthodologique.

Les résultats archivés sont conservés. Les sorties inchangées octet pour octet
sont aussi réattribuées au script réexécuté après SUCCÈS du processus : ceci
empêche qu'une ancienne empreinte du code survive à un calcul identique.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sorties"
MANIFEST = OUT / "manifeste_execution.jsonl"
STEPS = [
    ("a7_gnn_patients.py", ["gnn_patients.csv", "gnn_patients_tests.csv",
       "gnn_patients_controles.csv", "gnn_patients_metriques.csv",
       "gnn_patients_metriques_par_groupe.csv"]),
    ("b1_banc_homophilie.py", ["comparaison_homophilie.csv",
       "comparaison_modeles.csv", "comparaison_tests.csv"]),
    ("b2_ablation_graphe.py", ["ablation_A.csv", "ablation_B.csv",
       "ablation_tous.csv"]),
    ("b6_synthese.py", ["synthese_comparaison.csv", "comparaison_jeux.png"]),
    ("a6_tableau_definitif.py", ["resultats_definitifs.csv"]),
]

def md5(path, short=False):
    value=hashlib.md5(Path(path).read_bytes()).hexdigest()
    return value[:12] if short else value

def register_success(script, outputs, run_id):
    # Ce mécanisme ne s'exécute qu'après un retour 0 du processus.
    missing=[name for name in outputs if not (OUT/name).is_file()]
    if missing:
        raise RuntimeError(f"{script} n'a pas produit toutes ses sorties: {missing}")
    records=[]
    for name in outputs:
        records.append({
            "run_id":run_id,"script":script,
            "empreinte_code":md5(ROOT/'src'/script,True),
            "empreinte_config":md5(ROOT/'config.py',True),
            "empreinte_fichier":md5(OUT/name),
            "fichier":name,
            "ecrit_le":dt.datetime.now().isoformat(timespec='seconds'),
        })
    with MANIFEST.open('a',encoding='utf-8') as fp:
        for record in records:
            fp.write(json.dumps(record,ensure_ascii=False)+'\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--depuis',choices=[s for s,_ in STEPS],default=STEPS[0][0])
    ap.add_argument('--liste',action='store_true')
    args=ap.parse_args()
    if args.liste:
        for name,_ in STEPS:print(' -',name)
        return 0
    run_id=(dt.datetime.now().strftime('%Y%m%dT%H%M%S')
            +'-revisionfinale-'+uuid.uuid4().hex[:6])
    env=os.environ.copy()
    env.update(PIPELINE_RUN_ID=run_id,PYTHONIOENCODING='utf-8:replace')
    seq=STEPS[[s for s,_ in STEPS].index(args.depuis):]
    for script,outputs in seq:
        print('\n===',script,'===',flush=True)
        res=subprocess.call([sys.executable,'-u',str(ROOT/'src'/script)],
                            cwd=str(ROOT/'src'),env=env)
        if res:
            print('ÉCHEC',script,'code',res,'; arrêt avant synthèse.',flush=True)
            return res
        try: register_success(script,outputs,run_id)
        except Exception as exc:
            print('ÉCHEC de traçabilité:',exc,flush=True)
            return 1
    print('\nÉtapes ciblées terminées. Contrôler avec : python verifier_livraison.py')
    return 0

if __name__=='__main__':sys.exit(main())
