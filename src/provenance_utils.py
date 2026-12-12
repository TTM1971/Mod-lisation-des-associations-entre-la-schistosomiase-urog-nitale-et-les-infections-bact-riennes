"""Audit indépendant, testable, des fichiers de sortie attendus."""
from pathlib import Path
import hashlib
import json


def md5_file(path, n=None):
    with open(path, 'rb') as f:
        digest = hashlib.md5(f.read()).hexdigest()
    return digest[:n] if n else digest


def verifier_manifestes(out_dir, manifest_path, attendus, code_dir, config_path,
                        exiger_execution_unique=True):
    out = Path(out_dir); src = Path(code_dir)
    latest = {}
    errors = []
    if not Path(manifest_path).is_file():
        return ["Manifeste absent"]
    for raw in Path(manifest_path).read_text(encoding='utf-8').splitlines():
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
            latest[rec['fichier']] = rec
        except (KeyError, ValueError, TypeError):
            errors.append('Ligne de manifeste invalide')
    runs = set()
    for name in sorted(attendus):
        dest = out / name
        rec = latest.get(name)
        if not dest.is_file() or rec is None:
            errors.append(f"Sortie manquante ou non tracée : {name}")
            continue
        runs.add(rec.get('run_id'))
        producer = src / str(rec.get('script', ''))
        if not producer.is_file():
            errors.append(f"Producteur introuvable : {name}")
        elif rec.get('empreinte_code') != md5_file(producer, 12):
            errors.append(f"Code modifié : {name}")
        if rec.get('empreinte_config') != md5_file(config_path, 12):
            errors.append(f"Configuration modifiée : {name}")
        if rec.get('empreinte_fichier') != md5_file(dest):
            errors.append(f"Contenu modifié : {name}")
    if None in runs or not runs:
        errors.append("Identifiant d’exécution absent pour une sortie attendue")
    elif exiger_execution_unique and len(runs) != 1:
        errors.append(f"Identifiants d'exécution incohérents : {sorted(str(x) for x in runs)}")
    return errors
