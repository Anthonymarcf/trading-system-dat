#!/usr/bin/env python3
"""Escribe PROCEDENCIA.json: que ejecucion, que commit y que entorno produjeron estos archivos."""
import json, os, platform, sys
from datetime import datetime, timezone
out, kind = sys.argv[1], sys.argv[2]
extra = dict(a.split('=', 1) for a in sys.argv[3:])
e = os.environ
doc = {'tipo': kind, 'generado_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
       'repositorio': e.get('GITHUB_REPOSITORY'), 'commit_codigo': e.get('GITHUB_SHA'),
       'workflow': e.get('GITHUB_WORKFLOW'), 'run_id': e.get('GITHUB_RUN_ID'), 'run_attempt': e.get('GITHUB_RUN_ATTEMPT'),
       'run_url': f"{e.get('GITHUB_SERVER_URL')}/{e.get('GITHUB_REPOSITORY')}/actions/runs/{e.get('GITHUB_RUN_ID')}",
       'disparado_por': e.get('GITHUB_EVENT_NAME'), 'runner': e.get('ImageOS', '') + ' ' + e.get('ImageVersion', ''),
       'python': platform.python_version(),
       'dependencias': open('/tmp/pip_freeze.txt').read().split() if os.path.exists('/tmp/pip_freeze.txt') else [],
       'datos_inventados_o_rellenados': False, 'uso': 'apoyo de analisis; no son senales de trading', **extra}
json.dump(doc, open(out, 'w'), indent=2, ensure_ascii=False)
