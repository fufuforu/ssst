"""Read-only source seal verification; abort a job if its implementation changed."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
for row in json.loads((root/'CODE_SNAPSHOT.json').read_text())['files']:
    assert hashlib.sha256((root/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
print('Source snapshot hashes verified')
