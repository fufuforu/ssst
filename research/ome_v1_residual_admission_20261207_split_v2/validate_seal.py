from pathlib import Path
import argparse,hashlib,json
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--suite',choices=['long','short'],required=True);a=p.parse_args()
for line in (R/'SOURCE_SHA256SUMS').read_text().splitlines():
 sha,name=line.split(None,1);path=R/name.strip();assert str(path.resolve()).startswith(str(R.resolve())+'/')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==sha,str(path)
assert json.loads((R/'CPU_VALIDATION.json').read_text())['passed']
assert json.loads((R/'ASSET_VALIDATION.json').read_text())['passed']
assert json.loads((R/'migration/COMPLETED_CASES.json').read_text())['old_job_cancel_command_succeeded']
assert not list((R/'run/gates'/a.suite).glob('*COMPLETE*')),'Refuse accidental rerun'
if a.suite=='short':assert not list((R/'run/short').glob('*.json'))
for row in json.loads((R/'migration/COMPLETED_CASES.json').read_text())['files']:
 assert hashlib.sha256((R/row['path']).read_bytes()).hexdigest()==row['sha256']
print('sealed split experiment and migration verified',a.suite,flush=True)
