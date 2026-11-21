"""Publish a pipeline failure receipt without losing the original exit status."""
from pathlib import Path
import json,sys


def main():
    run=Path(sys.argv[1]);code=int(sys.argv[2])
    path=run/'FAILED.json';temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(status='FAILED',exit_code=code)))
    temporary.replace(path)

if __name__=='__main__':main()
