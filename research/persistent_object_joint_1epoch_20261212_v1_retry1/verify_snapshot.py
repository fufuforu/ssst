"""Verify sealed source before any GPU or summary work."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    seal=json.loads((ROOT/'CODE_SNAPSHOT.json').read_text())
    for name,expected in seal['files'].items():
        path=ROOT/name
        assert not path.is_symlink() and path.is_file(),name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,name+' changed after sealing'
    print('Source snapshot verified:',len(seal['files']),'files')
if __name__=='__main__':main()
