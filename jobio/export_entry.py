"""Staged-export rank entry with the exact original frozen asset identities."""
import runpy,sys
from jobio.rank import setup
setup()
path=sys.argv[1];sys.argv=sys.argv[1:]
runpy.run_path(path,run_name='__main__')
