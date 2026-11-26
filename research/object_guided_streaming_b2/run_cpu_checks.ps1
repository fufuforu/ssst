$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$runner = @'
import ast,base64,io,zipfile,sys,importlib.abc,importlib.util,unittest
sys.dont_write_bytecode=True
z=zipfile.ZipFile(io.BytesIO(base64.b64decode(sys.stdin.read())))
sources={n:z.read(n) for n in z.namelist() if n.endswith('.py')}
for name,source in sources.items():ast.parse(source,filename=name)
class MemorySource(importlib.abc.MetaPathFinder,importlib.abc.Loader):
 def find_spec(self,fullname,path=None,target=None):
  stem=fullname.replace('.','/')
  if stem+'.py' in sources or stem+'/__init__.py' in sources or any(n.startswith(stem+'/') for n in sources):return importlib.util.spec_from_loader(fullname,self,is_package=stem+'.py' not in sources)
 def create_module(self,spec):return None
 def exec_module(self,module):
  stem=module.__name__.replace('.','/');filename=stem+'.py' if stem+'.py' in sources else stem+'/__init__.py';module.__file__='memory://'+filename
  if filename in sources:exec(compile(sources[filename],module.__file__,'exec'),module.__dict__)
sys.meta_path.insert(0,MemorySource())
names=[n[:-3].replace('/','.') for n in sources if n.startswith('tests/test_')]
suite=unittest.TestLoader().loadTestsFromNames(names)
result=unittest.TextTestRunner(verbosity=2).run(suite)
assert result.testsRun>=14, 'Test discovery did not find the expected tests'
sys.exit(not result.wasSuccessful())
'@
Compress-Archive -Path "$root/b2","$root/streaming_v1","$root/tests","$root/*.py" -DestinationPath "$root/cpu_test_source.zip" -Force
$zip = [Convert]::ToBase64String([IO.File]::ReadAllBytes("$root/cpu_test_source.zip"))
$payload = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($runner)) + "`n" + $zip
Set-Content -LiteralPath "$root/test_payload.b64" -Value $payload
Get-Content "$root/test_payload.b64" | & 'C:\Windows\System32\OpenSSH\ssh.exe' -o BatchMode=yes -o ClearAllForwardings=yes mawb@192.168.1.240 'OMP_NUM_THREADS=2 /space/mawb/anaconda3/envs/tokengs/bin/python -c "import sys,base64;exec(base64.b64decode(sys.stdin.readline()))"' 2>&1 | Tee-Object -FilePath "$root/CPU_TESTS.log"
$testExit = $LASTEXITCODE
$countMatch=[regex]::Match((Get-Content "$root/CPU_TESTS.log" -Raw),'Ran (\d+) tests')
@{ status = $(if ($testExit -eq 0) { 'PASSED' } else { 'FAILED' }); returncode=$testExit; tests_run=$(if($countMatch.Success){[int]$countMatch.Groups[1].Value}else{0}); scope='In-memory CPU tests including two-process Gloo; compact model fixtures, actual admission/objects/loss/state code; production CUDA unverified' } | ConvertTo-Json | Set-Content "$root/CPU_TESTS.json"
exit $testExit
