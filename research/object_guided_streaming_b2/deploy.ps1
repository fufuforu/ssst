#Requires -Version 7.0
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$remoteRoot = '/space/mawb/object_guided_streaming_b2_20261126'
$ssh = 'C:\Windows\System32\OpenSSH\ssh.exe'
$scp = 'C:\Windows\System32\OpenSSH\scp.exe'
$available = & $ssh -o BatchMode=yes -o ClearAllForwardings=yes mawb@192.168.1.240 'df -B1 --output=avail /space/mawb | tail -n 1'
if ($LASTEXITCODE -ne 0) { throw 'Could not check remote free space' }
if ([long]$available.Trim() -lt 40GB) { throw "Need at least 40 GiB free before deployment and GPU checkpoints; currently $available bytes. No old files have been deleted." }
$archive = Join-Path (Split-Path $root -Parent) 'object_guided_streaming_b2_source.zip'
$items = @("$root/b2", "$root/streaming_v1", "$root/tests", "$root/config.json", "$root/prepare_jobs.py", "$root/submit_formal.py", "$root/tensorboard_service.py", "$root/IMPLEMENTATION_ZH.md", "$root/CPU_TESTS.json", "$root/CPU_TESTS.log")
Compress-Archive -Path $items -DestinationPath $archive -Force
& $scp -o BatchMode=yes $archive "mawb@192.168.1.240:$remoteRoot/source.zip"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed; do not run partial source' }
$remote = "cd $remoteRoot && unzip -q -o source.zip && cp /space/mawb/streaming_tokenscene3d_v1_all_admission_20261125/sequence_manifest.json sequence_manifest.json && OMP_NUM_THREADS=2 /space/mawb/anaconda3/envs/tokengs/bin/python prepare_jobs.py && sha256sum --check SOURCE_SHA256SUMS"
& $ssh -o BatchMode=yes -o ClearAllForwardings=yes mawb@192.168.1.240 $remote
if ($LASTEXITCODE -ne 0) { throw 'Remote preparation failed; no GPU job has been submitted' }
Write-Output 'Source deployed and scripts prepared. GPU preflight, four-rank short training and formal submission remain separate gated actions.'
