import hashlib,multiprocessing,os,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
from b2.asset_verification import cached_sha,canonical_path


def read_digest(args):return cached_sha(*args)


class AssetVerificationTests(unittest.TestCase):
    def test_mount_aliases_share_canonical_identity(self):
        with patch('pathlib.Path.resolve',lambda p:p):
            self.assertEqual(canonical_path('/datapool/blocks/weights.pt'),canonical_path('/space/blocks/weights.pt'))
            self.assertEqual(canonical_path('/datapool/mawb/run'),'/space/mawb/run')
            self.assertEqual(canonical_path('/datapool_other/weights'),'/datapool_other/weights')

    def test_concurrent_readers_and_modified_asset(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);asset=root/'weights';cache=root/'cache'
            asset.write_bytes(b'first version');old=asset.stat()
            with multiprocessing.get_context('fork').Pool(4) as pool:
                values=pool.map(read_digest,[(asset,cache)]*4)
            self.assertEqual(values,[hashlib.sha256(b'first version').hexdigest()]*4)
            self.assertEqual(len(list(cache.glob('*.json'))),1)
            with patch('fcntl.flock',side_effect=AssertionError('Hot cache must not acquire a filesystem lock')):
                self.assertEqual(cached_sha(asset,cache),values[0])
            asset.write_bytes(b'other version')
            os.utime(asset,ns=(old.st_atime_ns,old.st_mtime_ns))
            self.assertEqual(cached_sha(asset,cache),hashlib.sha256(b'other version').hexdigest())


if __name__=='__main__':unittest.main()
