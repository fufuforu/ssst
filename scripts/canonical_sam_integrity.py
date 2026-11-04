"""Validate every pinned SAM payload, independently of the container checksum."""
from pathlib import Path
import hashlib
import json
import os
import tarfile


def verify_all_members(archive, manifest):
    entries = manifest['entries']
    seen = set()
    with open(archive, 'rb', buffering=4 * 1024 * 1024) as stream:
        for key, entry in sorted(entries.items(), key=lambda item: item[1]['offset']):
            offset, size = entry['offset'], entry['size']
            if not isinstance(offset, int) or not isinstance(size, int) or offset < 512 or size < 0:
                raise ValueError('Invalid canonical SAM member bounds: ' + key)
            stream.seek(offset - 512)
            header = tarfile.TarInfo.frombuf(stream.read(512), 'utf-8', 'strict')
            if header.name != key + '.pt' or header.size != size or not header.isfile():
                raise ValueError('Canonical SAM member header differs: ' + key)
            data = stream.read(size)
            if len(data) != size or hashlib.sha256(data).hexdigest() != entry['sha256']:
                raise ValueError('Canonical SAM member SHA differs: ' + key)
            seen.add(key)
    # The container may not contain extra or duplicate members absent from the index.
    with tarfile.open(archive, 'r:') as tar:
        actual = [(member.name, member.offset_data, member.size) for member in tar]
    expected = {(key + '.pt', entry['offset'], entry['size']) for key, entry in entries.items()}
    if len(actual) != len(entries) or set(actual) != expected or len(seen) != len(entries):
        raise ValueError('Canonical SAM archive coverage differs from the pinned index')
    return dict(status='PASSED',members_verified=len(seen),all_member_headers_and_payloads_verified=True)


def write_receipt(path, record):
    path = Path(path)
    temporary = path.with_suffix('.partial')
    with temporary.open('w') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    path.chmod(0o444)
