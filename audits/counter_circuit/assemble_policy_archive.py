"""Verify and combine the recorded policy trajectory archive parts."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / 'trajectories'
    manifest = json.loads((source / 'manifest.json').read_text())
    expected = {row['member']: row for row in manifest['members']}
    if len(expected) != len(manifest['members']):
        raise ValueError('Duplicate manifest members')
    if args.output.exists():
        raise FileExistsError(args.output)
    seen = set()
    try:
        with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_DEFLATED) as target:
            for part in manifest['parts']:
                path = source / part['file']
                if hashlib.sha256(path.read_bytes()).hexdigest() != part['sha256']:
                    raise ValueError(f'Archive checksum mismatch: {path.name}')
                with zipfile.ZipFile(path) as archive:
                    for info in archive.infolist():
                        name = info.filename
                        member = PurePosixPath(name)
                        if member.is_absolute() or '..' in member.parts or name in seen:
                            raise ValueError(f'Unsafe or repeated member: {name}')
                        record = expected[name]
                        data = archive.read(info)
                        if (record['part'] != part['file'] or len(data) != record['bytes']
                                or hashlib.sha256(data).hexdigest() != record['sha256']):
                            raise ValueError(f'Member checksum mismatch: {name}')
                        target.writestr(info, data)
                        seen.add(name)
            if seen != set(expected):
                raise ValueError('Missing archive members')
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise
    print(f'Verified and assembled {len(seen)} members into {args.output}')


if __name__ == '__main__':
    main()
