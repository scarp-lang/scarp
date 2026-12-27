#!/usr/bin/env python3
"""Verify every internal SHA-256, size, member path and ZIP CRC after extraction.

Does not access the network or call the Scarp compiler. This is a package
integrity check, NOT validation of the proposed Rust patch.
"""
import hashlib,json,sys,zipfile
from pathlib import Path,PurePosixPath

PREFIX='Scarp-Low-Level-Compiler-Engineering-Evidence/'

def main():
    if len(sys.argv)!=2:
        raise SystemExit('usage: python3 tools/validate_package.py /path/to/package.zip')
    path=Path(sys.argv[1]);n=0
    with zipfile.ZipFile(path) as z:
        bad=z.testzip()
        if bad:raise ValueError(f'ZIP CRC mismatch: {bad}')
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate ZIP paths')
        for name in names:
            pp=PurePosixPath(name)
            if not name.startswith(PREFIX) or pp.is_absolute() or '..' in pp.parts:
                raise ValueError(f'Unsafe archive path: {name!r}')
        sums=dict()
        for line in z.read(PREFIX+'SHA256SUMS').decode().splitlines():
            hash_,relative=line.split('  ',1)
            if relative in sums or not relative or PurePosixPath(relative).is_absolute() or '..' in PurePosixPath(relative).parts or '\\' in relative:
                raise ValueError('Duplicate or invalid manifest entry')
            sums[relative]=hash_
        manifest=json.loads(z.read(PREFIX+'MANIFEST.json'))
        expected={ent['path'] for ent in manifest['files']}
        assert len(expected)==manifest['file_count']==len(manifest['files'])
        assert set(sums)==expected|{'MANIFEST.json'},(set(sums)^expected)
        assert set(names)=={PREFIX+name for name in sums}|{PREFIX+'SHA256SUMS'}
        for item in manifest['files']:
            data=z.read(PREFIX+item['path'])
            digest=hashlib.sha256(data).hexdigest()
            if digest!=item['sha256'] or len(data)!=item['size_bytes']:
                raise ValueError(f'Manifest mismatch: {item["path"]}')
            if digest!=sums[item['path']]:
                raise ValueError(f'SHA256SUMS mismatch: {item["path"]}')
            n+=1
        if hashlib.sha256(z.read(PREFIX+'MANIFEST.json')).hexdigest()!=sums['MANIFEST.json']:
            raise ValueError('Manifest checksum mismatch')
    print(f'PASS ZIP CRC, safe paths, {n} member hashes and {path.stat().st_size} on-disk bytes')
if __name__=='__main__':main()
