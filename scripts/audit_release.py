"""Exact-file release audit; no original inputs or secret values are printed."""
import hashlib
import json
import re
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    expected=json.loads((ROOT/'release-manifest.json').read_text())['files']
    candidates={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()
                and not any(x in p.relative_to(ROOT).parts for x in ('.git','__pycache__','.venv','runs'))}
    assert candidates==set(expected)|{'release-manifest.json'},'Unexpected or missing release file'
    patterns=[rb'sk-[A-Za-z0-9_-]{20,}',rb'ghp_[A-Za-z0-9]{20,}',rb'-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----',rb'[A-Za-z]:\\(?:Users|school|fyp)\\']
    for name,digest in expected.items():
        data=(ROOT/name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==digest,'Changed file: '+name
        if not name.endswith('.png'):
            for pattern in patterns:assert not re.search(pattern,data),'Sensitive-pattern match: '+name
    if (ROOT/'.git').exists():
        tracked=set(subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z']).decode().strip('\0').split('\0'))
        assert tracked==candidates,'Git index differs from approved file set'
    print('PASS: exact file inventory, hashes and common credential/path patterns')

if __name__=='__main__':main()
