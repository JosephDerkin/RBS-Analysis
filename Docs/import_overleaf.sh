#!/bin/bash
# Bring an Overleaf project back into this folder.
# In Overleaf: Menu > Download > Source  (gives e.g. ~/Downloads/rbs.zip)
#   ./import_overleaf.sh ~/Downloads/rbs.zip
# Copies the .tex and image files from the zip (any folder level) into Docs/,
# overwriting the versions here, then shows what changed. Commit with git.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -f "$1" ] || { echo "usage: ./import_overleaf.sh path/to/overleaf.zip" >&2; exit 1; }
for py in python3 python; do command -v $py > /dev/null && break; done
$py -c "
import sys, zipfile, os
with zipfile.ZipFile(sys.argv[1]) as z:
    for info in z.infolist():
        name = os.path.basename(info.filename)
        if name and name.endswith(('.tex', '.bib', '.png', '.pdf', '.jpg')) and not name.startswith('.'):
            if name == 'output.pdf':
                continue
            with open(name, 'wb') as out:
                out.write(z.read(info))
            print('updated', name)
" "$1"
git status --short .
