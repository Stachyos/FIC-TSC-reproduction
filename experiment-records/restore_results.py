"""Copy the archived run records into this checkout's results directory."""

import filecmp
from pathlib import Path
from shutil import copyfile


def main():
    archive = Path(__file__).resolve().parent / 'runs'
    results = archive.parent.parent / 'results'
    copies = [(source, results / source.relative_to(archive))
              for source in sorted(archive.rglob('*')) if source.is_file()]

    for source, target in copies:
        if target.exists() and not (target.is_file() and filecmp.cmp(source, target, shallow=False)):
            raise SystemExit(f'Existing file differs: {target}. Use a clean results directory.')

    copied = 0
    for source, target in copies:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
            copied += 1

    print(f'Restored {copied} archive files to {results}')


if __name__ == '__main__':
    main()
