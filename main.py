"""Project entry point. See README.md for setup and experiment commands."""
from tsbench.cli import main

if __name__ == '__main__':
    import sys
    if len(sys.argv)==1:
        raise SystemExit(main(['--help']))
    raise SystemExit(main())
