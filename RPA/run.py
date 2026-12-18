"""Run one RPA task using a Forge project and the shared MoirePT solver."""
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.workflow import cli
    cli('rpa')
