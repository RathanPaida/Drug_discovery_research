"""Fit a critic with independent calibration and matching applicability.

Export performs CPU training; historical stack OOF files are not calibration data.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tnk1.context import Ctx
from tnk1.zoo.production import save_bundle


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config')
    ap.add_argument('--version', default='v3')
    ap.add_argument('--backend', choices=['selected', 'zoo', 'zoo_stack'], default='selected')
    a = ap.parse_args()
    C = Ctx(a.config, a.version, 'cpu')
    print(save_bundle(C, a.backend))


if __name__ == '__main__':
    main()
