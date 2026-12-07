#!/usr/bin/env python3
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from s6_common import binary_metrics, regression_metrics, stable_hash

def main():
    assert binary_metrics([0,0,1,1],[0.1,0.2,0.8,0.9])['auroc']==1.0
    r=regression_metrics([0,1,2],[0,1,2]); assert abs(r['pearson']-1)<1e-12 and abs(r['mae'])<1e-12
    assert stable_hash('x','salt'*8,'PAT')==stable_hash('x','salt'*8,'PAT')
    print('Synthetic utility tests passed.')
if __name__=='__main__': main()
