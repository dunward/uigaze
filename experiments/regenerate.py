"""Entry point for the unified revision evaluation.

Human/model maps, prior definitions, and AUC must use one protocol. Historical
implementations are preserved under results/revision/protocol_v1_sources/.
Run this script or reanalyze_full.py; output defaults to results/revision/full_v2.
No model API client is imported and results/full is read only.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.reanalyze_full import main

if __name__ == "__main__":
    main()
