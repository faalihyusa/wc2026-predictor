"""
Entry-point wrapper — run from the project root:
    conda run -n worldcup_project python train.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
exec(open(os.path.join(os.path.dirname(__file__), "model", "train.py")).read())
