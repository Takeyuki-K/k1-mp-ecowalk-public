"""evw5.py EVAL_SCRIPT args : run an eval script with the stage-5 tcatch patch installed."""
import os, sys, runpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tcatch; tcatch.install()
scr = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(scr, run_name='__main__')
