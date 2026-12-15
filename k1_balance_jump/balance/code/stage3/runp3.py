"""runp2.py SCRIPT args : runp (straight stand patch) + stage-2 catch patch (CAT=1)"""
import sys, os, runpy
B = '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code'
script = os.path.abspath(sys.argv[1]); sd = os.path.dirname(script)
for p in (B + "/f1base", B + "/f1learn", B + "/omni", sd, B + "/straight", B + "/stage2", B + "/stage3"): sys.path.insert(0, p)
import f1bal_env, k1env, k1env_eco, k1env_walk4, f1learn_env, f1omni_env
import sp; P = sp.patch(); print('stand pose knee', None if P is None else round(float(P[3] * 57.2958), 1), flush=True)
import bigstep; bigstep.install(); print('big', bigstep.ON, bigstep.VX, bigstep.VMIN, bigstep.ACCR, flush=True)
import catch; catch.install(); print('catch', catch.ON, catch.THR, catch.DIR, catch.DMAX, flush=True)
sys.path.insert(0, B + "/stage3"); import grfcap; grfcap.install(); print("grfcap", grfcap.ON, grfcap.LOG, flush=True)
sys.path.insert(0, B + "/stage3/crab"); sys.path.insert(0, B + "/stage3"); import crab; crab.install(); print("crab", crab.ON, flush=True)
import crosscatch; crosscatch.install(); print("crosscatch", crosscatch.ON, crosscatch.R, flush=True)
import legcol; legcol.install(); print("legcol", legcol.ON, flush=True)
import catchfix; catchfix.install(); print("catchfix", catchfix.ON, flush=True)
import sidetwo; sidetwo.install(); print("sidetwo", sidetwo.ON, sidetwo.SEP, flush=True)
import twostep; twostep.install(); print("twostep", twostep.ON, twostep.D, flush=True)
import sidecatch; sidecatch.install(); print("sidecatch", sidecatch.ON, flush=True)
import twophase; twophase.install(); print("twophase", twophase.ON, twophase.R, twophase.RATE, twophase.XMAX, flush=True)
import f1walk; f1walk.install(); print("f1walk", f1walk.ON, flush=True)
if os.environ.get('SKILL_OVR'):
    import omni_stack as _OS, torch as _T
    _lsd = _OS.OmniStack.load_state_dict
    def _lsd2(self, sd, strict=True):
        r = _lsd(self, sd, strict); self.om.load_state_dict(_T.load(os.environ['SKILL_OVR'], map_location='cpu')['model']); print('skill override', os.environ['SKILL_OVR'], flush=True); return r
    _OS.OmniStack.load_state_dict = _lsd2
import gfreeze; gfreeze.install(); print("gfreeze", gfreeze.ON, flush=True)
if os.environ.get('CAT_SKILL') and (os.environ.get('CAT_SKILL_SIDE') or os.environ.get('CAT_SKILL_BIG')):
    import catch2; catch2.install(); print('catch skills back/side/big', os.environ['CAT_SKILL'], os.environ.get('CAT_SKILL_SIDE'), os.environ.get('CAT_SKILL_BIG'), flush=True)
elif os.environ.get('CAT_SKILL'):
    import catchskill; catchskill.install_eval(os.environ['CAT_SKILL']); print('catch skill', os.environ['CAT_SKILL'], flush=True)
if os.environ.get("XT_RES"):
    import resskill; resskill.install_eval(os.environ["XT_RES"]); print("resskill", os.environ["XT_RES"], resskill.RS, flush=True)
sys.argv = sys.argv[1:]; os.chdir(sd)
runpy.run_path(script, run_name='__main__')
