"""Simulated curves overlaid on the measured ones in Figs. 5 and 6.

Usage: python -m validation.sim_reference <output json>
"""
import sys, json, numpy as np
from xlayer import sim as xs
SPE=(0.0,0.25,0.5,1.0,2.0)
out={'sigma_pe':SPE,'csi_tpr_n300':[], 'proc_tpr_vs_b':None}
vals=np.zeros((5,len(SPE)))
for s in range(5):
    w=xs.World(s); rng=np.random.default_rng(5000+s)
    for i,e in enumerate(SPE):
        sc=w.csi_learned(300,e,rng); vals[s,i]=w.evaluate(sc,w.proc('shift',0,rng))['csi']['tpr']
out['csi_tpr_n300']=vals.mean(0).tolist()
bg=np.round(np.arange(0,4.01,0.25),2); pt=np.zeros((5,len(bg)))
fpr=[]
for s in range(5):
    w=xs.World(s); rng=np.random.default_rng(1+s); fpr.append(w.fpr['csi'])
    for k,b in enumerate(bg):
        sp=w.proc('shift',b,rng); ev=w.evaluate(w.cT,sp); pt[s,k]=ev['proc']['tpr']
out['bgrid']=bg.tolist(); out['proc_tpr_vs_b_mean_over_devices']=pt.mean(0).tolist(); out['csi_benign_fpr']=float(np.mean(fpr))
json.dump(out,open(sys.argv[1],'w'),indent=1); print(out)
