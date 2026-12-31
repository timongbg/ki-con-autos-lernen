"""Gegenprobe zu studie4.py: andere Streuung der Anfangsgewichte (bisher 0,2), mit NEAT und ohne Lernen.

Start:  python messung_breit_start.py   -> messdaten/studie4_breit.csv
"""
import os,sys,csv,math,statistics as s
from multiprocessing import Pool
os.environ["SDL_VIDEODRIVER"]="dummy"; sys.path.insert(0,os.getcwd()); sys.argv=['x','--headless']
import neat, studie, studie4 as q
_alt=neat.Config
def breit(*a):
    c=_alt(*a); c.genome_config.weight_init_stdev=BREITE; c.genome_config.bias_init_stdev=BREITE; return c
def lauf(x):
    global BREITE
    BREITE,verfahren,name,seed=x; neat.Config=breit
    return BREITE,verfahren,name,(studie._lauf if verfahren=="neat" else q.ohne_lernen)((name,seed))[2]
if __name__=="__main__":
    namen=[f"studie4/{st}_{i:02d}" for st in q.STUFEN for i in range(1,26)]
    auf=[(w,v,n,1000*(j+1)+k) for w in (0.5,1.0,2.0) for v in ("neat","ohne") for j,n in enumerate(namen) for k in range(10)]
    with Pool(os.cpu_count(),maxtasksperchild=4) as p: z=p.map(lauf,auf,chunksize=1)
    with open("messdaten/studie4_breit.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["gewichte_streuung","verfahren","strecke","versuch_erste_runde"]); w.writerows(z)
    for b in (0.5,1.0,2.0):
        for vf in ("neat","ohne"):
            for st in q.STUFEN:
                je={}
                for bb,v2,n,v in z:
                    if bb==b and v2==vf and os.path.basename(n).rsplit("_",1)[0]==st: je.setdefault(n,[]).append(v or math.inf)
                a=[x for v in je.values() for x in v]
                print(b,vf,st,"Median",s.median([s.median(v) for v in je.values()]),"geloest",round(sum(x<math.inf for x in a)/len(a),2),"V1",round(sum(x==1 for x in a)/len(a),2))
