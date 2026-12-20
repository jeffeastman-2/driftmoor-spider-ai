from concurrent.futures import ProcessPoolExecutor
from cavern import *
def batch(pool,n):
    out=ROOT/'train'/f'b{n:02d}'
    out.mkdir(parents=True,exist_ok=True)
    model=ORIG if n<=1 else out.parent/f'b{n-1:02d}/gru.pt'
    jobs=[(out,model,81000+n*10+i,500,True,True) for i in range(8)]
    for row in pool.map(simulate,[j for j in jobs if not (out/str(j[2])/'summary.json').exists()]):
        print(n,row,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        for n in [0,1]:batch(pool,n)
