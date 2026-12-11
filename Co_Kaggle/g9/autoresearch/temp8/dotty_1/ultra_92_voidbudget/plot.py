"""Generate a diagnostic image of area distribution; no score or fit."""
import argparse
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from .tri import baseread
from .voidbudget import U, wn, DON

def printplot(P,out):
    fig, axs=plt.subplots(1,2,figsize=(12,6.75),constrained_layout=True)
    subtitles={90:'S13: 90 tiles, strict side 10 gate',89:'S13: 89 tiles, side 9.980 gate'}
    im=None
    for ax,n in zip(axs,[90,89]):
        D=np.load(P/f'n{n}.npz');h,T,arc=baseread(P/f'n{n}.in')
        org=float(D['origin']);step=float(D['step']);G=D['density'].shape[0]
        lo,hi=D['box']
        arr=D['density']/(1e8*step*step)
        im=ax.imshow(arr,extent=(org,org+step*G,org,org+step*G),interpolation='nearest',origin='lower',
                       cmap='magma',vmin=0,vmax=1)
        shape=[]
        for x,y,t in T:
            a,b,d=wn(t)
            shape.append([(x/U+DON/(2*U*d)*(i*a-j*b),y/U+DON/(2*U*d)*(i*b+j*a))
                         for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        ax.add_collection(PolyCollection(shape,facecolors='none',edgecolors='#a8a8c9',linewidths=.35,alpha=.7))
        for k in range(1,4):
            q=org+step*int(np.ceil(G*k/4))
            ax.axvline(q,ls=':',lw=.65,c='#86b7d5');ax.axhline(q,ls=':',lw=.65,c='#86b7d5')
        ax.set_title(subtitles[n]);ax.set_aspect('equal');ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='x (tile sides)',ylabel='y (tile sides)')
    fig.suptitle("Empty area is distributed across narrow seams",fontsize=17,fontweight="bold")
    C=fig.colorbar(im,ax=axs,shrink=.72,pad=.02)
    C.set_label('Conservative vacant fraction per raster cell')
    fig.supxlabel('Optimistic common-translation wall envelopes; apparent empty area is not insertion capacity.',fontsize=9)
    fig.savefig(out,dpi=160)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("primary",type=Path);a.add_argument("output",type=Path)
    p=a.parse_args();printplot(p.primary,p.output)
if __name__=='__main__':main()
