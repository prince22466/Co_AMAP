"""Oriented square faces in matched tile-local axes. No source geometry loaded here."""
import hashlib, itertools, json, time, sys, warnings
from pathlib import Path
from decimal import Decimal as DD
import numpy as np
from transfer_patch import serialize,verify

N=11
PAIRS=list(itertools.combinations(range(N),2))
def sha(b):return hashlib.sha256(b).hexdigest()
def half(a):return .5*(abs(np.cos(a))+abs(np.sin(a)))
def axes(a):
    c=np.cos(a);s=np.sin(a)
    return np.array([[c,s],[-s,c]])
def normal(tok,th):
    owner,axis,sign=tok
    return sign*axes(th[owner])[axis]
def face_gap(q,pair,tok):
    i,j=pair
    n=normal(tok,q[:,2])
    return float((q[i,:2]-q[j,:2])@n-.5-half(q[i,2]-q[j,2]))
def parent_face(q,pair):
    i,j=pair
    dx=q[i,:2]-q[j,:2]
    choices=[]
    for owner in (i,j):
        for k,r in enumerate(axes(q[owner,2])):
            p=float(r@dx)
            choices.append((abs(p),[owner,k,1 if p>=0 else -1]))
    return max(choices,key=lambda z:z[0])[1]
