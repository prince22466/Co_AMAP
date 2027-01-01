"""Portable tree evaluation; training and inference are deliberately separate."""
import numpy as np
class PortableForest:
 def __init__(self,trees):
  self.trees=[(np.asarray(t['feature'],int),np.asarray(t['threshold'],float),np.asarray(t['left'],int),np.asarray(t['right'],int),np.asarray(t['value'],float))for t in trees]
 def predict(self,X):
  X=np.asarray(X,float);y=np.zeros(len(X))
  for feat,th,left,right,val in self.trees:
   node=np.zeros(len(X),int)
   for _ in range(32):
    f=feat[node];ok=f>=0
    if not ok.any():break
    i=np.flatnonzero(ok);j=node[i];node[i]=np.where(X[i,f[i]]<=th[j],left[j],right[j])
   y+=val[node]
  return y/max(1,len(self.trees))
