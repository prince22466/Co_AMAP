"""Finite samples and an arbitrarily small assignment cost do not certify packing."""
import csv,math,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
def need(o,msg):
 if not o:raise ValueError(msg)
def main():
 k=6;e=F(1,10000);q=[(F(1,2),F(1,2)),(F(3,2)-e,F(1,2))]
 grid=[(F(2*i+1,2*k),F(2*j+1,2*k))for i in range(2*k)for j in range(k)]
 pts=[(x-F(1,2)+F(2*i+1,2*k),y-F(1,2)+F(2*j+1,2*k))for x,y in q for i in range(k)for j in range(k)]
 # Even checking if material samples lie in the other polygon would miss this.
 need(all(not(abs(x-q[1-b][0])<F(1,2)and abs(y-q[1-b][1])<F(1,2))for b in range(2)for x,y in pts[b*k*k:(b+1)*k*k]),'sample detected clash unexpectedly')
 z=cdist(np.array(pts,float),np.array(grid,float),'sqeuclidean');ii,jj=linear_sum_assignment(z);cost=sum((pts[i][0]-grid[j][0])**2+(pts[i][1]-grid[j][1])**2 for i,j in zip(ii,jj))/len(pts);need(cost==e*e/2 and len(set(jj))==len(pts),'wrong injection')
 r=[dict(square_id=str(i),x=str(float(x)),y=str(float(y)),angle='0')for i,(x,y)in enumerate(q)];_,_,side,msg=metric(2,r);need(msg!='ok','validator accepted overlap')
 return dict(samples=len(pts),unique_assigned_sites=len(jj),strip_overlap=str(e),mean_squared_injective_work=str(cost),v20_reject_reason=msg)
if __name__=='__main__':print(json.dumps(main(),indent=2))
