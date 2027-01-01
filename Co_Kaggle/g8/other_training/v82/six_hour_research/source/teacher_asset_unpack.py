import base64 as _v82_asset_b64,lzma as _v82_asset_lzma
def _v82_unpack_teacher(encoded,lengths):
 buf=_v82_asset_lzma.decompress(_v82_asset_b64.b85decode(encoded));offset=0;forests=[]
 def take(n,dt):
  nonlocal offset
  a=np.frombuffer(buf,dtype=dt,count=n,offset=offset).copy();offset+=n*np.dtype(dt).itemsize
  return a
 for sizes in lengths:
  trees=[]
  for n in sizes:
   leaf=np.unpackbits(take((n+7)//8,'u1'),bitorder='little')[:n].astype(bool)
   ni=int((~leaf).sum());nl=int(leaf.sum());ix=np.flatnonzero(~leaf)
   f=np.full(n,-2,int);th=np.full(n,-2.,float);left=np.full(n,-1,int);right=np.full(n,-1,int);value=np.zeros(n,float)
   f[ix]=take(ni,'u1');th[ix]=take(ni,'<f8');left[ix]=ix+1;right[ix]=ix+take(ni,'<u2');value[leaf]=take(nl,'<i4').astype(float)/1e7
   trees.append(dict(feature=f,threshold=th,left=left,right=right,value=value))
  forests.append(trees)
 assert offset==len(buf)
 return forests
_v82_room_trees,_v82_ahu_trees=_v82_unpack_teacher(_v82_teacher_binary,_v82_teacher_lengths)
TEACHER_MODELS=(PortableForest(_v82_room_trees),PortableForest(_v82_ahu_trees),_v82_teacher_meta)
del _v82_teacher_binary,_v82_teacher_lengths,_v82_room_trees,_v82_ahu_trees,_v82_teacher_meta
