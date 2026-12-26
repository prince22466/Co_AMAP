from pathlib import Path
import sys
base=Path(sys.argv[1]);sys.argv=sys.argv[1:];s=base.read_text();q=s.replace('from census import Census','from cold_balance import Census');assert q!=s
exec(compile(q,str(base),'exec'),{'__file__':str(base),'__name__':'__main__'})
