from pathlib import Path
from types import SimpleNamespace
import splice_search

if __name__ == '__main__':
    splice_search.WORK=Path('autoresearch/temp2/large_splice')
    args=dict(source=Path('submissions/submission_8.csv'), limit=1, workers=1, candidates=16, sample=70, iterations=1100, seed=620241)
    splice_search.main(SimpleNamespace(**args,min_n=730,max_n=730,label='n730'))
