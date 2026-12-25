from pathlib import Path
import gzip
def data(p):return gzip.open(p).read() if p.suffix=='.gz' else p.read_bytes()
for p in Path('reference').rglob('*'):
 if p.is_file():
  q=p.relative_to('reference')
  assert data(p)==data(q),q
  print(q,'matched')
