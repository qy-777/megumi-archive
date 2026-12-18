"""Prepare the disjoint trace subset. External files and credentials stay outside Git."""
import hashlib
import json
import re
import string
from pathlib import Path

MAST = "d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f"
GAIA = "719779667afdc2b0e4f2cfcf59c232b9ef0a2f910ffa67e252497ed067ff2f30"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def matches(answer, ref):
    """GAIA-style comparison for a number, list or free text."""
    def equal(a, b, punct):
        try:
            value = float(b)
        except ValueError:
            def normalize(v):
                v = ''.join(v.lower().split())
                return v.translate(str.maketrans('', '', string.punctuation)) if punct else v
            return normalize(a) == normalize(b)
        try:
            return float(a.translate(str.maketrans('', '', '$%,'))) == value
        except ValueError:
            return False
    if re.search('[,;]', ref):
        a, b = re.split('[,;]', answer), re.split('[,;]', ref)
        return len(a) == len(b) and all(equal(i, j, False) for i, j in zip(a, b))
    return equal(answer, ref, True)


def cases():
    import pyarrow.parquet as pq
    import unicodedata
    def compact(q):
        return ''.join(unicodedata.normalize('NFKC', q).casefold().split())
    assert digest('mast.json') == MAST and digest('answers.parquet') == GAIA
    refs = pq.read_table('answers.parquet').to_pylist()
    pool = []
    for row in json.loads(Path('mast.json').read_bytes()):
        if row['trace']['key'] != 'Magentic_One_GPT4o':
            continue
        blocks = re.split(r'^---------- (.+?) ----------\s*$', row['trace']['trajectory'], flags=re.M)
        turns = [(a, m.strip().split('SCENARIO.PY COMPLETE')[0].strip())
                 for a, m in zip(blocks[1::2], blocks[2::2])]
        found = [x for x in refs if compact(x['question']) in compact(turns[0][1])]
        assert len(found) == 1
        ref = found[0]
        workers = [i for i, (a, _) in enumerate(turns) if a not in ('user', 'MagenticOneOrchestrator')]
        if not workers or 'FINAL ANSWER:' not in turns[-1][1]:
            continue
        i = workers[-1]
        agent, evidence = turns[i]
        final = turns[-1][1].split('FINAL ANSWER:')[-1].strip()
        if agent == 'Assistant' or not final or len(final)>220 or len(evidence)>12000 or len(ref['question'])>1500:
            continue
        assert turns[i-1][0] == 'MagenticOneOrchestrator'
        pool.append(dict(id=row['trace_id'], key=ref['task_id'], role=agent, ref=ref['true_answer'],
                         q=ref['question'], answer=final, instruction=turns[i-1][1], source=evidence))
    assert len(pool) == len({c['key'] for c in pool}) == 110
    return sorted(pool, key=lambda c: hashlib.sha256(('handoff01/'+c['key']).encode()).hexdigest())
