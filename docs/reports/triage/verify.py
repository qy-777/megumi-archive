"""Recompute the sealed choice, empirical policy values and paired outcomes. Offline."""
import collections
import math
import os
from simulate import ROOT, csv, json, forecast, evaluate, MODES, play, digest
from reproduce import direct, rebuild

def pair(a,b):
    """Exact McNemar on all discordant pairs, descriptive only."""
    wins=sum(x and not y for x,y in zip(a,b))
    losses=sum(y and not x for x,y in zip(a,b))
    n=wins+losses
    return wins,losses,min(1,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)

def main():
    os.chdir(ROOT)
    assert digest('lock.json')=='ad87c1418c978592eed84e23e7d3a7f94bf2f765380eaa7e6fc5a34187b87671'
    cfg=json.loads((ROOT/'lock.json').read_text())
    assert forecast()==cfg
    cal,test=[list(csv.DictReader(open(p+'.csv'))) for p in ['cal','test']]
    assert len(cal)==40 and len(test)==70 and len({r['idx'] for r in cal+test})==110
    assert not any(r['idx']=='98' for r in cal+test)
    tables=evaluate(test)
    independent=rebuild(ROOT)
    assert independent['test']==tables
    assert independent['calibration']==cfg['calibration']
    assert independent['rule']==cfg['rule']
    # Change the hidden grading labels without changing any model observation.
    # Neither seat may infer correctness or change a request from these labels.
    for r in test:
        swapped={k:({'error':'correct','correct':'error'}.get(v,v) if k.endswith('_outcome') else v)
                 for k,v in r.items()}
        for m in MODES:
            assert play(r,(m,m),trace=True)==play(swapped,(m,m),trace=True)
    primary=cfg['rule']
    assert primary=='ask_tag/short'
    supported_rows=[r for r in test if r['flag']=='supported']
    assert (len(supported_rows),sum(r['original']=='0' for r in supported_rows))==(29,14)
    assert round(100*(1-cfg['calibration'][primary]['tokens']/cfg['calibration']['full/full']['tokens']),1)==34.4
    assert round(100*(1-tables[primary]['tokens']/tables['full/full']['tokens']),1)==35.1
    keys=list(dict.fromkeys([a+'/'+a for a in MODES]+[primary]))
    for k in keys: print(k,tables[k])
    for k in ['full/full',cfg['static']]:
        a,b=tables[primary],tables[k]
        print('vs',k,'pass',a['correct']>=b['correct'] and a['error']<=b['error'] and a['tokens']<b['tokens'])
        print('correct, error (favours locked, favours baseline, p)',
             pair(*[[direct(r,key)[0] for r in test]for key in [primary,k]]),
             pair(*[[direct(r,key)[1] for r in test]for key in [k,primary]]))
    for d in (cal,test,cal+test):
        print(len(d),'original correct',sum(int(r['original']) for r in d),'invalid',
            [sum(int(r[v])for r in d) for v in ['invalid_relay','short_invalid','tag_invalid','full_invalid']])
        print('flag, original',collections.Counter((r['flag'],r['original']) for r in d))
        print('relay hedges',collections.Counter((r['hedge'],r['note_hedge']) for r in d))
        print('actual collection in/out', [sum(int(r[a+'_'+k]) for r in d for a in ('relay','short','tag','full')) for k in ['in','out']])
    for a,b in [('short','tag'),('tag','full'),('short','full')]:
        print(a,b,collections.Counter((r[a+'_outcome'],r[b+'_outcome']) for r in test))
    for supported, expected in [(True, (5,2,[36],[59,99],2805)),
                                (False,(41,38,[77],[60,100],45509))]:
        group=[r for r in test if r['tag_request']=='1' and (r['flag']=='supported')==supported]
        assert all(r['tag_outcome']=='hold' for r in group)
        per_result={s:sorted(int(r['idx']) for r in group if r['full_outcome']==s)
                    for s in ('hold','correct','error')}
        extra=sum(int(r['full_in'])+int(r['full_out']) for r in group)
        assert (len(group),len(per_result['hold']),per_result['correct'],per_result['error'],extra)==expected
        print('Supported' if supported else 'Uncertain/conflict',len(group),'requests',extra,'tokens',per_result)
    print('flagged -> retained wrong',collections.Counter((a,r['flag'])for r in test for a in ['short','tag','full']
       if r[a+'_kept']=='1' and r[a+'_outcome']=='error'))
    print('All checks passed.')

if __name__=='__main__':main()
