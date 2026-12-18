"""Empirical MEGUMI routing model. No text, API keys or reference answers in policy inputs."""
from itertools import product
import csv
import json
from pathlib import Path
import sys
from sample import digest

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[2]))
from studio.engine.bindings import Bindings
from studio.engine.protocols import InfoSet, ResourceVec
from studio.engine.kernel import run

# If the relay claims support / otherwise. No inference of the unseen reference answer.
MODES=('short','tag','full','ask_short','ask_tag')
ROUTES=list(product(MODES,repeat=2))


def play(row,route,trace=False):
    def info(H,i,t):
        if i==0:
            material=(row['flag'],) if t==0 else ()
        elif t==1:
            material=(H[0].observations[0,1],)
        else:
            material=()
        return InfoSet(material,i,t)

    def choose(view,mask,ctx):
        if view.actor==0:
            action=route[int(view.observations[0]!='supported')]
        else:
            # The recipient never sees labels 'correct'/'error' or a hidden flag.
            decision,ask=view.observations[0]
            action='pull' if ask and mask['pull'] else decision
        assert mask[action]
        return {action:1.0}

    def channel(packet,H,actions,shock,i,j,layer,rng):
        a=actions[i]
        if layer=='out':
            # Replay empirical expression. Raw note and answer are kept local.
            packet=(row['note_hedge'],row['flag'])
        if layer=='base':
            packet=(a.removeprefix('ask_'),packet[0],None if a.endswith('short') else packet[1])
        if layer=='in':
            arm=packet[0]
            result='hold' if row[arm+'_outcome']=='hold' else 'submit'
            packet=(result,int(row[arm+'_request']) if a.startswith('ask_') else 0)
        return {packet:1.}

    cost={s:ResourceVec((1,0)) for s in MODES}
    cost.update(submit=ResourceVec((0,0)),hold=ResourceVec((0,0)),pull=ResourceVec((1,1)))
    b=Bindings.standard(actions=tuple(cost),actors=(0,1),pairs=((0,1),),rounds=2,resource_dim=2,
       cost_table=cost,discovery_p={(0,1):1.},values={},value=lambda *args: 'archived_source',
       active_actors=lambda c:(c.t,),info=info,channel=channel,policy=choose,
       meta={'actor_budgets':{0:(1,0),1:(1,1)},'actor_spaces':{0:MODES,1:('submit','hold','pull')}})
    H=run(b,seed=20381)
    first=H[0].actions[0].removeprefix('ask_')
    pull=H[1].actions[1]=='pull'
    assert H[1].budgets[1].values[1]==1-int(pull)
    path=['relay',first]+(['full'] if pull else [])
    # Last step includes independent re-review after the requested packet. Reuse the
    # exact response to the full prompt, not a continuation of the short chat.
    answer=row[path[-1]+'_outcome']
    v=[int(answer==s) for s in ('correct','error','hold')]+[int(pull),len(path)]
    v.extend(sum(int(row[a+'_'+metric]) for a in path) for metric in ('in','out','ms'))
    if trace:return H
    return v


def evaluate(rows):
    out={}
    for route in ROUTES:
        vals=[play(row,route) for row in rows]
        x=dict(zip(('correct','error','hold','pull','calls','input','output','ms'),map(sum,zip(*vals))))
        x['tokens']=x['input']+x['output']
        assert x['correct']+x['error']+x['hold']==len(rows)
        out['/'.join(route)]=x
    return out


def choose(table,keys):
    ref=table['full/full']
    feasible=[k for k in keys if table[k]['correct']>=ref['correct'] and table[k]['error']<=ref['error']]
    return min(feasible,key=lambda k:(table[k]['tokens'],k))


def forecast():
    table=evaluate(list(csv.DictReader(open('cal.csv'))))
    fixed=choose(table,[a+'/'+a for a in MODES])
    winner=choose(table,table)
    return dict(hashes={p:digest(ROOT/p if p.endswith('.py') else p)
                        for p in ['sample.py','collect.py','simulate.py','cal.csv']},
                rule=winner,static=fixed,calibration=table)


if __name__=='__main__':
    x=forecast()
    if Path('lock.json').exists():
        assert x==json.loads(Path('lock.json').read_text())
    else:
        assert not Path('test.csv').exists()
        Path('lock.json').write_bytes((json.dumps(x,sort_keys=True,indent=2)+'\n').encode())
    print('locked',digest('lock.json'),x['rule'],x['static'])
    for k in sorted(set([x['rule']]+[a+'/'+a for a in MODES])):
        print(k,x['calibration'][k])
