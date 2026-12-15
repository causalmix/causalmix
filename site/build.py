"""Render an offline benchmark page from aggregate results and an original toy system."""
from pathlib import Path
from statistics import mean
import json
import sys
from causalmix import report, score
from causalmix.evaluate import edit_metrics

HERE = Path(__file__).resolve().parent
NODES = ['Sun', 'Timer', 'Heat', 'Pump', 'Water', 'Growth']
EDGES = [(1, 3), (2, 3), (0, 2), (3, 4), (2, 5), (4, 5), (0, 5)]


def toy():
    def edges(mask):
        return [[NODES[a], NODES[b]] for i, (a, b) in enumerate(EDGES) if mask & (1 << i)]
    before = dict(nodes=NODES, directed_edges=edges(126))
    after = dict(nodes=NODES, directed_edges=edges(125))
    metrics = []
    for mask in range(128):
        pred = report(NODES, edges(mask), 'Demo')
        edit = edit_metrics(pred, before, after)
        metrics.append([round(score(pred, after)['directed_f1']*100, 1),
                        edit['introduced_recall'], edit['obsolete_retention']])
    return dict(names=NODES, edges=EDGES, metrics=metrics)


def results(root):
    rows = list(map(json.loads, (root/'paper/model_scores.jsonl').read_text().splitlines()))
    methods = sorted({r['model'] for r in rows})
    full = {m:{r['graph']:r for r in rows if r['model']==m and r['status']=='complete'
               and (r['N'], r['M'])==(500,32)} for m in methods}
    gies = {r['graph']:r['gies'] for r in map(json.loads,(root/'paper/results.jsonl').read_text().splitlines())
            if r['gies'] is not None}
    boards = []
    for cohort, size in [(methods,8), (['gpt-6-astra','gpt-6-luna'],21)]:
        graphs = sorted(set.intersection(*(set(full[m]) for m in cohort)))
        if len(graphs)!=size or not set(graphs)<=gies.keys():
            raise ValueError('Unexpected shared graph set')
        board = []
        for m in cohort:
            cells = [full[m][g] for g in graphs]
            if any(r['responses']!=3 for r in cells):
                raise ValueError('Incomplete graph')
            name = m.split('/')[-1].replace('gpt-6-astra','GPT-6-Astra').replace('gpt-6-luna','GPT-6-Luna')
            board.append([name,mean(r['directed_f1'] for r in cells),
                          f"{sum(r['valid'] for r in cells)}/{size*3}"])
        board.append(['GIES',mean(gies[g] for g in graphs),None])
        boards.append(sorted(board,key=lambda row:-row[1]))
    refs = json.loads((root/'references/hc_bic_lite.json').read_text())['conditions']
    boards.append([['HC-BIC · '+w,refs[w+'/original/tables/combined/raw']['directed_f1'],None]
                   for w in ('original','modified')])
    return boards


if __name__=='__main__':
    payload = json.dumps(dict(toy=toy(),boards=results(Path(sys.argv[1]))),allow_nan=False).replace('<',r'\u003c')
    Path(sys.argv[2]).write_text((HERE/'page.template').read_text().replace('__PAYLOAD__',payload))
