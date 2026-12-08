
# ---- experiments/ablation_study.py ----
import yaml
from pathlib import Path
from fatpr.evaluate import parser,evaluate

def ablation_study_main():
    p=parser(); p.set_defaults(output="outputs/ablation"); a=p.parse_args(); cfg=yaml.safe_load(open(a.config)); checkpoint=a.checkpoint or cfg['output']+'/model.pt'
    for value in ['none','risk','planning','memory','reasoning','verification']:
        evaluate(cfg,checkpoint,a.input,str(Path(a.output)/value),ablation=value,with_comet=not a.no_comet)


# ---- experiments/risk_threshold.py ----
import yaml
from pathlib import Path
from fatpr.evaluate import parser,evaluate

def risk_threshold_main():
    p=parser(); p.add_argument('--values',type=float,nargs='+',default=[0,.5,1,1.5,2]); a=p.parse_args(); cfg=yaml.safe_load(open(a.config)); checkpoint=a.checkpoint or cfg['output']+'/model.pt'
    for value in a.values:
        evaluate(cfg,checkpoint,a.input,str(Path(a.output)/str(value)),threshold=value,with_comet=not a.no_comet)


# ---- experiments/memory_size.py ----
import yaml
from pathlib import Path
from fatpr.evaluate import parser,evaluate

def memory_size_main():
    p=parser(); p.add_argument('--values',type=int,nargs='+',default=[1,3,5,10]); a=p.parse_args(); cfg=yaml.safe_load(open(a.config)); checkpoint=a.checkpoint or cfg['output']+'/model.pt'
    for value in a.values:
        evaluate(dict(cfg,top_k=value),checkpoint,a.input,str(Path(a.output)/str(value)),with_comet=not a.no_comet)


# ---- experiments/failure_analysis.py ----
import argparse,json
from collections import defaultdict
from fatpr.dataset import read_rows
from fatpr.modeling_fatpr import KEYS

def failure_analysis_analyze(rows,threshold=.5):
    groups=defaultdict(list)
    for r in rows:
        if 'failure' in r: groups[r['lang']].append(r)
    result={}
    for lang,items in groups.items():
        result[lang]={}
        for i,key in enumerate(KEYS):
            pairs=[(int(r['failure_probability'][i]>=threshold),r['failure'][i]) for r in items]
            tp=sum(p==y==1 for p,y in pairs); fp=sum(p==1 and y==0 for p,y in pairs); fn=sum(p==0 and y==1 for p,y in pairs)
            result[lang][key]={'n':len(pairs),'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'f1':2*tp/max(1,2*tp+fp+fn)}
    return result

def failure_analysis_main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--threshold',type=float,default=.5); a=p.parse_args(); print(json.dumps(failure_analysis_analyze(read_rows(a.input),a.threshold),indent=2))


# ---- experiments/verification_analysis.py ----
import argparse,json
from collections import defaultdict
from fatpr.dataset import read_rows
from fatpr.modeling_fatpr import KEYS

def verification_analysis_analyze(rows):
    groups=defaultdict(list)
    for r in rows:
        if r.get('verification') is not None: groups[r['lang']].append(r)
    return {lang:{key:{'mean_probability':sum(r['verification'][i] for r in items)/len(items),'n':len(items)} for i,key in enumerate(KEYS)} for lang,items in groups.items()}

def verification_analysis_main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); a=p.parse_args(); print(json.dumps(verification_analysis_analyze(read_rows(a.input)),indent=2))


# ---- experiments/efficiency_analysis.py ----
import argparse,json,time,statistics,yaml,torch
from fatpr.inference import load
from fatpr.dataset import PlanMemory
from fatpr.dataset import read_rows

def efficiency_analysis_main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/qwen25_14b.yaml'); p.add_argument('--input',default='data/flores.jsonl'); p.add_argument('--limit',type=int,default=20); a=p.parse_args(); cfg=yaml.safe_load(open(a.config)); m=load(cfg,cfg['output']+'/model.pt'); mem=PlanMemory(cfg['memory_file'],m.encode)
    rows=list(read_rows(a.input))[:a.limit]; times=[]; tokens=0
    if not rows: raise ValueError('Empty input')
    m.translate(rows[0]['source'],rows[0]['lang'],mem)
    if torch.cuda.is_available(): torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    for r in rows:
        start=time.perf_counter(); y=m.translate(r['source'],r['lang'],mem)['translation']
        if torch.cuda.is_available(): torch.cuda.synchronize()
        times.append(time.perf_counter()-start); tokens+=len(m.backbone.tokenizer.encode(y,add_special_tokens=False))
    print(json.dumps({'sentences':len(times),'mean_seconds':statistics.mean(times),'median_seconds':statistics.median(times),'output_tokens_per_second':tokens/sum(times),'peak_gpu_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None},indent=2))


if __name__ == '__main__':
    import sys
    commands={'ablation':ablation_study_main,'threshold':risk_threshold_main,'memory':memory_size_main,'failure':failure_analysis_main,'verification':verification_analysis_main,'efficiency':efficiency_analysis_main}
    if len(sys.argv)<2 or sys.argv[1] not in commands: raise SystemExit('Choose '+str(list(commands)))
    commands[sys.argv.pop(1)]()
