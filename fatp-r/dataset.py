
# ---- data/preprocessing.py ----
import argparse, json, hashlib, unicodedata
from pathlib import Path

def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())

def read_rows(path):
    with open(path, encoding='utf8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def write_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path,'w',encoding='utf8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')

def partition(rows, heldout=(), fraction=.05):
    seen=set(); blocked={normalize(r['source']) for r in heldout}
    train=[]; dev=[]
    for row in rows:
        x=normalize(row['source']); y=normalize(row['target'])
        key=(x,y,row['lang'])
        if not x or not y or x in blocked or key in seen: continue
        seen.add(key)
        bucket=int(hashlib.sha256(x.encode()).hexdigest()[:8],16)/2**32
        (dev if bucket<fraction else train).append(dict(row,source=x,target=y))
    return train,dev

def preprocess_main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='data/parallel.jsonl'); p.add_argument('--heldout',default='data/flores.jsonl'); p.add_argument('--train',default='data/train_parallel.jsonl'); p.add_argument('--dev',default='data/dev_parallel.jsonl'); a=p.parse_args()
    train,dev=partition(read_rows(a.input),read_rows(a.heldout)); write_rows(a.train,train); write_rows(a.dev,dev)


# ---- data/linguistic_analyzer.py ----
"""Explicit reference-derived rules; not a universal linguistic parser."""
import re, unicodedata

def normalize_rule(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())

def contains(text, phrase):
    return normalize_rule(phrase) in normalize_rule(text) if phrase.strip() else False

def numbers(text):
    return [ ''.join(str(unicodedata.decimal(c)) for c in m) for m in re.findall(r'\d+',text)]

def check_constraints(candidate, rules):
    """Each rule has required phrases, forbidden phrases, and ordered anchors.
    Empty rules are unknown, not positive evidence of satisfaction.
    """
    results=[]
    for rule in rules:
        required=rule.get('required',[]); forbidden=rule.get('forbidden',[]); ordered=rule.get('ordered',[])
        if not (required or forbidden or ordered): results.append(None); continue
        ok=all(contains(candidate,p) for p in required) and not any(contains(candidate,p) for p in forbidden)
        cursor=0; text=normalize_rule(candidate)
        for phrase in ordered:
            pos=text.find(normalize_rule(phrase),cursor)
            if pos<0: ok=False; break
            cursor=pos+len(normalize_rule(phrase))
        results.append(int(ok))
    return results

def derive_labels(reference,candidate,rules):
    gold=check_constraints(reference,rules); pred=check_constraints(candidate,rules)
    if any(g!=1 or p is None for g,p in zip(gold,pred)) or len(gold)!=4:
        raise ValueError('Four reference-supported rules required')
    return [1-p for p in pred],pred


# ---- data/constraint_annotation.py ----
import argparse
from fatpr.modeling_fatpr import KEYS, parse_plan
import json

def validate(row):
    for key in ('source','target','candidate','lang'):
        if not isinstance(row.get(key),str) or not row[key].strip(): raise ValueError(key)
    parse_plan(json.dumps(row['plan']))
    for key in ('failure','satisfaction'):
        if len(row[key])!=4 or any(x not in (0,1) for x in row[key]): raise ValueError(key)
    if row.get('verified') is not True: raise ValueError('Unreviewed annotation')
    return row

def annotate(row):
    failure,satisfaction=derive_labels(row['target'],row['candidate'],row['rules'])
    return dict(row,failure=failure,satisfaction=satisfaction,verified=False)

def annotation_main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--mode',choices=['rules','validate'],default='validate'); a=p.parse_args()
    fn=annotate if a.mode=='rules' else validate
    write_rows(a.output,(fn(r) for r in read_rows(a.input)))


# ---- data/data_collator.py ----
def collate_rows(rows):
    return [validate(row) for row in rows]


# ---- data/opus_dataset.py ----
"""Download OPUS aligned text archives; missing corpus/pair combinations are reported."""
import argparse,json,io,zipfile,requests,random
from pathlib import Path
CORPORA={'OpenSubtitles':'v2018','GlobalVoices':'v2018q4','GNOME':'v1','Ubuntu':'v14.10','Tatoeba':'v2023-04-12'}
OPUS_LANGS=['ur','bn','ta','fa','ps','kk']
def opus_main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='data/parallel.jsonl'); p.add_argument('--limit',type=int,default=10000); a=p.parse_args()
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); seen=set(); count=0
    with open(a.output,'w',encoding='utf8') as out:
        for lang in OPUS_LANGS:
            pair='-'.join(sorted(['en',lang]))
            for corpus,version in CORPORA.items():
                url=f'https://object.pouta.csc.fi/OPUS-{corpus}/{version}/moses/{pair}.txt.zip'
                try:
                    response=requests.get(url,timeout=180); response.raise_for_status()
                    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                        names=z.namelist(); en=next(n for n in names if n.endswith('.en')); tgt=next(n for n in names if n.endswith('.'+lang))
                        with z.open(en) as s,z.open(tgt) as t:
                            for i,(x,y) in enumerate(zip(s,t)):
                                if i>=a.limit: break
                                x=x.decode('utf8').strip(); y=y.decode('utf8').strip(); key=(lang,x,y)
                                if not x or not y or key in seen: continue
                                seen.add(key); count+=1; out.write(json.dumps({'source':x,'target':y,'lang':lang,'corpus':corpus},ensure_ascii=False)+'\n')
                except (requests.RequestException,zipfile.BadZipFile,StopIteration) as e: print(f'SKIP {url}: {e}')
    if not count: raise RuntimeError('No OPUS pairs downloaded')


# ---- data/flores_dataset.py ----
import argparse,json,tarfile,requests,io
from pathlib import Path
CODES={'ur':'urd_Arab','bn':'ben_Beng','ta':'tam_Taml','fa':'pes_Arab','ps':'pbt_Arab','kk':'kaz_Cyrl'}
def flores_main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='data/flores.jsonl'); p.add_argument('--split',choices=['dev','devtest'],default='devtest'); a=p.parse_args()
    r=requests.get('https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz',timeout=180); r.raise_for_status()
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.content),mode='r:gz') as tar,open(a.output,'w',encoding='utf8') as out:
        def read(code):
            member=next(m for m in tar.getmembers() if m.name.endswith(f'/{a.split}/{code}.{a.split}'))
            return tar.extractfile(member).read().decode('utf8').splitlines()
        src=read('eng_Latn')
        for lang,code in CODES.items():
            tgt=read(code); assert len(src)==len(tgt)
            for i,(x,y) in enumerate(zip(src,tgt)): out.write(json.dumps({'id':i,'source':x,'target':y,'lang':lang},ensure_ascii=False)+'\n')


# ---- data/failure_label.py ----
"""Create draft supervision using an LLM judge. Human validation is required.
This is NOT the rule-based annotation protocol described in the manuscript.
"""
import argparse,json,torch
from fatpr.modeling_fatpr import load_backbone
from fatpr.modeling_fatpr import parse_plan, KEYS

def label_main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='data/parallel.jsonl'); p.add_argument('--output',default='data/draft_labels.jsonl'); p.add_argument('--model',default='Qwen/Qwen2.5-14B-Instruct'); a=p.parse_args()
    m=load_backbone(a.model).to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    with open(a.input) as f,open(a.output,'w',encoding='utf8') as out:
        for line in f:
            row=json.loads(line); x,y,l=row['source'],row['target'],row['lang']
            candidate=m.generate(f'Translate into {l}: {x}')[0]
            query=f'Source: {x}\nReference: {y}\nCandidate: {candidate}\nTarget language: {l}\nReturn JSON with failure (four binary flags in order {KEYS}), plan (four string keys {KEYS}, source-specific constraints), satisfaction (four binary flags indicating candidate satisfies plan).'
            text=m.generate(query,limit=512)[0]
            try:
                obj=json.loads(text[text.index('{'):text.rindex('}')+1]); plan=parse_plan(json.dumps(obj['plan']))
                for key in ('failure','satisfaction'):
                    if len(obj[key])!=4 or any(v not in (0,1) for v in obj[key]): raise ValueError(key)
                row.update(candidate=candidate,plan=plan,failure=obj['failure'],satisfaction=obj['satisfaction'],verified=False)
                out.write(json.dumps(row,ensure_ascii=False)+'\n')
            except (ValueError,KeyError,TypeError): print('Invalid annotation; skipped')


# ---- data/plan_memory.py ----
import json,torch,argparse
from fatpr.modeling_fatpr import retrieve
class PlanMemory:
    def __init__(self,path,encoder):
        self.rows=[json.loads(l) for l in open(path)]; self.encoder=encoder
        if any(r.get('verified') is not True for r in self.rows): raise ValueError('Memory requires verified plans')
        self.refresh()
    @torch.no_grad()
    def refresh(self):
        self.keys=torch.cat([self.encoder(r['source']).detach().cpu() for r in self.rows]) if self.rows else torch.empty(0)
    @torch.no_grad()
    def lookup(self,x,lang,k):
        idx=[i for i,r in enumerate(self.rows) if r['lang']==lang and r['source']!=x]
        if not idx: return []
        hits=retrieve(self.encoder(x).detach().cpu()[0],self.keys[idx],k)
        return [self.rows[idx[i]]['plan'] for i in hits]
def memory_main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='data/train.jsonl'); p.add_argument('--output',default='plans/memory.jsonl'); p.add_argument('--size',type=int,default=50000); a=p.parse_args()
    rows=[json.loads(l) for l in open(a.input)]; rows=[r for r in rows if r.get('verified') is True]
    if not rows: raise ValueError('No validated plans; review annotations first')
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    with open(a.output,'w',encoding='utf8') as f:
        for r in rows[:a.size]: f.write(json.dumps(r,ensure_ascii=False)+'\n')


# ---- data/prepare_retrieval.py ----
import argparse,yaml,torch
from fatpr.modeling_fatpr import FATPR

def retrieval_main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/qwen25_14b.yaml'); p.add_argument('--input',required=True); p.add_argument('--output',required=True); a=p.parse_args(); cfg=yaml.safe_load(open(a.config)); model=FATPR(cfg).to('cuda' if torch.cuda.is_available() else 'cpu').eval(); memory=PlanMemory(cfg['memory_file'],model.encode)
    write_rows(a.output,(dict(r,retrieved_plans=memory.lookup(r['source'],r['lang'],cfg['top_k'])) for r in read_rows(a.input)))


if __name__ == '__main__':
    import sys
    commands = {'opus': opus_main, 'flores': flores_main, 'preprocess': preprocess_main,
                'label': label_main, 'annotate': annotation_main, 'memory': memory_main,
                'retrieve': retrieval_main}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit('Usage: python dataset.py {' + ','.join(commands) + '} [options]')
    commands[sys.argv.pop(1)]()
