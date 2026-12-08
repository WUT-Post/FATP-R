
# ---- models/qwen_backbone.py ----
"""Native Hugging Face causal-LM backbone shared by FATP-R model families."""
import torch
from torch import nn


class QwenBackbone(nn.Module):
    expected_family = 'qwen2'

    def __init__(self, name, max_prompt=2048, max_length=256):
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        config = AutoConfig.from_pretrained(name)
        if config.model_type != self.expected_family:
            raise ValueError(f'Expected {self.expected_family}, got {config.model_type}')
        self.lm = AutoModelForCausalLM.from_pretrained(
            name, config=config,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.d = config.hidden_size
        self.max_prompt = max_prompt
        self.max_length = max_length
        self.lm.requires_grad_(True)

    @property
    def device(self):
        return self.lm.get_input_embeddings().weight.device

    def tokens(self, text, limit):
        ids = self.tokenizer(text, return_tensors='pt', truncation=True,
                             max_length=limit, add_special_tokens=False).input_ids
        if ids.numel() == 0:
            ids = torch.tensor([[self.tokenizer.eos_token_id]])
        return ids.to(self.device)

    def chat(self, text):
        return self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}], tokenize=False,
            add_generation_prompt=True)

    def encode(self, text, limit):
        ids = self.tokens(text, limit)
        mask = torch.ones_like(ids)
        h = self.lm.base_model(input_ids=ids, attention_mask=mask,
                               use_cache=False, return_dict=True).last_hidden_state
        return h, mask

    def inputs(self, prompt, r=None):
        ids = self.tokens(self.chat(prompt), self.max_prompt)
        e = self.lm.get_input_embeddings()(ids)
        if r is not None:
            e = torch.cat([r[:, None, :].to(e.dtype), e], dim=1)
        return e

    def loss(self, prompt, target, r=None, limit=None):
        limit = limit or self.max_length
        if limit < 2:
            raise ValueError('Target length must be at least two')
        e = self.inputs(prompt, r)
        ids = self.tokens(target, limit - 1)
        eos = torch.tensor([[self.tokenizer.eos_token_id]], device=self.device)
        ids = torch.cat([ids, eos], dim=1)
        labels = torch.cat([torch.full(e.shape[:2], -100, device=self.device,
                                       dtype=torch.long), ids], dim=1)
        emb = torch.cat([e, self.lm.get_input_embeddings()(ids)], dim=1)
        result = self.lm(inputs_embeds=emb, attention_mask=torch.ones_like(labels),
                         labels=labels, use_cache=False, return_dict=True)
        return result.loss * ids.numel()

    @torch.no_grad()
    def generate(self, prompt, r=None, beams=5, limit=256, n=1):
        if not 1 <= n <= beams:
            raise ValueError('Require 1 <= return sequences <= beams')
        e = self.inputs(prompt, r)
        out = self.lm.generate(inputs_embeds=e,
                               attention_mask=torch.ones(e.shape[:2], device=e.device, dtype=torch.long),
                               max_new_tokens=limit, num_beams=beams,
                               num_return_sequences=n, do_sample=False,
                               pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)


# ---- models/llama_backbone.py ----
class LlamaBackbone(QwenBackbone):
    expected_family = "llama"
    """Shared causal-LM implementation using the model's native chat template."""
    def __init__(self,name,**kwargs):
        super().__init__(name,**kwargs)


# ---- models/aya_backbone.py ----
class AyaBackbone(QwenBackbone):
    expected_family = "cohere"
    """Shared causal-LM implementation using the model's native chat template."""
    def __init__(self,name,**kwargs):
        super().__init__(name,**kwargs)


# ---- modules/attention_pooling.py ----
import torch
from torch import nn

class AttentionPooling(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1, bias=False)
    def forward(self, h, mask):
        a = self.score(h).squeeze(-1).masked_fill(~mask.bool(), float('-inf'))
        return (a.softmax(-1).unsqueeze(-1)*h).sum(1)


# ---- modules/contextual_encoder.py ----
from torch import nn

class ContextualEncoder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__(); self.pool=AttentionPooling(hidden_size)
    def forward(self, hidden, mask):
        return self.pool(hidden.to(self.pool.score.weight.dtype),mask)


# ---- modules/retrieval.py ----
import torch
import torch.nn.functional as F

def retrieve(query, keys, k=5):
    if not len(keys): return []
    scores = F.normalize(keys.float(),dim=-1) @ F.normalize(query.float(),dim=-1)
    return scores.topk(min(k,len(keys))).indices.tolist()


# ---- modules/constraint_encoder.py ----
import torch

def encode_constraints(encode, plan):
    return torch.stack([encode(plan[k] or 'NONE') for k in KEYS],dim=1)


# ---- modules/losses.py ----
import torch.nn.functional as F

def joint(trans, risk, plan, verify, labels, satisfaction, weights, cfg):
    lr = F.binary_cross_entropy_with_logits(risk,labels.float(),weight=weights,reduction='none').sum(-1).mean()
    lv = F.binary_cross_entropy_with_logits(verify,satisfaction.float(),reduction='none').sum(-1).mean()
    return trans + cfg['lambda_risk']*lr + cfg['lambda_plan']*plan + cfg['lambda_verify']*lv


# ---- models/risk_predictor.py ----
import torch
from torch import nn

class RiskPredictor(nn.Module):
    def __init__(self, d, weights, lambda_u):
        super().__init__()
        self.head = nn.Linear(d, 4)
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.lambda_u = lambda_u
    def forward(self, z):
        logits = self.head(z).float()
        p = logits.sigmoid()
        risk = (p*self.weights).sum(-1) + self.lambda_u*(p*(1-p)).sum(-1)
        return logits, p, risk


# ---- models/planner.py ----
import json
KEYS = ('entity','pronoun','terminology','structure')

def parse_plan(text):
    start,end = text.find('{'),text.rfind('}')
    if start < 0 or end < start: raise ValueError('No JSON plan')
    obj=json.loads(text[start:end+1])
    if not isinstance(obj,dict) or any(k not in obj or not isinstance(obj[k],str) for k in KEYS):
        raise ValueError('Expected four string constraints')
    return {k:obj[k] for k in KEYS}

def prompt(source,lang,p,risk,refs):
    return f'Create a JSON translation plan from English to {lang}. Keys: {KEYS}. Each value is a concrete source-specific instruction or NONE. Do not invent antecedents. Source: {source}\nFailure probabilities: {p}; risk: {risk}\nReference plans (examples only): {json.dumps(refs,ensure_ascii=False)}'

def coverage(plan):
    # Operational proxy, not a learned correctness measure.
    return [float(bool(plan[k].strip()) and plan[k].strip().upper()!='NONE') for k in KEYS]


# ---- models/reasoning.py ----
import torch
from torch import nn

class Reasoning(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.U = nn.Linear(d,d,bias=False)
        self.fuse = nn.Linear(2*d,d)
    def forward(self,z,c):
        beta = torch.einsum('bd,bkd->bk',z,self.U(c)).float().softmax(-1).to(c.dtype)
        context = (beta.unsqueeze(-1)*c).sum(1)
        return self.fuse(torch.cat([z,context],-1)).tanh()


# ---- models/verifier.py ----
import torch
from torch import nn

class Verifier(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(3*d,1) for _ in range(4))
    def forward(self,x,y,c):
        return torch.cat([head(torch.cat([x,y,c[:,k]],-1)) for k,head in enumerate(self.heads)],-1).float()


# ---- models/modeling_fatpr.py ----
import json
import torch
from torch import nn

LANGS=dict(ur='Urdu',bn='Bengali',ta='Tamil',fa='Persian',ps='Pashto',kk='Kazakh')

class FATPR(nn.Module):
    def __init__(self,cfg,backbone=None):
        super().__init__(); self.cfg=cfg
        cls=AyaBackbone if 'aya' in cfg['model'].lower() else LlamaBackbone if 'llama' in cfg['model'].lower() else QwenBackbone
        self.backbone=backbone if backbone is not None else cls(cfg['model'],max_prompt=cfg['max_prompt'],max_length=cfg['max_length'])
        d=self.backbone.d
        self.encoder=ContextualEncoder(d)
        self.risk=RiskPredictor(d,cfg['weights'],cfg['lambda_u'])
        self.reason=Reasoning(d); self.verify=Verifier(d)
    def encode(self,text):
        h,m=self.backbone.encode(text,self.cfg['max_length']); return self.encoder(h,m)
    def constraints(self,plan):
        return encode_constraints(self.encode,plan)
    def translation_prompt(self,x,lang,plan):
        return f'Translate English into {LANGS[lang]}. Follow these constraints: {json.dumps(plan,ensure_ascii=False)}\nSource: {x}\nReturn only the translation.'
    def forward(self,row,refs=None):
        if isinstance(row,list): return torch.stack([self.forward(r) for r in row]).mean()
        refs=row.get('retrieved_plans',[]) if refs is None else refs
        x=row['source']; lang=row['lang']; plan=row['plan']; z=self.encode(x)
        logits,p,risk=self.risk(z)
        pp=prompt(x,LANGS[lang],p.detach().tolist()[0],risk.item(),refs)
        lp=self.backbone.loss(pp,json.dumps(plan,ensure_ascii=False),limit=self.cfg.get('plan_length',512))
        c=self.constraints(plan); r=self.reason(z,c)
        lt=self.backbone.loss(self.translation_prompt(x,lang,plan),row['target'],r)
        q=self.verify(z,self.encode(row['candidate']),c)
        labels=torch.tensor([row['failure']],device=z.device); sat=torch.tensor([row['satisfaction']],device=z.device)
        return joint(lt,logits,lp,q,labels,sat,self.risk.weights,self.cfg)
    def generate_plans(self,pp):
        plans=[]
        for text in self.backbone.generate(pp,beams=5,n=5,limit=self.cfg.get('plan_length',512)):
            try: plan=parse_plan(text)
            except ValueError: continue
            if plan not in plans: plans.append(plan)
        if not plans: raise RuntimeError('Planner produced no valid JSON')
        return plans
    def select_plan(self,pp,plans,p):
        def score(plan):
            likelihood=-self.backbone.loss(pp,json.dumps(plan,ensure_ascii=False),limit=self.cfg.get('plan_length',512)).item()
            return likelihood+sum(a*b for a,b in zip(p,coverage(plan)))
        return max(plans,key=score)
    @torch.no_grad()
    def translate(self,x,lang,memory=None,threshold=None,ablation='none'):
        z=self.encode(x); _,p,risk=self.risk(z); probs=p.tolist()[0]
        if ablation=='risk': probs=[0.]*4
        risk_value=0. if ablation=='risk' else risk.item()
        if ablation=='planning' or (threshold is not None and risk.item()<threshold):
            y=self.backbone.generate(f'Translate English into {LANGS[lang]}. Return only translation.\n{x}',beams=self.cfg['beam_size'])[0]
            return dict(source=x,lang=lang,translation=y,plan=None,risk=risk.item(),failure_probability=p.tolist()[0],verification=None)
        initial_prompt=prompt(x,LANGS[lang],probs,risk_value,[])
        initial=self.select_plan(initial_prompt,self.generate_plans(initial_prompt),probs)
        refs=memory.lookup(x,lang,self.cfg['top_k']) if memory and ablation!='memory' else []
        pp=prompt(x,LANGS[lang],probs,risk_value,refs)+ '\nInitial plan to refine: '+json.dumps(initial,ensure_ascii=False)
        plan=self.select_plan(pp,self.generate_plans(pp)+[initial],probs)
        c=self.constraints(plan); r=None if ablation=='reasoning' else self.reason(z,c)
        y=self.backbone.generate(self.translation_prompt(x,lang,plan),r,beams=self.cfg['beam_size'])[0]
        q=None if ablation=='verification' else self.verify(z,self.encode(y),c).sigmoid()[0].tolist()
        return dict(source=x,lang=lang,translation=y,plan=plan,risk=risk.item(),failure_probability=p.tolist()[0],verification=q)


def load_backbone(name, **kwargs):
    """Select the native architecture for an original pretrained checkpoint."""
    family = name.lower()
    cls = AyaBackbone if 'aya' in family else LlamaBackbone if 'llama' in family else QwenBackbone
    return cls(name, **kwargs)
