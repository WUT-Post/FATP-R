
# ---- utils/seed.py ----
import random
import torch

def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---- utils/logger.py ----
import logging

def get_logger(name='fatpr'):
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    return logging.getLogger(name)


# ---- utils/distributed.py ----
def accelerator(cfg, zero3=True):
    from accelerate import Accelerator, DeepSpeedPlugin
    import torch
    plugin = DeepSpeedPlugin(hf_ds_config='configs/deepspeed_zero3.json', gradient_accumulation_steps=cfg['grad_accum'], zero3_init_flag=True) if zero3 else None
    return Accelerator(mixed_precision='bf16' if torch.cuda.is_available() else 'no', gradient_accumulation_steps=cfg['grad_accum'], deepspeed_plugin=plugin)


# ---- utils/checkpoint.py ----
from pathlib import Path
import torch

def save_checkpoint(acc,model,path):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    acc.wait_for_everyone(); acc.save_state(str(path/'state'))
    state=acc.get_state_dict(model)
    if acc.is_main_process: torch.save(state,path/'model.pt')
    acc.wait_for_everyone()


# ---- utils/bleu.py ----

def bleu(hyp,ref):
    import sacrebleu
    return sacrebleu.corpus_bleu(hyp,[ref]).score


# ---- utils/comet_score.py ----
import torch

def load_comet(name='Unbabel/wmt22-comet-da'):
    from comet import download_model,load_from_checkpoint
    return load_from_checkpoint(download_model(name))

def comet_score(model,rows):
    data=[dict(src=r['source'],mt=r['translation'],ref=r['target']) for r in rows]
    return 100*model.predict(data,batch_size=8,gpus=int(torch.cuda.is_available())).system_score


# ---- utils/metrics.py ----

def score(rows,comet=None):
    import sacrebleu
    h=[r['translation'] for r in rows]; ref=[r['target'] for r in rows]
    result={'BLEU':sacrebleu.corpus_bleu(h,[ref]).score,'chrF++':sacrebleu.corpus_chrf(h,[ref],word_order=2).score}
    if comet is not None: result['COMET']=comet_score(comet,rows)
    return result


# ---- gpu_preflight.py ----
import argparse
import json
import os
import torch
import torch.distributed as dist


def gpu_preflight():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected', type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    if torch.cuda.device_count() != args.expected:
        raise RuntimeError(f'Expected {args.expected} visible GPUs, found {torch.cuda.device_count()}')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    try:
        p = torch.cuda.get_device_properties(rank)
        if 'A40' not in p.name or not torch.cuda.is_bf16_supported():
            raise RuntimeError(f'Expected BF16-capable A40, got {p.name}')
        x = torch.ones(1, device='cuda', dtype=torch.bfloat16)
        dist.all_reduce(x)
        assert x.item() == args.expected
        print(json.dumps(dict(rank=rank, gpu=p.name, memory_gib=p.total_memory/2**30, nccl_sum=x.item())), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__': gpu_preflight()
