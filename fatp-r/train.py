
# ---- train.py ----
import argparse,yaml,torch
from fatpr.modeling_fatpr import FATPR
from fatpr.dataset import read_rows
from fatpr.dataset import collate_rows
from fatpr.utils import seed_all
from fatpr.utils import accelerator
from fatpr.utils import save_checkpoint

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/qwen25_14b.yaml'); p.add_argument('--no-zero3',action='store_true'); p.add_argument('--resume'); p.add_argument('--max-steps',type=int); p.add_argument('--skip-save',action='store_true'); a=p.parse_args()
    cfg=yaml.safe_load(open(a.config)); seed_all(cfg['seed']); acc=accelerator(cfg,not a.no_zero3)
    rows=list(read_rows(cfg['train_file']))
    if not rows: raise ValueError('Empty training data')
    for row in rows: collate_rows([row])
    model=FATPR(cfg); model.backbone.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False}); model.backbone.lm.config.use_cache=False
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
    loader=torch.utils.data.DataLoader(rows,batch_size=cfg['micro_batch'],shuffle=True,collate_fn=collate_rows)
    model,opt,loader=acc.prepare(model,opt,loader)
    if a.resume: acc.load_state(a.resume)
    updates=0
    for epoch in range(cfg['epochs']):
        model.train()
        for step,batch in enumerate(loader):
            with acc.accumulate(model):
                loss=model(batch); acc.backward(loss)
                if acc.sync_gradients: acc.clip_grad_norm_(model.parameters(),1.0)
                opt.step(); opt.zero_grad()
            if acc.sync_gradients:
                updates += 1
                if not torch.isfinite(loss.detach()).item(): raise RuntimeError('Nonfinite training loss')
                acc.print('optimizer update',updates,'loss',loss.item(),'peak allocated GiB',torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_available() else 0)
                if a.max_steps and updates >= a.max_steps:
                    if not a.skip_save: save_checkpoint(acc,model,cfg['output'])
                    return
            if step%20==0: acc.print(epoch,step,loss.item())
        if not a.skip_save: save_checkpoint(acc,model,cfg['output'])


if __name__ == '__main__': main()
