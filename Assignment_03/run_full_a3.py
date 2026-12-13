"""LegalLens A3: train same-model DistilBERT + validation-only temperature and abstention.

Data: official LegalLensNLI. Protocol: four leave-one-legal-domain-out folds,
five A2 seeds, A2 hyperparameters and stratified inner validation. Each fold
re-trains because the compact submitted A2 ZIP omitted trained checkpoints.
The SAME chosen checkpoint produces validation and held-out logits. Temperature
and decision threshold are fitted exclusively on that fold's inner validation.

USAGE (run from any working directory):
    python run_full_a3.py --amp
    python run_full_a3.py --amp --domains consumer_protection --seeds 42  # pilot
    python run_full_a3.py --amp  # resumes previous completed folds
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import random
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from src.project import DOMAINS, LABELS, ID_TO_LABEL, LABEL_TO_ID, MODEL_NAME, load_frame, outer_inner_indices, audit, scores, write_json
from src.calibration import (fit_temperature, scaled_probs, choose_threshold, evaluate,
                             nll, expected_calibration_error)

ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = [42, 52, 62, 72, 82]

class EncodedPairs(Dataset):
    def __init__(self, frame, indices, tokenizer, max_length):
        rows = frame.iloc[indices]
        self.encoding = tokenizer(rows.premise.astype(str).tolist(), rows.hypothesis.astype(str).tolist(),
                                  truncation=True, max_length=max_length, padding=False)
        self.labels = rows.label_id.astype(int).tolist()
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        return {**{k: v[idx] for k,v in self.encoding.items()}, 'labels': self.labels[idx]}

def fix_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def get_loader(frame, ids, tokenizer, args, shuffle=False):
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors='pt')
    return DataLoader(EncodedPairs(frame, ids, tokenizer, args.max_length),
                      batch_size=args.batch_size, shuffle=shuffle, collate_fn=collator, num_workers=0)

def epoch_pass(model, loader, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    losses, count = 0., 0
    truths, logits_all = [], []
    for batch in loader:
        batch = {k: v.to(device) for k,v in batch.items()}
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type='cuda', enabled=(device.type=='cuda' and scaler is not None)):
                result = model(**batch)
                loss = result.loss
            if training:
                if scaler is None:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    scaler.step(optimizer);scaler.update()
        n = len(batch['labels'])
        losses += loss.item()*n; count += n
        truths.extend(batch['labels'].cpu().numpy().astype(int).tolist())
        logits_all.extend(result.logits.detach().float().cpu().numpy().tolist())
    arr = np.asarray(logits_all,dtype=np.float64)
    y=np.asarray(truths,dtype=int)
    return {'loss': losses/max(1,count), 'macro_f1': scores(y,arr.argmax(axis=1))['macro_f1'],
            'gold': y, 'logits': arr}

def plot_training(history, file):
    df = pd.DataFrame(history)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax, key in [(axes[0], 'loss'),(axes[1], 'macro_f1')]:
        ax.plot(df.epoch, df[f'train_{key}'],label='Train')
        ax.plot(df.epoch, df[f'val_{key}'],label='Inner validation')
        ax.set_xlabel('Epoch');ax.set_ylabel(key.replace('_',' ').title());ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(file,dpi=140);plt.close(fig)

def fingerprint_frame(frame):
    return hashlib.sha256(frame[['premise','hypothesis','legal_act','label']].to_csv(index=False).encode('utf8')).hexdigest()

def protected_config(args, heldout, seed, dataset_hash):
    return dict(protocol='A2 15pct stratified inner validation + A1 validation-only calibration',
                domain=heldout,seed=seed,dataset_sha256=dataset_hash, checkpoint=args.model_name,
                max_length=args.max_length,batch_size=args.batch_size,max_epochs=args.epochs,
                lr=args.lr,weight_decay=args.weight_decay,val_fraction=args.val_fraction,
                patience=args.patience,amp=args.amp,loss='cross entropy', optimizer='AdamW',
                scheduler='constant',calibration='same-model inner validation logits; minimize validation NLL',
                threshold='lowest threshold maximizing accepted predictions subject to <= 0.10 false-accept rate among validation negatives',
                threshold_candidates='0.50 to 0.99 step 0.01; 0.995; 0.999; 1.0',
                threshold_fpr_ceiling=0.10)

def prediction_frame(frame, sample_ids, raw_logits, eval_result, split):
    src = frame.iloc[sample_ids]
    y = src.label_id.to_numpy(int)
    pred = eval_result['prediction_id']
    arr=np.asarray(raw_logits,float)
    raw=scaled_probs(arr,1.0)
    cal=scaled_probs(arr,eval_result['temperature'])
    out=pd.DataFrame({'source_row_index':sample_ids,'legal_act':src.legal_act.to_numpy(),
                      'gold_label':src.label.to_numpy(),
                      'predicted_label':[ID_TO_LABEL[int(x)] for x in pred],
                      'p_contradict':raw[:,0], 'p_neutral':raw[:,1], 'p_entailed':raw[:,2],
                      'cal_p_contradict':cal[:,0], 'cal_p_neutral':cal[:,1], 'cal_p_entailed':cal[:,2],
                      'decision':eval_result['decision'],'split':split})
    return out

def scalar_metrics(m):
    return {key: value for key,value in m.items() if not isinstance(value,np.ndarray)}

def fit_one(frame, tokenizer, heldout, seed, args, base, device, data_hash):
    fix_seed(seed)
    train_idx,val_idx,test_idx = outer_inner_indices(frame, heldout, seed, args.val_fraction)
    assert not (set(train_idx)&set(test_idx) or set(val_idx)&set(test_idx) or set(train_idx)&set(val_idx))
    fold=base/heldout/f'seed_{seed}';fold.mkdir(parents=True,exist_ok=True)
    config=protected_config(args,heldout,seed,data_hash)
    config.update(train_n=len(train_idx),validation_n=len(val_idx),test_n=len(test_idx),
                  train_index_sha256=hashlib.sha256(np.sort(train_idx).tobytes()).hexdigest(),
                  val_index_sha256=hashlib.sha256(np.sort(val_idx).tobytes()).hexdigest(),
                  test_index_sha256=hashlib.sha256(np.sort(test_idx).tobytes()).hexdigest(),
                  original_A2_split='same outer domains and original A2 stratified inner split seeds/fraction')
    metricfile=fold/'metrics.json'; configfile=fold/'configuration.json'
    if metricfile.exists() and configfile.exists():
        old=json.loads(configfile.read_text(encoding='utf8'))
        if old==config and (fold/'test_predictions.csv').exists() and (fold/'validation_predictions.csv').exists():
            print(f'[RESUME] {heldout} seed={seed} already complete.',flush=True)
            return json.loads(metricfile.read_text(encoding='utf8'))
        raise RuntimeError(f'Existing experiment with DIFFERENT settings at {fold}. Stop to avoid mixing runs; use another --out-dir.')
    write_json(configfile,config)
    model=AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3,
                                                             id2label=ID_TO_LABEL,label2id=LABEL_TO_ID).to(device)
    train_loader=get_loader(frame,train_idx,tokenizer,args,shuffle=True)
    val_loader=get_loader(frame,val_idx,tokenizer,args,shuffle=False)
    test_loader=get_loader(frame,test_idx,tokenizer,args,shuffle=False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    scaler=torch.amp.GradScaler('cuda') if args.amp and device.type=='cuda' else None
    ckpt=fold/'_best_checkpoint_temp'
    best_f1=-1.;best_loss=float('inf');stale=0;best_epoch=0;history=[]
    start=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        train=epoch_pass(model,train_loader,device,optimizer=optimizer,scaler=scaler)
        val=epoch_pass(model,val_loader,device)
        rec=dict(epoch=epoch,train_loss=train['loss'],val_loss=val['loss'],
                 train_macro_f1=train['macro_f1'],val_macro_f1=val['macro_f1'])
        history.append(rec)
        good=(rec['val_macro_f1']>best_f1+1e-8) or (abs(rec['val_macro_f1']-best_f1)<1e-8 and rec['val_loss']<best_loss-1e-8)
        if good:
            best_f1,best_loss,best_epoch,stale=rec['val_macro_f1'],rec['val_loss'],epoch,0
            model.save_pretrained(ckpt,safe_serialization=True)
        else: stale+=1
        print(f'[{heldout} seed={seed}] epoch {epoch} trainLoss={rec["train_loss"]:.3f} valF1={rec["val_macro_f1"]:.3f}', flush=True)
        if stale>=args.patience: break
    duration=time.perf_counter()-start
    del model
    if device.type=='cuda': torch.cuda.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
    # *** CRITICAL ORDER: no held-out test inference before validation calibration. ***
    val=epoch_pass(model,val_loader,device)
    T=fit_temperature(val['logits'],val['gold'])
    val_proba=scaled_probs(val['logits'],T)
    tau=choose_threshold(val_proba,val['gold'],false_accept_ceiling=.10)
    val_eval=evaluate(val['gold'],val['logits'],T,tau)
    # The untouched held-out test domain is now evaluated ONCE using frozen T/tau.
    test=epoch_pass(model,test_loader,device)
    test_eval=evaluate(test['gold'],test['logits'],T,tau)
    val_df=prediction_frame(frame,val_idx,val['logits'],val_eval,'inner_validation')
    test_df=prediction_frame(frame,test_idx,test['logits'],test_eval,'held_out_test')
    val_df.to_csv(fold/'validation_predictions.csv',index=False)
    test_df.to_csv(fold/'test_predictions.csv',index=False)
    pd.DataFrame(history).to_csv(fold/'history.csv',index=False)
    plot_training(history,fold/'learning_curves.png')
    cm=confusion_matrix(test['gold'],test_eval['prediction_id'],labels=[0,1,2])
    fig,ax=plt.subplots(figsize=(5.3,4.5))
    ConfusionMatrixDisplay(cm,display_labels=LABELS).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
    ax.set_title(f'Test: {heldout}, seed {seed} (unchanged classifier)')
    fig.tight_layout();fig.savefig(fold/'confusion_matrix.png',dpi=150);plt.close(fig)
    outcome=dict(domain=heldout,seed=seed,train_n=len(train_idx),val_n=len(val_idx),test_n=len(test_idx),
                 training_seconds=round(duration,2),completed_epochs=len(history),best_epoch=best_epoch,
                 validation_best_macro_f1=best_f1,temperature=T,threshold=tau,
                 validation_nll_before=nll(val['logits'],val['gold'],1),
                 validation_nll_after=nll(val['logits'],val['gold'],T),
                 validation_ece_before=expected_calibration_error(scaled_probs(val['logits'],1),val['gold']),
                 validation_ece_after=expected_calibration_error(val_proba,val['gold']),
                 evaluation=scalar_metrics(test_eval),
                 note='Same retrained DistilBERT checkpoint supplies val and test logits; T and threshold use INNER validation only; held-out test evaluated once.')
    write_json(metricfile,outcome)
    if not args.keep_checkpoints: shutil.rmtree(ckpt,ignore_errors=True)
    else: ckpt.rename(fold/'checkpoints')
    print(f'[DONE] {heldout} seed={seed}: base false={test_eval["baseline_false_accept"]}, A3 false={test_eval["improved_false_accept"]}, '
          f'coverage={test_eval["acceptance_coverage"]}; T={T:.3f}, tau={tau:.3f}',flush=True)
    del model
    if device.type=='cuda': torch.cuda.empty_cache()
    return outcome

def summarize(base):
    records=[];details=[]
    for d in DOMAINS:
        for s in DEFAULT_SEEDS:
            m=base/d/f'seed_{s}'/'metrics.json'
            if m.exists():
                obj=json.loads(m.read_text(encoding='utf8'))
                records.append({k:v for k,v in obj.items() if k not in ['evaluation','note']}
                               | obj['evaluation'])
                p=base/d/f'seed_{s}'/'test_predictions.csv'
                if p.exists():
                    df=pd.read_csv(p)
                    df['domain']=d;df['seed']=s;details.append(df)
    if not records: return
    raw=pd.DataFrame(records)
    raw.to_csv(base/'per_run_comparison.csv',index=False)
    if details: pd.concat(details,ignore_index=True).to_csv(base/'all_test_predictions.csv',index=False)
    metrics=['accuracy','macro_f1','baseline_accept','improved_accept','baseline_false_accept','improved_false_accept',
             'baseline_precision_accepted','improved_precision_accepted','baseline_false_accept_fpr',
             'improved_false_accept_fpr','baseline_true_entailed_recall','improved_true_entailed_recall',
             'acceptance_coverage','needs_review','nll_before','nll_after','ece_before','ece_after','temperature','threshold']
    summary=raw.groupby('domain',sort=False)[metrics].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary['runs']=raw.groupby('domain').size()
    summary.reset_index().to_csv(base/'domain_summary.csv',index=False)
    complete=(len(records)==20 and set(zip(raw.domain,raw.seed))==set((d,s) for d in DOMAINS for s in DEFAULT_SEEDS))
    info=dict(completed_runs=len(records),expected_runs=20,full_4domain_5seed_protocol_complete=bool(complete),
              note='Five independently trained seed models per domain; identical test examples repeat across seeds; row-level counts are correlated, not independent samples.',
              protocol='A2 identical train/validation/test row indices; same-model validation-calibrated A3 selective prediction',
              metric_definitions={'FPR_nonentailed':'false accepted entailments / held-out non-entailed cases',
                                  'accepted_precision':'correct accepted entailments / all accepted entailments',
                                  'acceptance_coverage':'A3 accepted entailments / baseline predicted entailments',
                                  'macro_f1':'unchanged because temperature scaling/abstention does not modify 3-class argmax labels'})
    write_json(base/'summary_status.json',info)
    if len(summary):
        by=summary.reset_index().set_index('domain').reindex(DOMAINS).dropna(how='all')
        x=np.arange(len(by)); barwidth=.35
        fig,ax=plt.subplots(figsize=(8.5,4.4))
        ax.bar(x-barwidth/2,by['baseline_false_accept_mean'],barwidth,label='Baseline')
        ax.bar(x+barwidth/2,by['improved_false_accept_mean'],barwidth,label='A3 validation-calibrated')
        ax.set_xticks(x,[d.replace('_',' ').title() for d in by.index],rotation=10)
        ax.set_ylabel('Mean false accepted entailments / seed')
        ax.set_title('False affirmative evidence decisions (mean of 5 seeds)')
        ax.legend();fig.tight_layout();fig.savefig(base/'false_accept_comparison.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8.5,4.4))
        ax.bar(x-barwidth/2,by['baseline_accept_mean'],barwidth,label='Baseline')
        ax.bar(x+barwidth/2,by['improved_accept_mean'],barwidth,label='A3 validation-calibrated')
        ax.set_xticks(x,[d.replace('_',' ').title() for d in by.index],rotation=10)
        ax.set_ylabel('Mean accepted entailment decisions / seed')
        ax.set_title('Accepted conclusions vs abstention trade-off')
        ax.legend();fig.tight_layout();fig.savefig(base/'acceptance_comparison.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.7,4.3))
        ax.scatter(by['acceptance_coverage_mean'],by['improved_precision_accepted_mean'],s=75)
        for d, r in by.iterrows():
            if np.isfinite(r['acceptance_coverage_mean']) and np.isfinite(r['improved_precision_accepted_mean']):
                ax.annotate(d.replace('_',' '),(r['acceptance_coverage_mean'],r['improved_precision_accepted_mean']),xytext=(7,4),textcoords='offset points')
        ax.set_xlabel('Mean retained entailment acceptance coverage')
        ax.set_ylabel('Mean precision among accepted entailments')
        ax.set_title('Domain-level precision vs coverage at frozen validation thresholds')
        ax.set_xlim(0,1.05);ax.set_ylim(0,1.05);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(base/'precision_coverage.png',dpi=180);plt.close(fig)
        # DESCRIPTIVE post-test risk-coverage curves. Thresholds are NEVER selected
        # using these curves: operational thresholds already frozen on validation.
        fig,ax=plt.subplots(figsize=(8.1,4.7))
        for domain in DOMAINS:
            curves=[]
            for threshold_value in np.linspace(0.50,0.999,45):
                observations=[]
                for seed in DEFAULT_SEEDS:
                    f=base/domain/f'seed_{seed}'/'test_predictions.csv'
                    if not f.exists(): continue
                    preds=pd.read_csv(f)
                    base_positive=preds.predicted_label.eq('Entailed').to_numpy()
                    accepted=base_positive & preds.cal_p_entailed.to_numpy(float).__ge__(threshold_value)
                    if accepted.sum()>0 and base_positive.sum()>0:
                        risk=float((preds.gold_label.to_numpy()[accepted]!='Entailed').mean())
                        coverage=float(accepted.sum()/base_positive.sum())
                        observations.append((coverage,risk))
                if observations:
                    curves.append(np.asarray(observations).mean(axis=0))
            if curves:
                arr=np.asarray(curves)
                ax.plot(arr[:,0],arr[:,1],marker='.',markersize=3,label=domain.replace('_',' ').title())
        ax.set_xlabel('Accepted entailment coverage (among baseline entailment predictions)')
        ax.set_ylabel('Error rate among accepted entailments (1 - precision)')
        ax.set_title('Descriptive held-out risk-coverage sweeps (NOT used for threshold selection)')
        ax.set_xlim(0,1.05);ax.set_ylim(0,1.05);ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(base/'risk_coverage.png',dpi=180);plt.close(fig)
    print('\n=== PROGRESS ===',len(records),'/20 trained-and-calibrated folds;', 'COMPLETE' if complete else 'PARTIAL')
    print(raw[['domain','seed','accuracy','macro_f1','baseline_false_accept','improved_false_accept','acceptance_coverage']].tail(8).round(3).to_string(index=False))
    return complete

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-csv',default=None,help='Official LegalLensNLI.csv, optional; otherwise auto-download from Hugging Face')
    ap.add_argument('--out-dir',type=Path,default=ROOT/'results_complete')
    ap.add_argument('--model-name',default=MODEL_NAME)
    ap.add_argument('--domains',nargs='+',choices=DOMAINS,default=DOMAINS)
    ap.add_argument('--seeds',nargs='+',type=int,default=DEFAULT_SEEDS)
    ap.add_argument('--epochs',type=int,default=10)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--max-length',type=int,default=512)
    ap.add_argument('--lr',type=float,default=2e-5)
    ap.add_argument('--weight-decay',type=float,default=.01)
    ap.add_argument('--val-fraction',type=float,default=.15)
    ap.add_argument('--patience',type=int,default=2)
    ap.add_argument('--amp',action='store_true',help='GPU mixed precision; matches A2 use')
    ap.add_argument('--keep-checkpoints',action='store_true',help='Keep 20 weight files; may require 5GB+ storage')
    ap.add_argument('--allow-cpu',action='store_true')
    args=ap.parse_args()
    if args.epochs<1 or args.batch_size<1 or not (0<args.val_fraction<1): ap.error('Invalid config')
    if len(set(args.seeds))!=len(args.seeds): ap.error('Duplicate seeds')
    output=args.out_dir.expanduser().resolve();output.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu' and not args.allow_cpu: raise RuntimeError('CUDA not available. Your RTX 4080 should be recognized: check virtual environment.')
    print(f'Device={device} GPU={torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU"} torch={torch.__version__}')
    print('Re-training is required: submitted A2 ZIP omitted the trained checkpoint weights.')
    frame,source=load_frame(args.data_csv)
    tokenizer=AutoTokenizer.from_pretrained(args.model_name,use_fast=True)
    if args.max_length>min(tokenizer.model_max_length,512): ap.error('max_length > DistilBERT capacity')
    audit_info=audit(frame,tokenizer,args.max_length)
    if audit_info['rows']!=312 or audit_info['conflicting_pair_groups']:
        raise RuntimeError(f'Official dataset audit unexpected; inspect it before training: {audit_info}')
    data_hash=fingerprint_frame(frame)
    write_json(output/'dataset_audit.json',{**audit_info,'data_source':source,'data_sha256':data_hash})
    write_json(output/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),
               torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,
               gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,amp=args.amp,
               model_name=args.model_name,run_time_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())))
    for d in args.domains:
        for s in args.seeds:
            fit_one(frame,tokenizer,d,s,args,output,device,data_hash)
            summarize(output)
    complete=summarize(output)
    if complete:
        print('\nAll 20 SAME-MODEL validation-calibrated experiments complete. Run make_report.py for final PDF.')
    else:
        print('\nPartial experiment: rerun SAME command with all domains and seeds to finish remaining folds.')

if __name__=='__main__': main()
