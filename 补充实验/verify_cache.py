"""Verify cached frozen features against the unmodified EFR implementation."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode = True

import numpy as np
import torch
from transformers import AutoTokenizer

from csv_io import write_csv
from data_pipeline import load_city, make_templates
from embedding_cache import cache_features
from model_variants import CachedEFR, _load_original_module


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument('--city',default='SH')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(17)
    data=load_city(args.project_root,args.city)
    text=make_templates(data,'current')
    cache=cache_features(data,'current',Path(__file__).parent/'.cache',args.device)
    original,_=_load_original_module(args.project_root)
    source=original.EFR_Bert(data['args'].hidden_dim).to(args.device).eval()
    adapted=CachedEFR(data['args'].hidden_dim).to(args.device).eval()
    adapted.linear_d.load_state_dict(source.linear_d.state_dict())
    adapted.linear_p.load_state_dict(source.linear_p.state_dict())
    tokenizer=AutoTokenizer.from_pretrained('microsoft/deberta-v3-small',local_files_only=True)
    days=np.array([0,len(data['ds'])//2,len(data['ds'])-1])
    nodes=np.array([0,data['args'].num_nodes//2,data['args'].num_nodes-1])
    points=[[text['unique_point_texts'][int(text['point_text_indices'][d,n])]
             for n in nodes] for d in days]
    d=tokenizer([text['daily_texts'][i] for i in days],max_length=200,
                truncation=True,padding='max_length',return_tensors='pt')
    p=tokenizer([s for row in points for s in row],max_length=25,
                truncation=True,padding='max_length',return_tensors='pt')
    with torch.no_grad():
        actual=source((d['input_ids'].to(args.device),p['input_ids'].reshape(3,3,-1).to(args.device)),
                      (d['attention_mask'].to(args.device),p['attention_mask'].reshape(3,3,-1).to(args.device)))
        cached=adapted((torch.as_tensor(cache['daily'][days],device=args.device),
                        torch.as_tensor(cache['point'][cache['point_indices'][days[:,None],nodes]],device=args.device)))
    error=(actual-cached).abs()
    passed=torch.allclose(actual,cached,atol=1e-5,rtol=1e-5)
    row=dict(city=args.city,check='frozen_EFR_cache_equivalence',passed=bool(passed),
             max_abs_error=float(error.max()),mean_abs_error=float(error.mean()),
             values=actual.numel(),atol=1e-5,rtol=1e-5,
             source='unmodified_model_MulSTE_model_py_EFR_Bert',purpose='implementation_validation_not_forecast_result')
    write_csv(Path(__file__).parent/f'cache_validation_{args.city}.csv',[row])
    print(row)
    if not passed:
        raise SystemExit('Cached EFR failed numerical equivalence validation')
