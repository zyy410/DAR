#!/usr/bin/env python3
"""Evaluate fold-specific DAR checkpoints on PDWearML."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dar import data, evaluation, method, model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--harnet-repo', required=True, type=Path)
    p.add_argument('--weights-dir', required=True, type=Path)
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    cfg = json.loads((Path(__file__).resolve().parent/'configs/dar.json').read_text())
    method.seed_all(cfg['seed'])
    assert list(data.ACTIVITIES) == [9, 10, 11, 13, 14]
    device = torch.device(args.device)
    with tempfile.TemporaryDirectory(prefix='dar_eval_') as tmp:
        work = Path(tmp)
        sessions, _, _, labels, _ = data.load_sessions(args.data_root.resolve())
        arrays_by_protocol = {}
        for protocol in ('nonoverlap', 'overlap50'):
            arrays_by_protocol[protocol] = data.build_cache(sessions, protocol, work/f'{protocol}.npz', work/f'{protocol}.csv', work/f'{protocol}.json')
        arrays = arrays_by_protocol['overlap50']
        assert arrays['x'].shape == (2687, 3, 300)
        assert len(np.unique(arrays['subject'])) == 135
        assert dict(zip(*np.unique(arrays['activity'], return_counts=True))) == {9:1084,10:405,11:499,13:358,14:341}
        split = data.build_split(arrays_by_protocol, labels, work/'split.csv', cfg['seed'])
        predictions = []
        for fold in range(5):
            part = split[split['fold']==fold]
            groups = {name: set(part.loc[part['split']==name,'subject']) for name in ('train','validation','test')}
            assert [len(groups[name]) for name in ('train','validation','test')] == [86,22,27]
            assert len(set.union(*groups.values())) == 135
            assert groups['train'].isdisjoint(groups['validation'])
            assert groups['train'].isdisjoint(groups['test'])
            assert groups['validation'].isdisjoint(groups['test'])
            ids = np.array(sorted(groups['test']), dtype=np.int64)
            path = args.weights_dir/f'DAR_fold{fold}.pt'
            state = torch.load(path, map_location='cpu', weights_only=True)
            assert state and all(isinstance(v,torch.Tensor) for v in state.values())
            net = model.model_from_transfer_state(args.harnet_repo.resolve(), state, device)
            loader = method.make_patient_eval_loader(arrays, ids, cfg['eval_patient_batch_size'], cfg['seed'])
            _, _, pred = evaluation.evaluate_patient_level(net, loader, device)
            assert set(pred['subject']) == groups['test'] and len(pred)==27
            predictions.append(pred)
            del net
            print(f'[PASS] Fold {fold}: 27 held-out participants')
        oof = pd.concat(predictions, ignore_index=True)
        assert len(oof)==135 and oof['subject'].nunique()==135
        assert set(oof['subject']) == set(arrays['subject'])
        correct = int((oof['y_true']==oof['y_pred']).sum())
        metrics = evaluation.metrics_dict(oof['y_true'], oof['y_pred'], float(oof['patient_nll'].mean()))
        print(json.dumps({'correct':correct,'total':len(oof),'metrics':metrics}, indent=2))
        print('No patient-level files exported; temporary preprocessing files removed.')

if __name__ == '__main__':
    main()
