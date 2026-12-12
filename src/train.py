"""Corrected training protocol. Private arrays stay local; output is aggregate-only."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from data_utils import normalize_rows, split_indices

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Local NPZ: X, y, optional groups. Never commit it.')
    parser.add_argument('--variant',choices=['baseline','balanced'],default='baseline')
    parser.add_argument('--output',type=Path,default=Path('runs/local'))
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.epochs<1 or args.batch_size<1: parser.error('Epochs and batch size must be positive.')
    root=Path(__file__).resolve().parents[1]
    out=args.output.resolve()
    if not out.is_relative_to(root/'runs'): parser.error('Output must be under this repository runs/ directory.')
    if out.exists(): parser.error('Use a new output directory for each run.')
    with np.load(args.input,allow_pickle=False) as data:
        x=normalize_rows(data['X']); y=np.asarray(data['y'])
        groups=np.asarray(data['groups']) if 'groups' in data else None
    if len(x)!=len(y): raise ValueError('Feature/label length mismatch.')
    train,val,test=split_indices(y,groups,args.seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    if args.variant=='baseline':
        from baseline_model import build_dnn_model
        from imblearn.over_sampling import RandomOverSampler
        sampler=RandomOverSampler(random_state=args.seed)
    else:
        from balanced_model import build_dnn_model
        from imblearn.over_sampling import SMOTE
        counts=np.bincount(y[train].astype(int),minlength=3)
        targets={c:max(int(counts[c]),int(counts[0]*.60)) for c in (1,2)}
        sampler=SMOTE(sampling_strategy=targets,random_state=args.seed,k_neighbors=min(5,int(counts.min())-1))
        if counts.min()<2: raise ValueError('SMOTE needs at least two training examples per class.')
    xt,yt=sampler.fit_resample(x[train],y[train])
    model=build_dnn_model(300,3,args.variant)
    history=model.fit(xt,tf.keras.utils.to_categorical(yt,3),
        validation_data=(x[val],tf.keras.utils.to_categorical(y[val],3)),
        epochs=args.epochs,batch_size=args.batch_size,verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=15,restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',patience=5,factor=.5)])
    # No true-label feature scaling and no post-hoc test-set threshold adjustment.
    prediction=np.argmax(model.predict(x[test],verbose=0),axis=1)
    report=classification_report(y[test],prediction,labels=[0,1,2],target_names=['class_0','class_1','class_2'],output_dict=True,zero_division=0)
    result={'protocol':'corrected_v1','variant':args.variant,'seed':args.seed,
            'split':'group_disjoint' if groups is not None else 'row_stratified_not_subject_independent',
            'partition_counts':[len(train),len(val),len(test)],'report':report,
            'confusion_matrix':confusion_matrix(y[test],prediction,labels=[0,1,2]).tolist(),
            'history':{k:[float(v) for v in vals] for k,vals in history.history.items()}}
    out.mkdir(parents=True)
    (out/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print('Completed: aggregate metrics saved locally. No inputs, identifiers, predictions or weights exported.')

if __name__=='__main__': main()
