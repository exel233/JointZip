"""Read-only numerical review of saved pilot artifacts; never re-encodes data."""
from __future__ import annotations
import json
from pathlib import Path
from . import runtime as rt
from . import compression as cp


def pearson_rows(a,b):
    import numpy as np
    a=np.asarray(a,np.float64); b=np.asarray(b,np.float64)
    ac=a-a.mean(axis=1,keepdims=True)
    bc=b-b.mean(axis=1,keepdims=True)
    den=np.sqrt(np.einsum('ij,ij->i',ac,ac)*np.einsum('ij,ij->i',bc,bc))
    return np.divide(np.einsum('ij,ij->i',ac,bc),den,out=np.zeros_like(den),where=den>1e-15)


def pilot_review():
    import numpy as np
    codec,container=rt.setup()
    receipt=rt.read(rt.RUN/'PILOT_COMPLETE.json')
    root=Path(receipt['output'])
    preparation=rt.read(rt.DATA/'PREPARATION.json')
    costs=rt.read(root/'COSTS.json')
    errors=[]
    checked=[]
    decoded_files=[]
    for c in costs:
        cid=c['condition_id']
        x=cp.input_values(preparation['datasets'],c['dataset'],'val')[receipt['indices'][c['dataset']]]
        y=np.load(c['reconstruction_path'],allow_pickle=False)
        data=Path(c['stream_path']).read_bytes()
        outer,inner=container.unframe(data)
        if len(data)!=c['full_bytes'] or x.nbytes!=c['raw_bytes']:
            errors.append('independent byte accounting mismatch: '+cid)
        if rt.sha(c['stream_path'])!=c['stream_sha256'] or rt.sha(c['reconstruction_path'])!=c['reconstruction_sha256']:
            errors.append('independent artifact hash mismatch: '+cid)
        if list(y.shape)!=[outer['shape'][0],outer['shape'][2]] or y.shape!=x.shape:
            errors.append('independent shape mismatch: '+cid)
        e=np.max(np.abs(x.astype(float)-y.astype(float)),axis=1)
        r=pearson_rows(x,y)
        energy=np.sum((x.astype(float)-x.astype(float).mean(axis=1,keepdims=True))**2,axis=1)
        r=np.where(energy<=1e-15,np.all(x==y,axis=1),r)
        a=np.max(np.stack([np.abs(pearson_rows(x[:,:-k],x[:,k:])-pearson_rows(y[:,:-k],y[:,k:]))
                          for k in range(1,c['L']+1)]),axis=0)
        independent=(e<=c['epsilon']+64*np.finfo(float).eps)
        if c['rho']>=0: independent &= r+2e-12>=c['rho']
        if c['tau']>=0: independent &= a<=c['tau']+2e-12
        if bool(independent.all())!=c['numerical_valid']:
            errors.append('independent constraint validity mismatch: '+cid)
        for measured,reported in [(float(e.max()),c['max_E']),(float(r.min()),c['min_R']),(float(a.max()),c['max_A'])]:
            if abs(measured-reported)>2e-10:
                errors.append('independent numerical measurement mismatch: '+cid)
        if c['family']=='lossless' or (c['family']=='ERA' and c['rho']==.999 and c['epsilon']==1.):
            with rt.temporary_codec_folder() as temp:
                actual,meta=container.decode(data,temp)
            if meta!=outer or not np.array_equal(actual[:,0,:].view('u4'),y.view('u4')):
                errors.append('second independent complete decode mismatch: '+cid)
            decoded_files.append(cid)
        checked.append(dict(condition_id=cid,full_bytes=len(data),valid=bool(independent.all()),
            max_E=float(e.max()),min_R=float(r.min()),max_A=float(a.max())))
    rows_path=root/'INDEPENDENT_NUMERICAL_ROWS.json'
    rt.write(rows_path,checked)
    value=dict(passed=not errors,errors=errors,conditions=len(costs),
        native_invalid_conditions=sum(c['family']=='native_E' and not c['numerical_valid'] for c in costs),
        complete_files_independently_redecoded=decoded_files,independent_vectorized_float64_formulas=True,
        saved_predictions_and_fullfiles_only=True,encoding_calls=0,TEST_accessed=False,
        rows_path=str(rows_path),rows_sha256=rt.sha(rows_path),pilot_sha256=rt.sha(rt.RUN/'PILOT_COMPLETE.json'))
    rt.write(rt.RUN/'PILOT_INDEPENDENT_REVIEW.json',value)
    return value


if __name__=='__main__':
    print(json.dumps(pilot_review(),ensure_ascii=False,indent=2))
