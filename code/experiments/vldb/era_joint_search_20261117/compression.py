"""Full-file encoding of predeclared conditions, without downstream scores."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import resource
import time

from . import runtime as rt

FAMILIES = ('native_E','E','ER','EA','ERA')
GRID = [2.**(-k/2.) for k in range(13)]
BACKENDS = ('sz3','zfp')

def spec(dataset, backend, L, family, epsilon, rho=-1., tau=-1., origin='grid'):
    """Describe one arbitrary joint operating point with a stable identity.

    Family names describe enabled contracts, rather than particular thresholds.
    Disabled R/A are canonically -1; E therefore uses exactly the unchanged
    framework-E inner search and stream path. No thresholds are inferred.
    """
    if not isinstance(dataset,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',dataset):
        raise ValueError('Dataset must be a safe nonempty artifact identifier')
    if backend not in BACKENDS:
        raise ValueError('Unsupported backend: ' + str(backend))
    if family not in (*FAMILIES,'lossless'):
        raise ValueError(family)
    if isinstance(L,bool) or int(L)!=L or L<1:
        raise ValueError('L must be a positive integer')
    epsilon,rho,tau=map(float,(epsilon,rho,tau))
    if not all(math.isfinite(v) for v in (epsilon,rho,tau)):
        raise ValueError('All thresholds must be finite')
    if family == 'lossless':
        epsilon, rho, tau = 0., 1., 0.
    else:
        if epsilon<=0:
            raise ValueError('Lossy epsilon must be positive')
        if rho<0:
            rho=-1.
        elif rho>1:
            raise ValueError('Enabled rho must lie in [0,1]')
        if tau<0:
            tau=-1.
        expected={'native_E':(False,False),'E':(False,False),
                  'ER':(True,False),'EA':(False,True),'ERA':(True,True)}[family]
        if (rho>=0,tau>=0)!=expected:
            raise ValueError('Family and enabled R/A contracts disagree')
    value = dict(dataset=dataset, backend=backend, L=int(L), family=family,
                 epsilon=float(epsilon), rho=rho, tau=tau,
                 framework=family not in ('native_E','lossless'))
    value['condition_id'] = f'{dataset}_{backend}_L{L}_{family}_{rt.digest(value)[:12]}'
    # origin is descriptive, excluded from condition identity.
    return dict(value, origin=origin)

def roster(metadata, epsilon_grid, rho_grid, tau_grid, backends=BACKENDS,
           include_lossless=True):
    """Build an explicitly requested grid; always include disabled contracts.

    The protocol owns the supplied grids. This helper does not choose or adapt
    scientific thresholds and never reads data values or downstream scores.
    """
    rho_grid=list(map(float,rho_grid));tau_grid=list(map(float,tau_grid))
    if not all(math.isfinite(v) for v in (*rho_grid,*tau_grid)):
        raise ValueError('All grid thresholds must be finite')
    rhos=sorted(set([-1.,*[v if v>=0 else -1. for v in rho_grid]]))
    taus=sorted(set([-1.,*[v if v>=0 else -1. for v in tau_grid]]))
    epsilons=sorted(set(map(float,epsilon_grid)),reverse=True)
    output=[]
    for dataset,meta in metadata.items():
        for backend in backends:
            for L in meta['L_values']:
                for epsilon in epsilons:
                    output.append(spec(dataset,backend,L,'native_E',epsilon))
                    for rho in rhos:
                        for tau in taus:
                            family='ERA' if rho>=0 and tau>=0 else ('ER' if rho>=0 else ('EA' if tau>=0 else 'E'))
                            output.append(spec(dataset,backend,L,family,epsilon,rho,tau))
                if include_lossless:
                    output.append(spec(dataset,backend,L,'lossless',0.))
    return output

def input_values(metadata, dataset, split):
    import numpy as np
    path = Path(metadata[dataset]['splits'][split]['values_path'])
    if not path.is_absolute():
        path = rt.DATA / path
    x = np.load(path, mmap_mode='r', allow_pickle=False)
    if x.dtype != np.float32 or x.ndim != 2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise RuntimeError('Expected finite float32 windows: ' + str(path))
    return x

def lossless(codec, x, s):
    records = [dict(kind=0, cap=0., base=codec.zstd.ZstdCompressor(level=3).compress(row.tobytes()),
                    correction=b'', count=0) for row in x[:,0,:]]
    return codec._frame(s['backend'], x.shape, 0., 0., 1., s['L'], records)[0]


def frame_complete(container, payload, metadata, split, shape, dataset):
    """Charge every decoder normalization parameter in the actual JZF1 header."""
    full,outer=container.frame(payload,dict(task='classification',mean=metadata.get('mean',0.),
                          std=metadata.get('std',1.),channel=dataset),split,shape)
    context=metadata['splits'][split].get('normalization_context')
    if context is None:
        return full,outer,0
    # JSON round-trip owns an immutable-by-convention copy and rejects NaNs.
    context=json.loads(json.dumps(context,sort_keys=True,allow_nan=False))
    if not isinstance(context.get('kind'),str) or not context['kind']:
        raise ValueError('Normalization context requires a named convention')
    records=context.get('records',[])
    ids=[r['id'] for r in records]
    window_ids=context.get('window_record_ids',[])
    if len(ids)!=len(set(ids)) or len(window_ids)!=shape[0] or not set(window_ids).issubset(set(ids)):
        raise ValueError('Normalization context record/window mapping is incomplete')
    if any(not math.isfinite(float(r['mean'])) or not math.isfinite(float(r['std'])) or float(r['std'])<=0 for r in records):
        raise ValueError('Normalization context requires finite means and positive scales')
    parsed,inner=container.unframe(full)
    if parsed!=outer or inner!=payload:
        raise RuntimeError('Original outer container differs before adding normalization context')
    outer=dict(outer,normalization_context=context)
    header=json.dumps(outer,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    if len(header)>65536:
        raise ValueError('Complete normalization header exceeds JZF1 65536-byte limit')
    augmented=container.HEAD.pack(b'JZF1',len(header))+header+inner
    return augmented,outer,len(augmented)-len(full)

def check_chunk(folder, s, split, source_sha, binding):
    receipt = rt.read(folder / 'COMPLETE.json')
    expected = {k:v for k,v in s.items() if k != 'origin'}
    if (receipt['spec'] != expected or receipt['split'] != split
            or receipt['source_sha256'] != source_sha or receipt['protocol_sha256'] != binding):
        raise RuntimeError('Chunk binding mismatch: ' + str(folder))
    for name, digest in receipt['files'].items():
        if rt.sha(folder / name) != digest:
            raise RuntimeError('Chunk checksum mismatch: ' + str(folder/name))
    return receipt

def chunk_task(task):
    codec, _ = rt.setup()
    import numpy as np
    metadata, dataset, backend, split, start, stop, specs, binding, out_root, cache_root = task
    out_root, cache_root = Path(out_root), Path(cache_root)
    x = np.ascontiguousarray(input_values(metadata,dataset,split)[start:stop,None,:])
    source_sha = hashlib.sha256(x.tobytes()).hexdigest()
    cache = None
    completed = []
    error = None
    try:
        for s in specs:
            folder = out_root/'chunks'/split/s['condition_id']/f'{start:05d}_{stop:05d}'
            if (folder/'COMPLETE.json').exists():
                completed.append(check_chunk(folder,s,split,source_sha,binding))
                continue
            rt.space_check()
            if cache is None:
                cache = rt.native_cache(cache_root/dataset/split/backend/f'{start:05d}_{stop:05d}.sqlite3')
            started = time.perf_counter()
            with rt.temporary_codec_folder() as tmp:
                if s['family'] == 'lossless':
                    payload = lossless(codec,x,s)
                    rebuilt = codec.decode(payload,tmp)
                    checks = codec.audit(x,rebuilt,0.,0.,1.,s['L'])
                    evidence = dict(audit=checks,lossless=True)
                else:
                    encoded = codec.encode(backend,x,s['epsilon'],s['tau'],s['rho'],s['L'],
                                           s['framework'],tmp,native_cache=cache)
                    payload, rebuilt, evidence = encoded.payload, encoded.reconstruction, encoded.metadata
                    checks = evidence['audit']
            valid = checks['numerical_pass_windows'] == len(x)
            if (s['framework'] or s['family']=='lossless') and not valid:
                raise RuntimeError('Enabled numerical constraints failed: ' + s['condition_id'])
            if not np.isfinite(rebuilt).all():
                raise RuntimeError('Nonfinite reconstruction')
            rt.write_bytes(folder/'stream.jzp',payload)
            rt.save_npy(folder/'decoded.npy',rebuilt)
            rt.write(folder/'metadata.json',evidence)
            receipt = dict(spec={k:v for k,v in s.items() if k!='origin'},split=split,start=start,stop=stop,
                source_sha256=source_sha,protocol_sha256=binding,numerical_valid=valid,
                seconds=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                files={name:rt.sha(folder/name) for name in ('stream.jzp','decoded.npy','metadata.json')},
                completed_utc=rt.now())
            rt.write(folder/'COMPLETE.json',receipt)
            completed.append(receipt)
            print(json.dumps(dict(stage='chunk',split=split,condition=s['condition_id'],start=start,stop=stop,
                                  seconds=receipt['seconds'])),flush=True)
    except BaseException as exc:
        error = exc
        raise
    finally:
        if cache is not None:
            try:
                cache.close()
            except BaseException:
                if error is None:
                    raise
                import traceback
                rt.write(rt.RUN/'failures'/f'cache_backup_{os.getpid()}_{time.time_ns()}.json',
                         dict(error=traceback.format_exc(),original_error=repr(error),utc=rt.now()))
    return dict(dataset=dataset,backend=backend,split=split,start=start,stop=stop,conditions=len(completed))

def compress(metadata, specs, split, workers, binding, out_root=None, cache_root=None, stage=None):
    if isinstance(workers,bool) or int(workers)!=workers or not 1<=workers<=4:
        raise ValueError('Use one to four single-thread workers')
    if len({s['condition_id'] for s in specs})!=len(specs):
        raise ValueError('Duplicate condition IDs in compression roster')
    out_root = rt.RESULTS if out_root is None else Path(out_root)
    cache_root = rt.WORK/'native_cache' if cache_root is None else Path(cache_root)
    tasks=[]
    for (dataset,backend), grouped in itertools.groupby(sorted(specs,key=lambda s:(s['dataset'],s['backend'])),
                                                       key=lambda s:(s['dataset'],s['backend'])):
        selected=list(grouped)
        n=len(input_values(metadata,dataset,split))
        tasks += [(metadata,dataset,backend,split,start,min(n,start+rt.CHUNK),selected,binding,
                   str(out_root),str(cache_root)) for start in range(0,n,rt.CHUNK)]
    finished=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(chunk_task,t):t for t in tasks}
        try:
            for future in as_completed(futures):
                result=future.result();finished+=1
                rt.write(rt.RUN/'STATUS.json',dict(phase=stage or f'{split}_compression',
                    groups_completed=finished,groups_total=len(tasks),last_group=result,updated_utc=rt.now()))
        except BaseException:
            for f in futures:
                f.cancel()
            pool.shutdown(wait=True,cancel_futures=True)
            raise

def assemble(metadata, specs, split, binding, out_root=None):
    codec, container=rt.setup()
    import numpy as np
    out_root=rt.RESULTS if out_root is None else Path(out_root)
    rows=[]
    for s in specs:
        folder=out_root/'assembled'/split/s['condition_id']
        receipt_path=folder/'COMPLETE.json'
        if receipt_path.exists():
            receipt=rt.read(receipt_path)
            if receipt['protocol_sha256']!=binding or receipt['spec']!={k:v for k,v in s.items() if k!='origin'}:
                raise RuntimeError('Assembled receipt binding mismatch')
            for name,digest in receipt['files'].items():
                if rt.sha(folder/name)!=digest:
                    raise RuntimeError('Assembled checksum mismatch')
            rows.append(receipt['cost']);continue
        rt.space_check()
        x=np.ascontiguousarray(input_values(metadata,s['dataset'],split)[:,None,:])
        records=[];parts=[]
        for start in range(0,len(x),rt.CHUNK):
            stop=min(len(x),start+rt.CHUNK)
            chunk=out_root/'chunks'/split/s['condition_id']/f'{start:05d}_{stop:05d}'
            check_chunk(chunk,s,split,hashlib.sha256(x[start:stop].tobytes()).hexdigest(),binding)
            header,rec=codec.unframe((chunk/'stream.jzp').read_bytes())
            if header!=dict(codec=s['backend'],shape=(stop-start,1,x.shape[-1]),epsilon=s['epsilon'],
                            tau=s['tau'],rho=s['rho'],max_lag=s['L']):
                raise RuntimeError('Chunk inner header differs')
            records.extend(rec);parts.append(np.load(chunk/'decoded.npy',allow_pickle=False))
        expected=np.concatenate(parts,axis=0)
        payload,_=codec._frame(s['backend'],x.shape,s['epsilon'],s['tau'],s['rho'],s['L'],records)
        md=metadata[s['dataset']]
        full,outer,context_bytes=frame_complete(container,payload,md,split,x.shape,s['dataset'])
        rt.write_bytes(folder/'stream.jzf',full)
        with rt.temporary_codec_folder() as tmp:
            decoded,restored_meta=container.decode((folder/'stream.jzf').read_bytes(),tmp)
        if restored_meta!=outer or not np.array_equal(decoded.view('u4'),expected.view('u4')):
            raise RuntimeError('Independent complete-file decode differs')
        checks=codec.audit(x,decoded,s['epsilon'],s['tau'],s['rho'],s['L'])
        valid=checks['numerical_pass_windows']==len(x)
        if (s['framework'] or s['family']=='lossless') and not valid:
            raise RuntimeError('Assembled enabled constraints failed')
        if s['family']=='lossless' and not np.array_equal(x.view('u4'),decoded.view('u4')):
            raise RuntimeError('Lossless reconstruction differs from input')
        rt.save_npy(folder/'decoded.npy',decoded[:,0,:])
        rt.write(folder/'audit.json',checks)
        row=dict(**s,split=split.upper(),full_bytes=len(full),raw_bytes=x.nbytes,n_windows=len(x),
            CR=x.nbytes/len(full),numerical_valid=bool(valid),max_E=checks['max_abs_error'],
            min_R=checks['min_pearson'],max_A=checks['max_acf_error'],
            enabled_numerical_pass=checks['numerical_pass_windows'],enabled_strict_pass=checks['strict_pass_windows'],
            lossless_windows=sum(r['kind']==0 for r in records),repair_values=sum(r['count'] for r in records),
            reconstruction_path=str(folder/'decoded.npy'),stream_path=str(folder/'stream.jzf'),
            stream_sha256=rt.sha(folder/'stream.jzf'),reconstruction_sha256=rt.sha(folder/'decoded.npy'),
            mean=outer['mean'],std=outer['std'],normalization_context_bytes=context_bytes,
            normalization_context_sha256=rt.digest(outer['normalization_context']) if 'normalization_context' in outer else None)
        rt.write(receipt_path,dict(protocol_sha256=binding,spec={k:v for k,v in s.items() if k!='origin'},cost=row,
            files={n:rt.sha(folder/n) for n in ('stream.jzf','decoded.npy','audit.json')},completed_utc=rt.now()))
        rows.append(row)
        print(json.dumps(dict(stage='assembled',split=split,condition=s['condition_id'],CR=row['CR'],valid=valid)),flush=True)
    return rows
