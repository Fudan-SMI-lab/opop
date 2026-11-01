"""Precision-policy observation must support independent cuDNN operators."""
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from kernel_optimizer.project.evaluation import math_policy_snapshot


def test_legacy_backend_preserves_flags_and_default_dtype(monkeypatch):
    fake = NS(backends=NS(cuda=NS(matmul=NS(allow_tf32=False)), cudnn=NS(allow_tf32=True)),
              get_default_dtype=lambda: "float32")
    monkeypatch.setitem(sys.modules, "torch", fake)
    before = math_policy_snapshot()
    fake.backends.cudnn.allow_tf32 = False
    assert math_policy_snapshot() != before
    assert before == {"api": "allow_tf32", "matmul": False, "cudnn": True, "default_dtype": "float32"}


def test_supported_getter_errors_are_not_silently_ignored(monkeypatch):
    class Broken:
        @property
        def fp32_precision(self):
            raise RuntimeError("unreadable policy")
    monkeypatch.setitem(sys.modules, "torch", NS(backends=Broken()))
    with pytest.raises(RuntimeError, match="unreadable policy"):
        math_policy_snapshot()


def test_native_split_policy_controls_and_mutation_rejection(tmp_path):
    # Separate process: native PyTorch backend flags are global. No CUDA work.
    script = r'''
import json,sys
from pathlib import Path
import torch
from kernel_optimizer.project.evaluation import _worker_entry,math_policy_snapshot
root=Path(sys.argv[1])
adapter=root/'adapter.py'
adapter.write_text("""import torch
def prepare(c,r):
 torch.backends.cuda.matmul.fp32_precision='ieee'
 torch.backends.cudnn.conv.fp32_precision='ieee'
 torch.backends.cudnn.rnn.fp32_precision='tf32'
 return {'change':r.get('change',False)}
def reset(s): pass
def run(s):
 if s['change']: torch.backends.cudnn.conv.fp32_precision='tf32'
 return torch.tensor([1.,2.],dtype=torch.float32)
def observe(s,r): return r
def metrics(s,r,t): return {'ms':t}
def models(s): return {}
""")
request={'quality':{'atol':0,'rtol':0},'objective':{'name':'ms'},'warmup':0,'repeats':1,'continuous_steps':2}
ctx={'device':'cpu','rank':0,'world_size':1,'output':str(root),'parameters':{'adapter':str(adapter),'request':request,'action':'controls'}}
controls=_worker_entry(ctx)
assert controls['valid']
assert controls['math_policy_initial']['cudnn_conv']=='ieee'
assert controls['math_policy_initial']['cudnn_rnn']=='tf32'
try: torch.backends.cudnn.allow_tf32
except RuntimeError: pass
else: raise AssertionError('native regression fixture no longer raises')
ctx['parameters']['action']='evaluate'
valid=_worker_entry(ctx)
assert valid['valid'] and valid['math_policy_unchanged']
request['change']=True
invalid=_worker_entry(ctx)
assert all(c['passed'] for c in invalid['checks'])
assert not invalid['valid'] and not invalid['math_policy_unchanged']
assert invalid['samples']==[]
before=math_policy_snapshot()
torch.set_default_dtype(torch.float64)
assert math_policy_snapshot()!=before
assert not torch.cuda.is_initialized()
print(json.dumps({'split_policy_supported':True,'changed_policy_rejected':True,'cuda_initialized':False}))
'''
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
