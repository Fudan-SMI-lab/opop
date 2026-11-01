import hashlib
from pathlib import Path
import pytest

torch = pytest.importorskip("torch")
from kernel_optimizer.project.reference_store import save_reference, load_reference


def test_full_reference_values_and_layout_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE",str(tmp_path/"shared"))
    x=torch.arange(84,dtype=torch.float32).reshape(7,12)[:,::3]
    y=torch.tensor([0.,-0.,float('nan'),float('inf')],dtype=torch.bfloat16)
    value=[{"noncontiguous":x,"bits":y,"tokens":torch.arange(5),3:(None,True,b"raw")}]
    path=tmp_path/"reference.pt";save_reference(value,path);actual=load_reference(path)
    assert isinstance(actual,list) and isinstance(actual[0][3],tuple)
    assert actual[0][3] == value[0][3]
    for name in ("noncontiguous","bits","tokens"):
        a,b=actual[0][name],value[0][name]
        assert a.dtype==b.dtype and a.shape==b.shape and a.stride()==b.stride()
        assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def test_rank_references_share_identical_tensors_without_omitting_rank_scalars(tmp_path,monkeypatch):
    cache=tmp_path/"shared";monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE",str(cache))
    tensor=torch.arange(100000,dtype=torch.float32)
    for rank in (0,1):save_reference({"weights":tensor.clone(),"loss":float(rank)},tmp_path/f"reference-rank-{rank}.pt")
    assert len(list(cache.iterdir()))==1
    assert len(list((tmp_path/"tensor-objects").iterdir()))==1
    a=load_reference(tmp_path/'reference-rank-0.pt');b=load_reference(tmp_path/'reference-rank-1.pt')
    assert torch.equal(a['weights'],b['weights']) and a['loss']!=b['loss']
    assert sum(p.stat().st_size for p in tmp_path.glob('reference*.pt')) < tensor.numel()*tensor.element_size()


def test_legacy_references_remain_unchanged(tmp_path,monkeypatch):
    monkeypatch.delenv("KERNEL_OPT_REFERENCE_CACHE",raising=False)
    value=[torch.arange(20),{"score":1.25}]
    path=tmp_path/'reference.pt';save_reference(value,path)
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    assert torch.equal(load_reference(path)[0],value[0])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before


def test_missing_tensor_is_an_error_not_partial_quality(tmp_path,monkeypatch):
    monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE",str(tmp_path/'cache'))
    path=tmp_path/'reference.pt';save_reference(torch.arange(10),path)
    next((tmp_path/'tensor-objects').iterdir()).unlink()
    with pytest.raises(FileNotFoundError):load_reference(path)


def test_container_subclasses_keep_legacy_semantics(tmp_path,monkeypatch):
    monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE",str(tmp_path/'cache'))
    path=tmp_path/'reference.pt';save_reference({'shape':torch.Size([2,3])},path)
    assert type(load_reference(path)['shape']) is torch.Size
