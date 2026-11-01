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


def test_concurrent_rank_publication_keeps_full_values_and_one_inode(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import tempfile
    cache = tmp_path / 'shared'
    monkeypatch.setenv('KERNEL_OPT_REFERENCE_CACHE', str(cache))
    writers = Barrier(2)
    original = tempfile.mkstemp
    def both_writers_saw_absence(*args, **kwargs):
        value = original(*args, **kwargs)
        if kwargs.get('prefix') == '.blob-':
            writers.wait(timeout=10)
        return value
    monkeypatch.setattr(tempfile, 'mkstemp', both_writers_saw_absence)
    value = torch.arange(50000, dtype=torch.float32).reshape(100, 500)
    def save(rank):
        path = tmp_path / f'reference-rank-{rank}.pt'
        save_reference({'weights': value.clone(), 'loss': float(rank)}, path)
        return load_reference(path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b = list(pool.map(save, [0,1]))
    assert torch.equal(a['weights'], value) and torch.equal(b['weights'], value)
    assert a['loss'] == 0 and b['loss'] == 1
    canonical = next(cache.iterdir())
    alias = tmp_path / 'tensor-objects' / canonical.name
    assert canonical.stat().st_ino == alias.stat().st_ino
    assert canonical.stat().st_nlink == 2
    assert len(list(cache.iterdir())) == len(list(alias.parent.iterdir())) == 1


def test_compressed_full_reference_preserves_special_bits_views_and_raw_reading(tmp_path, monkeypatch):
    import io
    from kernel_optimizer.store.materialization import store_blob, link_immutable_blob
    cache = tmp_path / 'cache'
    monkeypatch.setenv('KERNEL_OPT_REFERENCE_CACHE', str(cache))
    bits = torch.tensor([0, -2147483648, 2139095040, -8388608, 2143289345], dtype=torch.int32)
    value = bits.repeat(1000).view(torch.float32).reshape(1000, 5).t()
    path = tmp_path / 'new.pt'
    save_reference({'full': value, 'loss': 3.0}, path)
    actual = load_reference(path)['full']
    assert actual.shape == value.shape and actual.stride() == value.stride()
    assert torch.equal(actual.contiguous().view(torch.int32), value.contiguous().view(torch.int32))
    assert sum(p.stat().st_size for p in cache.iterdir()) < value.numel() * 4
    # An existing v1 tensor manifest with uncompressed CAS storage still reads.
    stream = io.BytesIO(); torch.save(value, stream)
    blob = store_blob(tmp_path / 'old-cache', stream.getvalue())
    link_immutable_blob(blob, tmp_path / 'tensor-objects' / blob.name)
    torch.save({'format': 'opop.tensor-reference.v1', 'tree': ('tensor', blob.name)}, tmp_path / 'old.pt')
    old = load_reference(tmp_path / 'old.pt')
    assert old.stride() == value.stride()
    assert torch.equal(old.contiguous().view(torch.int32), value.contiguous().view(torch.int32))
