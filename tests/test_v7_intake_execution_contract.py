from contextlib import nullcontext
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_optimizer.config import AppConfig
from kernel_optimizer.project import intake, workflow
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer import project_cli
from kernel_optimizer.runtime import distributed_contract as contract


@pytest.fixture
def registry(monkeypatch):
    names = {'transport_plugin': True, 'gloo': True, 'unbuilt': False}

    def available(value):
        if ':' in value:
            parts = [p.split(':') for p in value.split(',')]
            if any(len(p) != 2 for p in parts):
                raise ValueError('invalid composite')
            return all(names.get(p[1], False) for p in parts)
        return names.get(value, False)

    dist = SimpleNamespace(is_available=lambda: True,
                           is_backend_available=available,
                           Backend=SimpleNamespace(backend_list=list(names)))
    monkeypatch.setattr(contract, '_distributed', lambda: dist)
    return dist


def test_runtime_registry_accepts_plugins_and_composites_without_aliases(registry):
    contract.validate_process_group_backend(None)
    contract.validate_process_group_backend('transport_plugin')
    contract.validate_process_group_backend('cpu:gloo,cuda:transport_plugin')
    for value in ('application_executor', 'unbuilt'):
        with pytest.raises(ValueError, match='No substitute was selected'):
            contract.validate_process_group_backend(value)
    with pytest.raises(ValueError, match='Invalid worker process-group'):
        contract.validate_process_group_backend('cpu:gloo:bad')
    assert contract.process_group_capabilities()['backends']['transport_plugin']


@pytest.fixture
def retained(tmp_path, monkeypatch, registry):
    source = tmp_path/'source'; source.mkdir()
    raw = b'def main(): return 1\n'; (source/'entry.py').write_bytes(raw)
    old = tmp_path/'old.intake'; old.mkdir(); snapshot=old/'source';snapshot.mkdir()
    (old/'events.jsonl').write_text('')
    (snapshot/'entry.py').write_bytes(raw)
    intent = {'project':str(source), 'goal':'Reduce complete invocation time',
              'command':'python entry.py', 'context':[], 'project_ref':None}
    proposal = intake.IntakeProposal(status='ready', description={
        'entry':'entry.py', 'files':['entry.py'], 'invocation':'one complete call',
        'objective':{'name':'elapsed_ms','unit':'ms','direction':'minimize'},
        'workload':{'engine_executor':'application_executor'},
        'quality':{'atol':0,'rtol':0}, 'device_count':2,
        'distributed_backend':'application_executor'}, evidence={}, assumptions=[], questions=[])
    request=ProjectRequest(source_root=snapshot, entry='entry.py', files=['entry.py'],
        goal=intent['goal'], objective=proposal.description.objective.model_dump(),
        workload=proposal.description.workload, quality={'atol':0,'rtol':0},
        devices=['GPU-A','GPU-B'], distributed_backend='application_executor', lease_dir=tmp_path/'leases')
    for name, value in {'intent.json':intent,'result.json':{'status':'ready','proposal':proposal.model_dump()},
                        'resolved-request.json':request.portable(),
                        'source-manifest.json':{'files':[{'path':'entry.py','sha256':hashlib.sha256(raw).hexdigest()}]}}.items():
        (old/name).write_text(json.dumps(value))
    environment={'devices':['GPU-A','GPU-B'],'lease_dir':str(tmp_path/'leases'),'tools':{},'profiling':{},'worker_timeout_s':600,
                 'process_group':contract.process_group_capabilities()}
    monkeypatch.setattr(intake,'deployment',lambda config:environment)
    monkeypatch.setattr(intake,'Runtime',lambda *a,**k:nullcontext(None))
    calls=[]; state={'needs_input':False}
    class Agents:
        def __init__(self,runtime,store): self.root=store.run_dir
        def generate(self,role,inputs,prompt,outputs,*,feedback,validator):
            calls.append((inputs,feedback))
            assert json.loads(inputs['previous-intake.json'])==proposal.model_dump()
            assert 'application_executor' in feedback and 'No substitute was selected' in feedback
            assert 'expected_backend' not in feedback
            result=proposal.model_copy(deep=True)
            if state['needs_input']:
                result.status='needs_input';result.description=None;result.questions=['Which source transport is required?']
            else:
                result.description.distributed_backend='transport_plugin'
            sandbox=self.root/'sandbox';sandbox.mkdir()
            (sandbox/'intake.json').write_text(result.model_dump_json())
            validator(sandbox)
            return sandbox,{'role':role,'contract_repairs':0}
    monkeypatch.setattr(intake,'ProjectAgents',Agents)
    args={**intent,'output':tmp_path/'new','repair_from':old}
    before={str(p.relative_to(old)):p.read_bytes() for p in old.rglob('*') if p.is_file()}
    return old,args,before,calls,state,request


def test_explicit_contract_repair_retains_old_request_and_source(retained):
    old,args,before,calls,state,_=retained
    result=intake.prepare_request(AppConfig(),**args)
    assert result['status']=='ready' and len(calls)==1
    request=json.loads(Path(result['request']).read_bytes())
    assert request['distributed_backend']=='transport_plugin'
    assert request['workload']=={'engine_executor':'application_executor'}
    assert request['quality']=={'atol':0.0,'rtol':0.0}
    assert {str(p.relative_to(old)):p.read_bytes() for p in old.rglob('*') if p.is_file()}==before
    assert (Path(result['intake'])/'contract-repair.json').exists()


def test_unresolved_repair_does_not_publish_request_or_retry(retained):
    old,args,before,calls,state,_=retained;state['needs_input']=True
    result=intake.prepare_request(AppConfig(),**args)
    assert result['status']=='needs_input' and 'request' not in result and len(calls)==1
    assert not (Path(result['intake'])/'resolved-request.json').exists()


@pytest.mark.parametrize('change', ['intent','source','already_valid','same_output'])
def test_repair_requires_same_task_and_an_actual_current_rejection(retained,change):
    old,args,_,calls,_,_=retained
    if change=='intent':args['goal']='Different task'
    elif change=='source':(Path(args['project'])/'entry.py').write_text('changed source')
    elif change=='already_valid':
        result=json.loads((old/'result.json').read_bytes())
        result['proposal']['description']['distributed_backend']='transport_plugin'
        (old/'result.json').write_text(json.dumps(result))
    else:args['output']=old.with_suffix('')
    with pytest.raises(ValueError):intake.prepare_request(AppConfig(),**args)
    assert not calls


def test_cached_invalid_intake_and_preparation_fail_before_agent_or_worker(retained, tmp_path, monkeypatch):
    old,args,_,calls,_,request=retained
    cached={k:v for k,v in args.items() if k!='repair_from'};cached['output']=old.with_suffix('')
    with pytest.raises(ValueError,match='process_group'):
        intake.prepare_request(AppConfig(),**cached)
    output=tmp_path/'preparation'
    with pytest.raises(ValueError,match='process_group'):
        workflow.ProjectWorkflow(AppConfig(),request,output).prepare()
    assert not output.exists() and not calls


def test_cli_repair_mode_requires_project_intake_only(tmp_path):
    parser=argparse.ArgumentParser();parser.add_argument('--config');parser.add_argument('--override',action='append',default=[])
    project_cli.add_project_parser(parser)
    args=parser.parse_args(['--request',str(tmp_path/'request.json'),'--output',str(tmp_path/'out'),
                            '--repair-intake-from',str(tmp_path/'old')])
    with pytest.raises(ValueError,match='requires only --project --intake-only'):
        project_cli.cmd_optimize_project(args)


def test_cli_contract_repair_dispatches_intake_without_preparation(tmp_path, monkeypatch):
    parser=argparse.ArgumentParser();parser.add_argument('--config');parser.add_argument('--override',action='append',default=[])
    project_cli.add_project_parser(parser)
    args=parser.parse_args(['--project',str(tmp_path/'source'),'--goal','Preserve source semantics',
                           '--output',str(tmp_path/'out'),'--intake-only',
                           '--repair-intake-from',str(tmp_path/'old')])
    calls=[]
    def prepare(config, **kwargs):
        calls.append(kwargs)
        return {'status':'needs_input','questions':['Source guarantee missing']}
    monkeypatch.setattr(intake,'prepare_request',prepare)
    assert project_cli.cmd_optimize_project(args)==2
    assert len(calls)==1 and calls[0]['repair_from']==tmp_path/'old'
