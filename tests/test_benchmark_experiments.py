import json
from unittest.mock import patch
import pytest
from src.agent import benchmark_experiments as b
from src.agent.experiment_router import ScientificExperimentRouter
from src.agent.docker_sandbox import DockerSandbox

@pytest.mark.parametrize('kind,question,title,hypothesis',[
    ('diabetes','Predict diabetes progression with regression','Regression on the diabetes dataset with 442 patients','Predict diabetes progression with regression'),
    ('breast_cancer','Breast cancer classification','Wisconsin breast cancer diagnosis dataset','Predict breast cancer diagnosis')])
def test_routing(kind,question,title,hypothesis):
    paper = {'paper_id':'p1','title':title}
    candidate = {'supporting_paper_id':'p1','hypothesis':hypothesis}
    with patch.object(b.PublicationVerifier,'is_verified_record',return_value=True), patch.object(b,'run_benchmark',return_value={'status':'success'}) as run:
        result = ScientificExperimentRouter().run(question,[candidate],[paper],DockerSandbox(),enabled=True)
        assert result['status']=='completed'
        assert result['supporting_paper_id']=='p1'
        assert run.call_args.args[0]==kind
        assert 'not validation' in result['scope']

def test_unverified_or_unlinked():
    q='Breast cancer classification'
    p={'paper_id':'p1','title':'Wisconsin breast cancer diagnosis'}
    h={'supporting_paper_id':'wrong','hypothesis':q}
    with patch.object(b.PublicationVerifier,'is_verified_record',return_value=False):
        assert b.route_benchmark(q,[h],[p],None)['status']=='skipped_insufficient_evidence'
    with patch.object(b.PublicationVerifier,'is_verified_record',return_value=True):
        assert b.route_benchmark(q,[h],[p],None)['status']=='skipped_no_matching_hypothesis'
        h['supporting_paper_id']='p1'
        assert b.route_benchmark(q,[h],[p],None)['status']=='blocked'

def test_dataset_specific_gate():
    with patch.object(b.PublicationVerifier,'is_verified_record',return_value=True):
        p={'paper_id':'p1','title':'Breast cancer diagnosis in an unrelated cohort'}
        assert b.route_benchmark('Breast cancer classification',[],[p],None)['status']=='skipped_insufficient_evidence'

@pytest.mark.parametrize('kind,n', [('diabetes',89),('breast_cancer',114)])
def test_training_payload_and_metrics(kind,n):
    import ast
    sandbox=DockerSandbox()
    with patch.object(sandbox,'execute',return_value={'status':'success','output':json.dumps({'predictions':[0.5]*n})}) as execute:
        report=b.run_benchmark(kind,sandbox)
        payload=ast.literal_eval(execute.call_args.args[0].splitlines()[0].split(' = ',1)[1])
        assert set(payload)=={'X','y','holdout_X','classification'}
        assert len(payload['holdout_X'])==n
        assert len(payload['y'])==report['training_samples']
        assert report['holdout_labels_sent_to_sandbox'] is False
        assert report['holdout_samples']==n
        assert report['status']=='success'
        assert report['bootstrap_replicates']==500

def test_sandbox_failure_not_completed():
    sandbox=DockerSandbox()
    with patch.object(sandbox,'execute',return_value={'status':'blocked','error':'Docker offline'}):
        assert b.run_benchmark('diabetes',sandbox)['status']=='blocked'
    with pytest.raises(ValueError):
        b.run_benchmark('diabetes',object())
