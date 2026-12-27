"""Unit fixture only; never use dummy bytes as model weights."""
import hashlib,json
from backend import service

def test_synthetic_gate_separates_domains(tmp_path,monkeypatch):
    monkeypatch.setattr(service,"RESULTS",tmp_path)
    folder=tmp_path/"baseline-synthetic";folder.mkdir()
    ck=folder/"best.pt";ck.write_bytes(b"unit-test-only")
    report={"Data domain":"synthetic-pseudowhisper","Evaluation":"synthetic-held-out-speakers","Utterances":1,"Speakers":1,"WER":1.0,"CER":1.0,"Speaker cosine":0.1,"Checkpoint SHA256":hashlib.sha256(ck.read_bytes()).hexdigest()}
    (folder/"metrics.json").write_text(json.dumps(report))
    assert service.validated_synthetic_checkpoint("baseline")
    assert not service.validated_checkpoint("baseline")
    report["Data domain"]="real-consented-pair";(folder/"metrics.json").write_text(json.dumps(report))
    assert not service.validated_synthetic_checkpoint("baseline")
    report["Data domain"]="synthetic-pseudowhisper";report["Checkpoint SHA256"]="incorrect";(folder/"metrics.json").write_text(json.dumps(report))
    assert not service.validated_synthetic_checkpoint("baseline")



def test_residual_gate_requires_real_benchmark_and_improvement(tmp_path,monkeypatch):
    monkeypatch.setattr(service,"RESULTS",tmp_path)
    incumbent=tmp_path/"conformer-synthetic";incumbent.mkdir()
    folder=tmp_path/"conformer-residual-synthetic";folder.mkdir()
    ck=folder/"best.pt";ck.write_bytes(b"unit-test-only-residual")
    prior={"Utterances":31,"Speakers":13,"WER":1.14,"Dataset SHA256":"unit-fixture"}
    (incumbent/"metrics.json").write_text(json.dumps(prior))
    report={"Data domain":"synthetic-pseudowhisper","Evaluation":"synthetic-held-out-speakers","model":"residual-conformer","Validation selected":True,"Utterances":31,"Speakers":13,"WER":.4,"CER":.2,"Speaker cosine":.5,"Dataset SHA256":"unit-fixture","Checkpoint SHA256":hashlib.sha256(ck.read_bytes()).hexdigest()}
    (folder/"metrics.json").write_text(json.dumps(report))
    assert service.validated_residual_checkpoint("conformer")
    assert not service.validated_checkpoint("conformer")
    report["WER"]=1.2;(folder/"metrics.json").write_text(json.dumps(report))
    assert not service.validated_residual_checkpoint("conformer")
    report["WER"]=.4;report["Checkpoint SHA256"]="wrong";(folder/"metrics.json").write_text(json.dumps(report))
    assert not service.validated_residual_checkpoint("conformer")
