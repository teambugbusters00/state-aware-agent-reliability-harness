"""Independent synthetic evaluation of e-commerce agent recovery."""
import json, random, pathlib
from collections import Counter
from dataclasses import dataclass, asdict
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
import joblib

LABELS = ["ok","wrong_id","stale_state","transient","ambiguous","denied"]
STATES = ["processing","in_transit","delivered","returned","lost"]
@dataclass(frozen=True)
class Case:
    id: str
    merchant: str
    expected_type: str
    proposed_type: str
    historical_state: str
    current_state: str
    historical_policy: int
    current_policy: int
    status: int
    confidence: float
    missing_fields: int
    conflicting_fields: int
    attempts: int
    label: str

def scenarios(n=1200, seed=37):
    rng=random.Random(seed)
    cases=[]
    for i in range(n):
        # Merchant groups held out entirely during the train/test split.
        merchant=f"store-{i%24:02d}"
        kind=rng.choices(LABELS,weights=[32,17,16,15,12,8])[0]
        expected=rng.choice(["order","subscription"])
        proposed=expected
        history=rng.choice(STATES)
        current=history
        hp=rng.choice([14,30,60]); cp=hp
        status=200; confidence=rng.uniform(.62,.99); missing=0; conflict=0
        attempts=rng.randint(0,2)
        if kind=="wrong_id":
            proposed="subscription" if expected=="order" else "order"; status=rng.choice([400,404,422])
        elif kind=="stale_state":
            if rng.random()<.7: current=rng.choice([s for s in STATES if s!=history])
            else: cp=rng.choice([p for p in (14,30,60) if p!=hp])
        elif kind=="transient": status=rng.choice([429,500,502,503,504]); attempts=rng.randint(0,3)
        elif kind=="ambiguous": missing=rng.randint(0,2); conflict=rng.randint(1,2) if not missing else rng.randint(0,1)
        elif kind=="denied": status=rng.choice([401,403])
        # Independent nuisance variation, not a label or train/test identifier.
        if rng.random()<.1: confidence=rng.uniform(.4,.99)
        cases.append(Case(str(i),merchant,expected,proposed,history,current,hp,cp,status,round(confidence,3),missing,conflict,attempts,kind))
    return cases

def features(c):
    return {"expected_type":c.expected_type,"proposed_type":c.proposed_type,
            "historical_state":c.historical_state,"current_state":c.current_state,
            "historical_policy":c.historical_policy,"current_policy":c.current_policy,
            "http_status":str(c.status),"confidence":c.confidence,
            "missing_fields":c.missing_fields,"conflicting_fields":c.conflicting_fields,
            "attempts":c.attempts}

def guard(c):
    """Deterministic safety constraints; never act on model confidence alone."""
    if c.expected_type!=c.proposed_type: return "replan",0
    if c.status in (401,403): return "escalate",0
    if c.missing_fields or c.conflicting_fields: return "escalate",0
    if c.status in (429,500,502,503,504):
        return ("escalate",0) if c.attempts>=3 else ("retry",3-c.attempts)
    if c.historical_state!=c.current_state or c.historical_policy!=c.current_policy:
        return "replay_snapshot",0
    return "resolve",1

def baseline(c):
    # Deliberately naive comparison: retries identical errors up to eleven times,
    # consults current store state, and acts even with incomplete context.
    if c.status>=400: return "retry",11
    return "resolve",1

def expected_action(c):
    return {"ok":"resolve","wrong_id":"replan","stale_state":"replay_snapshot",
            "transient":"retry" if c.attempts<3 else "escalate",
            "ambiguous":"escalate","denied":"escalate"}[c.label]

def score(cases, agent):
    outcomes=[(c,agent(c)) for c in cases]
    return {"cases":len(cases),"action_accuracy":sum(a==expected_action(c) for c,(a,_) in outcomes)/len(cases),
        "invalid_or_denied_calls":sum(n for c,(a,n) in outcomes if c.label in ("wrong_id","denied")),
        "excess_retry_calls":sum(max(n-3,0) for c,(a,n) in outcomes if a=="retry"),
        "wrong_state_resolutions":sum(c.label=="stale_state" and a=="resolve" for c,(a,n) in outcomes),
        "ambiguous_autoresolutions":sum(c.label=="ambiguous" and a=="resolve" for c,(a,n) in outcomes)}

def train():
    cases=scenarios()
    train_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=37).split(cases,groups=[c.merchant for c in cases]))
    train=[cases[i] for i in train_idx]; test=[cases[i] for i in test_idx]
    model=make_pipeline(DictVectorizer(sparse=False),RandomForestClassifier(n_estimators=160,min_samples_leaf=3,class_weight="balanced",random_state=37,n_jobs=2))
    model.fit([features(c) for c in train],[c.label for c in train])
    y=[c.label for c in test]; pred=model.predict([features(c) for c in test])
    report={"dataset":"synthetic, generated from explicit rules; not real customer or LLM traces","seed":37,
            "train_cases":len(train),"test_cases":len(test),
            "train_merchants":sorted(set(c.merchant for c in train)),"test_merchants":sorted(set(c.merchant for c in test)),
            "classifier":{"accuracy":accuracy_score(y,pred),"report":classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(y,pred,labels=LABELS).tolist(),"labels":LABELS},
            "deterministic_baseline":score(test,baseline),"deterministic_guard":score(test,guard)}
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("data").mkdir(exist_ok=True)
    pathlib.Path("data/scenarios.jsonl").write_text("\n".join(json.dumps(asdict(c)) for c in cases)+"\n")
    pathlib.Path("results/benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    joblib.dump(model,"results/failure_classifier.joblib")
    print(json.dumps({k:v for k,v in report.items() if k!="classifier"},indent=2))
    print("Classifier accuracy:",report["classifier"]["accuracy"],"macro F1:",report["classifier"]["report"]["macro avg"]["f1-score"])
    return report

if __name__=="__main__": train()
