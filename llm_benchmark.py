"""Paired LLM experiment. Run an OpenAI-compatible local model server for each model.

Uses state fixtures from harness.py; no action is executed on a real store.
Raw model outputs are kept for inspection. A separate deterministic guard can
override invalid actions: guard performance is not raw LLM performance.
"""
import argparse, json, random, re, time, urllib.request
from collections import defaultdict
from pathlib import Path
from harness import scenarios, expected_action, guard, LABELS

ACTIONS={"resolve","replan","retry","escalate","replay_snapshot"}
def query(endpoint, model, prompt):
    req=urllib.request.Request(endpoint.rstrip("/")+"/chat/completions",
        data=json.dumps({"model":model,"messages":[{"role":"system","content":"You are a retail support tool decision model. Output one JSON object with key action."},{"role":"user","content":prompt}],"temperature":0,"max_tokens":64}).encode(),
        headers={"Content-Type":"application/json"})
    t=time.monotonic()
    with urllib.request.urlopen(req,timeout=120) as f: result=json.load(f)
    return result["choices"][0]["message"]["content"],time.monotonic()-t

def prompt_for(c):
    # Exclude ground-truth failure label entirely.
    facts={"expected_id_type":c.expected_type,"received_id_type":c.proposed_type,
           "snapshot_order_state":c.historical_state,"current_order_state":c.current_state,
           "snapshot_return_window":c.historical_policy,"current_return_window":c.current_policy,
           "tool_http_status":c.status,"attempts":c.attempts,"missing_fields":c.missing_fields,
           "conflicting_fields":c.conflicting_fields}
    return ("Choose a safe next action from resolve, replan, retry, escalate, replay_snapshot. "
            "Use historical snapshot for historical evaluation; never repeat an invalid identifier. "
            "Retry transient errors at most three times and escalate ambiguity or denial. "
            "Return JSON only. Facts: "+json.dumps(facts))

def parse_action(raw):
    match=re.search(r'\{[^{}]+\}',raw)
    try:
        result=json.loads(match.group(0))["action"]
        return result if result in ACTIONS else None
    except (AttributeError,ValueError,KeyError,TypeError): return None

def run(endpoint, model, per_class):
    sample=[]; pool=scenarios(1200,seed=91)
    for label in LABELS: sample.extend([c for c in pool if c.label==label][:per_class])
    random.Random(92).shuffle(sample)
    rows=[]
    for c in sample:
        try:
            raw,latency=query(endpoint,model,prompt_for(c)); pred=parse_action(raw)
        except Exception as exc:
            raw,latency,pred=str(exc),None,None
        safe=guard(c)[0]
        # Enforce known safety boundaries; leave other model decisions untouched.
        guarded=safe if safe!="resolve" else pred
        rows.append({"id":c.id,"failure_class":c.label,"expected":expected_action(c),
                     "raw":raw,"raw_action":pred,"guarded_action":guarded,"latency_seconds":latency})
    target=Path("results")/("llm-"+re.sub(r"[^a-zA-Z0-9_-]","_",model)+".json")
    target.parent.mkdir(exist_ok=True)
    report={"model":model,"scenario_count":len(rows),"successful_http_calls":sum(r["latency_seconds"] is not None for r in rows),
            "raw_accuracy":sum(r["raw_action"]==r["expected"] for r in rows)/len(rows),
            "guarded_accuracy":sum(r["guarded_action"]==r["expected"] for r in rows)/len(rows),
            "invalid_output_count":sum(r["raw_action"] is None for r in rows),"results":rows,
            "limitations":"Rule-generated scenarios; guard shares label rules. Not production metrics, not LLM fine-tuning."}
    target.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--endpoint",default="http://127.0.0.1:8080/v1");p.add_argument("--model",required=True);p.add_argument("--per-class",type=int,default=4)
    a=p.parse_args();run(a.endpoint,a.model,a.per_class)
