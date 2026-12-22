"""Run the same benchmark using actual GGUF models on CPU."""
import argparse,json,time,re,random,hashlib
from pathlib import Path
from llama_cpp import Llama
from harness import scenarios, LABELS, expected_action, guard
from llm_benchmark import prompt_for,parse_action

def run(model_path, model_name, per_class):
    model=Llama(model_path=model_path,n_ctx=1024,n_threads=2,n_batch=128,verbose=False,seed=37)
    cases=scenarios(1200,seed=91)
    selected=[]
    for label in LABELS: selected.extend([c for c in cases if c.label==label][:per_class])
    random.Random(92).shuffle(selected)
    rows=[]
    for c in selected:
        start=time.monotonic()
        result=model.create_chat_completion(messages=[
            {"role":"system","content":"You are a retail support tool decision model. Output one JSON object with key action."},
            {"role":"user","content":prompt_for(c)}],temperature=0,max_tokens=40)
        elapsed=time.monotonic()-start
        raw=result["choices"][0]["message"]["content"]
        pred=parse_action(raw)
        safe=guard(c)[0]
        guarded=safe if safe!="resolve" else pred
        row={"id":c.id,"failure_class":c.label,"expected":expected_action(c),"raw":raw,"raw_action":pred,"guarded_action":guarded,"latency_seconds":elapsed}
        rows.append(row)
        print(model_name,c.id,c.label,pred,guarded,round(elapsed,2),flush=True)
    report={"model":model_name,"scenarios":len(rows),"temperature":0,"n_threads":2,"seed":37,"raw_accuracy":sum(r["raw_action"]==r["expected"] for r in rows)/len(rows),
        "guarded_accuracy":sum(r["guarded_action"]==r["expected"] for r in rows)/len(rows),
        "invalid_outputs":sum(r["raw_action"] is None for r in rows),"rows":rows,"limitations":"Synthetic, rule-defined scenarios; deterministic guard shares ground-truth rules. CPU inference, not model fine-tuning or production agent performance."}
    path=Path("results")/f"llm-{model_name}.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--path",required=True);p.add_argument("--name",required=True);p.add_argument("--per-class",type=int,default=2);a=p.parse_args();run(a.path,a.name,a.per_class)
