"""Train a separate retail intent router using the public Bitext dataset."""
import argparse, hashlib, json, re
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.dummy import DummyClassifier
import joblib

SOURCE="https://huggingface.co/datasets/bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset"
def main(path):
    df=pd.read_csv(path)
    df=df.dropna(subset=["instruction","intent"]).copy()
    raw=len(df)
    # Normalize exact text duplicates before splitting, discard conflicting labels.
    df["norm"]=df.instruction.str.lower().str.replace(r"[^a-z0-9 ]"," ",regex=True).str.replace(r"\s+"," ",regex=True).str.strip()
    conflicts=df.groupby("norm").intent.nunique()
    df=df[~df.norm.isin(conflicts[conflicts>1].index)].drop_duplicates("norm")
    Xtr,Xte,ytr,yte=train_test_split(df.instruction,df.intent,test_size=.2,random_state=37,stratify=df.intent)
    assert not set(df.loc[Xtr.index,"norm"]) & set(df.loc[Xte.index,"norm"])
    model=make_pipeline(FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),
        ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=100000))]),
        LinearSVC(C=1.0,class_weight="balanced",random_state=37))
    model.fit(Xtr,ytr)
    pred=model.predict(Xte)
    scores=classification_report(yte,pred,output_dict=True,zero_division=0)
    baseline=DummyClassifier(strategy="most_frequent").fit(Xtr,ytr).predict(Xte)
    report={"source":SOURCE,"dataset_license":"CDLA-Sharing-1.0","dataset_kind":"publisher-described hybrid synthetic text; not Kim production tickets",
            "data_sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),"raw_rows":raw,"unique_rows":len(df),"intents":int(df.intent.nunique()),
            "train_rows":len(Xtr),"test_rows":len(Xte),"majority_accuracy":accuracy_score(yte,baseline),"accuracy":accuracy_score(yte,pred),"macro_f1":scores["macro avg"]["f1-score"],"classification_report":scores,
            "limitation":"Random stratified text split after exact normalized dedup; template and paraphrase overlap may remain. Intent classification is not resolution accuracy."}
    Path("results").mkdir(exist_ok=True)
    Path("results/intent-benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    joblib.dump(model,"results/retail_intent_router.joblib")
    print(json.dumps({k:v for k,v in report.items() if k!="classification_report"},indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("csv");args=parser.parse_args();main(args.csv)
