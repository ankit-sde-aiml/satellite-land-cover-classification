"""CPU benchmark with training-only model selection and fixed test evaluation."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, ConfusionMatrixDisplay
from src.data import ROOT, DATA, FEATURES, CENTRAL, LABELS, load

SEED = 42

def model_specs():
    def scaled(estimator):
        return Pipeline([("scale", StandardScaler()), ("model", estimator)])
    return {
        "dummy": (DummyClassifier(strategy="most_frequent"), {}),
        "logistic": (scaled(LogisticRegression(max_iter=2000)), {"model__C":[0.1,1,10]}),
        "knn": (scaled(KNeighborsClassifier()), {"model__n_neighbors":[3,5,11], "model__weights":["uniform","distance"]}),
        "tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth":[5,10,None],"min_samples_leaf":[1,5]}),
        "forest": (RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1), {"max_depth":[10,None],"min_samples_leaf":[1,3]}),
        "svm": (scaled(SVC()), {"model__C":[1,10],"model__gamma":["scale",0.01]})
    }

def feature_sets():
    return {"central":CENTRAL, "neighborhood":FEATURES}

def benchmark(train, test, output, folds=5, jobs=2, specs=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    specs = model_specs() if specs is None else specs
    rows, predictions, selected = [], {}, {}
    for representation, columns in feature_sets().items():
        for name, (model, grid) in specs.items():
            x, y = train[columns], train.label
            start = time.perf_counter()
            search = GridSearchCV(clone(model), grid, cv=cv, scoring="f1_macro", n_jobs=jobs, error_score="raise")
            search.fit(x,y)
            baseline_cv = cross_val_score(clone(model), x,y,cv=cv,scoring="f1_macro",n_jobs=jobs,error_score="raise").mean()
            key = f"{representation}_{name}"
            rows.append({"features":representation,"model":name,"baseline_cv_macro_f1":float(baseline_cv),"cv_macro_f1":float(search.best_score_),"params":json.dumps(search.best_params_,sort_keys=True),"fit_seconds":time.perf_counter()-start})
            selected[key] = search.best_estimator_
    # All model selection is frozen before accessing held-out outcomes.
    table = pd.DataFrame(rows)
    champions = table.loc[table.groupby("features")["cv_macro_f1"].idxmax(),["features","model"]]
    labels = sorted(LABELS)
    for row in rows:
        rep,name = row["features"],row["model"]
        key = f"{rep}_{name}"
        pred = selected[key].predict(test[feature_sets()[rep]])
        predictions[key] = pred
        row.update(test_accuracy=accuracy_score(test.label,pred),test_macro_f1=f1_score(test.label,pred,labels=labels,average="macro",zero_division=0),test_balanced_accuracy=balanced_accuracy_score(test.label,pred))
    table = pd.DataFrame(rows)
    table.to_csv(output/"benchmark.csv",index=False)
    champions.to_csv(output/"selected_by_cv.csv",index=False)
    pd.DataFrame({"truth":test.label.to_numpy(),**predictions}).to_csv(output/"predictions.csv",index=False)
    for rep,name in champions.itertuples(index=False,name=None):
        key=f"{rep}_{name}"
        pred=predictions[key]
        report=classification_report(test.label,pred,labels=labels,output_dict=True,zero_division=0)
        (output/f"{key}_report.json").write_text(json.dumps(report,indent=2))
        fig,ax=plt.subplots(figsize=(6,5))
        ConfusionMatrixDisplay.from_predictions(test.label,pred,labels=labels,ax=ax,colorbar=False)
        ax.set_title(key); fig.tight_layout(); fig.savefig(output/f"{key}_confusion.png",dpi=150); plt.close(fig)
    pivot=table.pivot(index="model",columns="features",values="test_macro_f1")
    pivot["delta_neighborhood_minus_central"]=pivot["neighborhood"]-pivot["central"]
    pivot.to_csv(output/"feature_ablation.csv")
    ax=pivot[["central","neighborhood"]].plot.bar(figsize=(8,4),ylim=(0,1),ylabel="Held-out macro F1")
    ax.figure.tight_layout(); ax.figure.savefig(output/"feature_ablation.png",dpi=150); plt.close(ax.figure)
    return table

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--output",type=Path,default=ROOT/"reports")
    args=parser.parse_args()
    train=load(DATA/"sat.trn",4435)
    test=load(DATA/"sat.tst",2000)
    print(benchmark(train,test,args.output,jobs=args.jobs).to_string(index=False))

if __name__=="__main__":
    main()
