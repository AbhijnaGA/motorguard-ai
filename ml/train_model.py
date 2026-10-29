"""Train and evaluate the MOTORGUARD classifier with run-aware holdout."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from ml.generate_dataset import FEATURES, DATASET_PATH, generate_dataset

ROOT=Path(__file__).resolve().parents[1]
ARTIFACTS=ROOT/"artifacts"
MODEL_PATH=ARTIFACTS/"motor_models.joblib"
METRICS_PATH=ARTIFACTS/"model_metrics.json"


def train(dataset_path: Path = DATASET_PATH) -> dict:
    if not dataset_path.exists():
        generate_dataset()
    df=pd.read_csv(dataset_path)
    missing=[f for f in FEATURES if f not in df.columns]
    if missing: raise ValueError(f"Dataset missing required feature columns: {missing}")
    if "fault_label" not in df.columns: raise ValueError("Dataset needs a fault_label column")
    if "run_id" not in df.columns: df["run_id"]=[f"row-{i}" for i in range(len(df))]
    df=df.dropna(subset=["fault_label"]).copy()
    X=df[FEATURES].replace([np.inf,-np.inf],np.nan)
    y=df["fault_label"].astype(str)
    groups=df["run_id"].astype(str)
    # StratifiedGroupKFold holds entire runs together while aiming to include each class in the test fold.
    if groups.groupby(y).nunique().min()<5:
        raise ValueError("Each class must appear in at least 5 distinct run_id values for 5-fold grouped evaluation.")
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=2026)
    train_idx,test_idx=next(splitter.split(X,y,groups=groups))
    X_train,X_test=X.iloc[train_idx],X.iloc[test_idx]
    y_train,y_test=y.iloc[train_idx],y.iloc[test_idx]

    classifier=Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=260,min_samples_leaf=2,class_weight="balanced_subsample",random_state=2026,n_jobs=-1))])
    classifier.fit(X_train,y_train)
    pred=classifier.predict(X_test)
    classes=list(classifier.named_steps["model"].classes_)
    report=classification_report(y_test,pred,labels=classes,output_dict=True,zero_division=0)
    precision,recall,f1,_=precision_recall_fscore_support(y_test,pred,average="weighted",zero_division=0)

    normal_mask=(y_train=="normal")
    if normal_mask.sum()<10: raise ValueError("Need at least 10 normal rows in training data to train anomaly detector")
    iso=Pipeline([("imputer",SimpleImputer(strategy="median")),("model",IsolationForest(n_estimators=220,contamination=0.05,random_state=2026,n_jobs=-1))])
    iso.fit(X_train.loc[normal_mask])
    normal_scores=iso.decision_function(X_train.loc[normal_mask])
    score_reference={"normal_p05":float(np.quantile(normal_scores,0.05)),"normal_median":float(np.median(normal_scores)),"normal_p95":float(np.quantile(normal_scores,0.95))}
    importances=classifier.named_steps["model"].feature_importances_
    fi=[{"feature":f,"importance":float(v)} for f,v in sorted(zip(FEATURES,importances),key=lambda z:z[1],reverse=True)]
    metrics={"model_version":"motor-rf-1.0","trained_at_utc":pd.Timestamp.now(tz="UTC").isoformat(),"dataset_path":str(dataset_path.relative_to(ROOT) if dataset_path.is_relative_to(ROOT) else dataset_path),"data_source":"SYNTHETIC DEMONSTRATION DATA" if "SYNTHETIC" in str(df.get("data_source",pd.Series([""])).iloc[0]).upper() else "USER-PROVIDED LABELLED DATA — inspect metadata", "dataset_rows":int(len(df)),"train_rows":int(len(train_idx)),"test_rows":int(len(test_idx)),"train_runs":int(groups.iloc[train_idx].nunique()),"test_runs":int(groups.iloc[test_idx].nunique()),"classes":classes,"features":FEATURES,"accuracy":float(accuracy_score(y_test,pred)),"weighted_precision":float(precision),"weighted_recall":float(recall),"weighted_f1":float(f1),"classification_report":report,"confusion_matrix":{"labels":classes,"values":confusion_matrix(y_test,pred,labels=classes).tolist()},"feature_importance":fi,"anomaly_score_reference":score_reference,"limitations":["Synthetic or uploaded data must be validated for provenance and label quality.","Synthetic evaluation is not evidence of real-motor fault detection accuracy.","Predicted class is a possible operating pattern, not a confirmed physical diagnosis.","Classifier probabilities are uncalibrated scores; they are not guaranteed probabilities."]}
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    joblib.dump({"classifier":classifier,"isolation_forest":iso,"features":FEATURES,"classes":classes,"score_reference":score_reference,"model_version":"motor-rf-1.0","metadata":{"data_source":metrics["data_source"]}},MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(f"Trained {metrics['model_version']} on {len(train_idx):,} rows; held out {len(test_idx):,} rows grouped by run.")
    print(f"Test accuracy={metrics['accuracy']:.3f}; weighted F1={metrics['weighted_f1']:.3f}")
    print(f"Saved model: {MODEL_PATH}\nSaved metrics: {METRICS_PATH}")
    return metrics

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,default=DATASET_PATH,help="Labelled CSV dataset path")
    args=parser.parse_args()
    train(args.dataset)
