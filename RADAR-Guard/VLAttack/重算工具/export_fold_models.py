"""重新訓練並保存 Stage 1 的五折模型與每折測試 ID（補強清單 B4-4）。

分折與模型和 reproduction_audit/verify_reported_numbers.py 相同：
GroupKFold(n_splits=5)、依 photo_id 分組、不洗牌；StandardScaler + RBF SVC(C=1, class_weight=balanced)。
每個流程匯出後，會把五折 OOF 分數與 repo 內存的分數逐列比對，不一致就中止。

輸出：實驗/模型/五折/<流程>/fold{1..5}.joblib、test_ids.csv（每列所屬折與 OOF 分數）、manifest.json
執行：python 重算工具/export_fold_models.py   （需 scikit-learn 1.6.1，與報告環境相同）
"""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "reproduction_audit"))
import verify_reported_numbers as v  # noqa: E402  (same svm(), load_scored(), paths)

OUT = v.EXP / "模型" / "五折"
TOL = 1e-9


def sigmoid(m):
    return 1 / (1 + np.exp(-np.clip(m, -50, 50)))


def export(name, df, X, y, groups, stored, score_fn, note):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    fold = np.zeros(len(df), int)
    oof = np.zeros(len(df))
    files = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
        m = v.svm().fit(X[tr], y[tr])
        fold[te] = k
        oof[te] = score_fn(m.decision_function(X[te]))
        p = d / f"fold{k}.joblib"
        joblib.dump(m, p)
        files.append({"fold": k, "file": p.name, "n_train": int(len(tr)), "n_test": int(len(te)),
                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    diff = float(np.abs(oof - stored).max())
    if diff > TOL:
        sys.exit(f"{name}: OOF 與 repo 存的分數不一致（最大誤差 {diff}），未完成匯出")
    ids = df[["image_id", "photo_id", "label"]].copy()
    ids["fold"], ids["oof_score"] = fold, oof
    ids.to_csv(d / "test_ids.csv", index=False)
    (d / "manifest.json").write_text(json.dumps({
        "flow": name, "note": note, "split": "GroupKFold(n_splits=5) by photo_id, no shuffle",
        "model": "StandardScaler + SVC(kernel=rbf, C=1.0, class_weight=balanced)", "features": v.STATS,
        "sklearn": sklearn.__version__, "rows": int(len(df)), "oof_max_abs_diff_vs_repo": diff, "folds": files,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK  {name}: 5 折，OOF 最大誤差 {diff:.1e}")


def formal_1122():
    oof = pd.read_csv(v.FORMAL / "oof_scores.csv")
    for exp in ["exp1", "exp2"]:
        df = pd.read_csv(v.FORMAL / f"{exp}_features.csv").reset_index(drop=True)
        y = df["label"].astype(int).to_numpy()
        for feat, suffix in [("cosine_4d", "_cos"), ("angular_4d", "_ang")]:
            X = df[[s + suffix for s in v.STATS]].to_numpy(float)
            o = oof[(oof.experiment == exp) & (oof.feature == feat)]
            stored = df.merge(o, on=["image_id", "label"], how="left", validate="one_to_one")["oof_margin"].to_numpy()
            export(f"Stage1正式_11-22_{exp}_{feat}", df, X, y, df["photo_id"].to_numpy(), stored, lambda m: m,
                   f"實驗/資料/BLIP/Stage1正式_11-22/{exp}_features.csv；oof_score 為 SVM margin，對照 oof_scores.csv")


def analyze_runs():
    runs = {"BLIP_sigma08_fixed": v.ANALYZE_RUNS[0][2], "Florence2_florence_vlattack_sigma08_fixed": v.ANALYZE_RUNS[2][2]}
    for label, dirs in runs.items():
        for exp in ["exp1", "exp2"]:
            p = dirs[exp] / "rows_scored.csv"
            df = v.load_scored(p)
            export(f"{label}_{exp}", df, df[v.STATS].to_numpy(float), df["label"].to_numpy(), df["photo_id"].to_numpy(),
                   df["risk"].to_numpy(), sigmoid, f"{v.rel(p)}；oof_score 為 sigmoid(margin)，對照 risk 欄")


if __name__ == "__main__":
    if sklearn.__version__ != "1.6.1":
        print(f"警告：目前 scikit-learn {sklearn.__version__}，報告環境為 1.6.1，結果可能不一致")
    formal_1122()
    analyze_runs()
