"""
CareCaller Hackathon 2026 — Problem 1: Call Quality Auto-Flagger
Solution: XGBoost Classifier with engineered features from metadata,
          validation notes text, and transcript signals.

Usage:
    python solution_p1.py

Output:
    submission_p1.csv  — columns: call_id, predicted_ticket, predicted_cat_audio,
                                   predicted_cat_elevenlabs, predicted_cat_openai
"""

import pandas as pd
import numpy as np
import re
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, recall_score, precision_score, classification_report

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
train = pd.read_csv("Datasets/csv/hackathon_train.csv")
val   = pd.read_csv("Datasets/csv/hackathon_val.csv")
test  = pd.read_csv("Datasets/csv/hackathon_test.csv")

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature categories:
      A) Numeric call metadata
      B) Engineered ratios
      C) Outcome one-hot encoding
      D) Validation-notes text signals  ← most powerful
      E) Transcript text signals
      F) Cross-field anomaly detectors
    """
    f = pd.DataFrame(index=df.index)

    # A) Raw numeric
    numeric_cols = [
        "call_duration", "whisper_mismatch_count", "response_completeness",
        "turn_count", "answered_count", "user_word_count", "agent_word_count",
        "avg_user_turn_words", "avg_agent_turn_words", "interruption_count",
        "attempt_number", "hour_of_day",
    ]
    for col in numeric_cols:
        f[col] = df[col].fillna(0)
    f["form_submitted"] = df["form_submitted"].fillna(False).astype(int)

    # B) Ratios
    f["questions_unanswered"]  = 14 - f["answered_count"]
    f["words_per_turn"]        = f["user_word_count"] / (f["turn_count"] + 1)
    f["duration_per_answer"]   = f["call_duration"] / (f["answered_count"] + 1)

    # C) Outcome dummies
    for o in ["completed", "incomplete", "opted_out", "scheduled",
              "escalated", "wrong_number", "voicemail"]:
        f[f"outcome_{o}"] = (df["outcome"] == o).astype(int)

    # D) Validation-notes text signals
    #    validation_notes is a post-call AI analysis — contains strong ticket signals
    v = df["validation_notes"].fillna("")
    f["val_erroneously"]    = v.str.contains(r"erroneously|erroneous",    case=False, regex=True).astype(int)
    f["val_discrepancy"]    = v.str.contains(r"discrepan",                case=False, regex=True).astype(int)
    f["val_medical_advice"] = v.str.contains(r"medical advice|guardrail|guidance|dosage", case=False, regex=True).astype(int)
    f["val_skipped"]        = v.str.contains(r"skip|never asked|not asked",case=False, regex=True).astype(int)
    f["val_misclassif"]     = v.str.contains(r"misclassif|mismatch|wrong classif", case=False, regex=True).astype(int)
    f["val_normalization"]  = v.str.contains(r"normaliz",                  case=False, regex=True).astype(int)
    f["val_weight_issue"]   = v.str.contains(r"weight.*error|recorded.*weight", case=False, regex=True).astype(int)
    # Extract "X of 14 questions" count
    q_match = v.str.extract(r"(\d+) of 14")
    f["val_questions_mentioned"] = q_match[0].fillna(0).astype(float)

    # E) Transcript text signals
    t = df["transcript_text"].fillna("").str.lower()
    f["transcript_opt_out"]   = t.str.contains(r"not interested|opt.?out|stop calling|remove me", regex=True).astype(int)
    f["transcript_wrong_num"] = t.str.contains(r"wrong number|wrong person",  regex=True).astype(int)
    f["transcript_medical"]   = t.str.contains(r"i recommend|you should take|suggest you take|consider taking|advise you", regex=True).astype(int)

    # Max length of any single agent turn (verbose = possible advice)
    f["max_agent_turn"] = df["transcript_text"].fillna("").apply(
        lambda tx: max(
            [len(s.split()) for s in re.findall(r"\[AGENT\]: ([^\[]+)", tx)],
            default=0,
        )
    )

    # F) Cross-field anomaly detectors
    f["opt_out_miscategorized"]  = (f["transcript_opt_out"].astype(bool) & (df["outcome"] == "completed")).astype(int)
    f["wrong_num_miscategorized"]= (f["transcript_wrong_num"].astype(bool) & (df["outcome"] != "wrong_number")).astype(int)
    # Completed with very high completeness but very short duration → agent may have rushed/skipped
    f["fast_complete"] = (
        (df["outcome"] == "completed") &
        (df["response_completeness"] > 0.9) &
        (df["call_duration"] < 100)
    ).astype(int)

    return f


# ─────────────────────────────────────────────
# 3. PREPARE DATA SPLITS
# ─────────────────────────────────────────────
X_train = extract_features(train);  y_train = train["has_ticket"].astype(int)
X_val   = extract_features(val);    y_val   = val["has_ticket"].astype(int)
X_test  = extract_features(test)
X_trainval = pd.concat([X_train, X_val]); y_trainval = pd.concat([y_train, y_val])

# ─────────────────────────────────────────────
# 4. TRAIN — VALIDATION SET EVAL
# ─────────────────────────────────────────────
THRESHOLD = 0.57

sp_train = (y_train == 0).sum() / (y_train == 1).sum()
clf_eval = XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.04,
    scale_pos_weight=sp_train, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=2, random_state=42, eval_metric="logloss", verbosity=0,
)
clf_eval.fit(X_train, y_train)
val_probs = clf_eval.predict_proba(X_val)[:, 1]
val_preds = (val_probs >= THRESHOLD).astype(int)

print("=" * 50)
print("VALIDATION RESULTS")
print("=" * 50)
print(f"  F1 Score  : {f1_score(y_val, val_preds):.3f}")
print(f"  Recall    : {recall_score(y_val, val_preds):.3f}")
print(f"  Precision : {precision_score(y_val, val_preds, zero_division=0):.3f}")
print()
print(classification_report(y_val, val_preds))

# ─────────────────────────────────────────────
# 5. FINAL MODEL — TRAINED ON TRAIN + VAL
# ─────────────────────────────────────────────
sp_tv = (y_trainval == 0).sum() / (y_trainval == 1).sum()
clf_final = XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.04,
    scale_pos_weight=sp_tv, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=2, random_state=42, eval_metric="logloss", verbosity=0,
)
clf_final.fit(X_trainval, y_trainval)
test_probs = clf_final.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= THRESHOLD).astype(int)

# ─────────────────────────────────────────────
# 6. BONUS — TICKET CATEGORY PREDICTION
# ─────────────────────────────────────────────
cat_cols  = ["ticket_cat_audio_issue", "ticket_cat_elevenlabs", "ticket_cat_openai"]
cat_names = ["audio", "elevenlabs", "openai"]

cat_preds_test = {}
for col, name in zip(cat_cols, cat_names):
    y_c = (pd.concat([train[col], val[col]]) == "issue").astype(int)
    sp_c = max(1, (y_c == 0).sum()) / max(1, (y_c == 1).sum())
    clf_c = XGBClassifier(
        n_estimators=200, max_depth=3, scale_pos_weight=sp_c,
        random_state=42, eval_metric="logloss", verbosity=0,
    )
    clf_c.fit(X_trainval, y_c)
    cat_preds_test[name] = (clf_c.predict_proba(X_test)[:, 1] >= 0.3).astype(bool)

# ─────────────────────────────────────────────
# 7. SAVE SUBMISSION
# ─────────────────────────────────────────────
sub = pd.DataFrame({
    "call_id":          test["call_id"],
    "predicted_ticket": test_preds.astype(bool),
})
for name in cat_names:
    # Only predict category for flagged calls
    sub[f"predicted_cat_{name}"] = (test_preds.astype(bool)) & cat_preds_test[name]

sub.to_csv("submission_p1.csv", index=False)
print(f"Saved submission_p1.csv — {test_preds.sum()} calls flagged out of {len(test_preds)}")
print(sub[sub["predicted_ticket"]].to_string())
