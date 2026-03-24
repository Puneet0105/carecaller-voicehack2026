# CareCaller Hackathon 2026
## AI Call Quality & Voice Agent Challenge

> **Team submission for VoiceHack 2026** — [carecaller.ai](https://carecaller.ai)  
> Deadline: March 27, 2026 11:59 PM IST

---

## 📁 Repository Structure

```
├── problem1/
│   ├── solution_p1.py        # ML classifier — Call Quality Auto-Flagger
│   └── submission_p1.csv     # Final predictions for test set
│
├── problem2/
│   ├── agent.py              # Voice agent — terminal interactive version
│   └── demo.html             # Browser-based demo UI (open directly)
│
└── README.md
```

---

## Problem 1: Call Quality Auto-Flagger

**Approach:** XGBoost classifier with 4 categories of engineered features.

**Key Insight:** The `validation_notes` field contains post-call AI analysis in natural language — parsing this text gives near-direct access to ticket signals (e.g., "agent skipped questions", "weight recorded erroneously").

### Feature Categories
| Category | Features | Signal |
|----------|----------|--------|
| Call Metadata | duration, whisper_mismatch_count, form_submitted | STT disagreements → audio tickets |
| Engineered Ratios | duration_per_answer, questions_unanswered | Fast completions → skipped questions |
| Validation Notes NLP | val_skipped, val_medical_advice, val_weight_issue | Strongest predictors |
| Cross-field Anomalies | opt_out_miscategorized, wrong_num_miscategorized | Direct ticket pattern detection |

### Results (Validation Set)
| Metric | Score |
|--------|-------|
| F1 Score | **0.78** |
| Recall | **0.82** (9/11 tickets caught) |
| Precision | **0.75** |

### Run
```bash
pip install xgboost scikit-learn pandas numpy
python problem1/solution_p1.py
# outputs: submission_p1.csv
```

---

## Problem 2: AI Voice Agent Simulator

**Architecture:** Claude (Haiku) as the LLM backbone with a stateful conversation manager that tracks 14-question progress, detects call outcomes, and enforces healthcare guardrails.

### Features
- ✅ Greets patient by name, confirms identity
- ✅ Asks all 14 health questionnaire questions in order
- ✅ Handles opt-out, wrong number, reschedule, escalation
- ✅ Medical advice guardrails (NEVER gives clinical guidance)
- ✅ Captures and structures all 14 Q&A responses
- ✅ Natural conversation flow with off-script handling

### Run (Terminal Demo)
```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# Interactive mode (you play the patient)
python problem2/agent.py

# Automated test (scripted call)
python problem2/agent.py --test
```

### Run (Browser Demo)
```bash
# Just open the file in any browser — no server needed
open problem2/demo.html
# Enter your Anthropic API key in the left panel, click "Start Call"
```

### Edge Case Handling
| Scenario | Agent Response |
|----------|---------------|
| Wrong number | Apologizes, ends call |
| Patient opts out | Confirms, thanks, ends call |
| Wants to reschedule | Offers callback time, ends call |
| Serious symptom | Directs to 911/ER, escalates |
| Asks for medical advice | Declines, flags for care team |
| Pricing questions | Directs to support line, continues |
| Off-script chatting | Acknowledges warmly, redirects |

---

## Bonus: Ticket Category Prediction

Separate XGBoost classifiers for each category (`audio_issue`, `elevenlabs`, `openai`) — outputs only for calls flagged as `has_ticket = True`.

Test set predictions: 15 tickets flagged out of 159 calls (~9.4%, consistent with training rate of 8.6%).

---

## Dependencies

```
xgboost>=2.0
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24
anthropic>=0.25  # Problem 2 only
```
