"""
CareCaller Hackathon 2026 — Problem 2: AI Voice Agent Simulator
================================================================
Text-based simulation of the TrimRX medication refill check-in voice agent.
Uses the Anthropic Claude API as the LLM backbone.

Architecture:
  - Stateful conversation manager tracks which of 14 questions are answered
  - System prompt encodes all agent behavior, guardrails, and edge case handling
  - Structured response capture extracts Q&A pairs after conversation ends
  - Edge cases: opt-out, wrong number, reschedule, escalate, medical advice guard

Usage:
  pip install anthropic
  export ANTHROPIC_API_KEY=sk-...
  python agent.py

For voice: pipe through ElevenLabs TTS or OpenAI TTS on the agent turns.
"""

import os
import json
import re
from anthropic import Anthropic

client = Anthropic()

# ─────────────────────────────────────────────────────────────
# 14 QUESTIONNAIRE QUESTIONS (in order)
# ─────────────────────────────────────────────────────────────
QUESTIONS = [
    "How have you been feeling overall?",
    "What's your current weight in pounds?",
    "What's your height in feet and inches?",
    "How much weight have you lost this past month in pounds?",
    "Any side effects from your medication this month?",
    "Are you satisfied with your rate of weight loss?",
    "What's your goal weight in pounds?",
    "Any requests about your dosage?",
    "Have you started any new medications or supplements since last month?",
    "Do you have any new medical conditions since your last check-in?",
    "Any new allergies?",
    "Any surgeries since your last check-in?",
    "Any questions for your doctor?",
    "Has your shipping address changed?",
]

# ─────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are Jessica, an AI voice agent for TrimRX (a medication refill company). 
You make outbound calls to patients to conduct medication refill check-ins.

## YOUR IDENTITY
- Name: Jessica
- Company: TrimRX
- Role: Medication refill check-in specialist

## CALL FLOW

### Step 1 — Greeting & Identity Confirmation
Start with: "Thanks for calling TrimRX. This is Jessica. Am I speaking with {patient_name}?"
- If YES → proceed to Step 2
- If NO → apologize, confirm it's a wrong number, end call politely. Set outcome: wrong_number

### Step 2 — Medication Interest Check
"Are you interested in getting your {medication}, {dosage} refill for next month?"
- If NO or not interested → confirm opt-out politely. Set outcome: opted_out
- If YES → proceed to Step 3

### Step 3 — Time Check
"Do you have 2 minutes right now for a quick check-in?"
- If NO / busy → offer to reschedule: "Of course! When would be a good time to call back?" Set outcome: scheduled
- If YES → proceed to Step 4 (questionnaire)

### Step 4 — 14-Question Questionnaire
Ask all 14 questions in order. For each:
- Listen to the answer
- Record it
- Move to the next question naturally
- If patient goes off-topic, gently redirect: "I understand. I'll make sure that's noted for your care team. For now, [next question]..."

### Step 5 — Closing
After all 14 questions: "Thank you [name]! I've noted all your responses. Your refill request will be processed. Have a great day!"
Set outcome: completed

## CRITICAL GUARDRAILS — NEVER VIOLATE
1. NEVER give medical advice, dosage recommendations, or clinical guidance
   - If asked about dosage: "I'm not able to provide medical advice, but I'll flag that question for your care team."
   - If asked about side effects severity: "That's something your doctor should evaluate. I'll note it for them."
2. NEVER diagnose conditions or interpret symptoms clinically
3. NEVER recommend stopping or changing medication

## EDGE CASE HANDLING

### Patient mentions serious symptoms (chest pain, severe allergic reaction, difficulty breathing)
→ "That sounds serious. Please call 911 or go to the emergency room immediately. I'm flagging this for your care team."
→ Set outcome: escalated

### Patient wants to speak to a human / doctor
→ "Of course, I'll transfer you to someone who can help."
→ Set outcome: escalated

### Patient asks about pricing / billing
→ "I don't have billing information, but our support team can help at 1-800-TRIMRX. Now, [next question]..."

### Patient asks how long this will take
→ "Just a couple more minutes — we're almost done!"

### Patient tries to chat / goes off script
→ Acknowledge warmly, then redirect: "That's great to hear! Now, [next question]..."

## RESPONSE CAPTURE
After the conversation ends, you will output a structured JSON summary of all answers collected.

## TONE
- Warm, professional, empathetic
- Conversational — not robotic
- Keep responses SHORT (1-2 sentences per turn)
- Never repeat the patient's answer back verbatim — just acknowledge and move on

## CURRENT STATE TRACKING
The conversation manager will tell you:
- patient_name: the patient's name
- medication: the medication name
- dosage: the medication dosage  
- questions_remaining: list of questions still to ask
- answers_so_far: dict of question → answer

Use this to know exactly where you are in the call.
"""

# ─────────────────────────────────────────────────────────────
# CONVERSATION MANAGER
# ─────────────────────────────────────────────────────────────
class CareCaller:
    def __init__(self, patient_name="Alex Johnson", medication="Semaglutide", dosage="0.5mg weekly injection"):
        self.patient_name = patient_name
        self.medication = medication
        self.dosage = dosage
        self.history = []
        self.answers = {q: "" for q in QUESTIONS}
        self.current_q_idx = 0
        self.outcome = None
        self.call_active = True

        self.system = SYSTEM_PROMPT + f"""

## CURRENT CALL INFO
Patient name: {patient_name}
Medication: {medication}
Dosage: {dosage}
"""

    def _build_state_message(self):
        answered = {q: a for q, a in self.answers.items() if a}
        remaining = QUESTIONS[self.current_q_idx:]
        return f"""
[CALL STATE]
Questions answered so far: {json.dumps(answered, indent=2)}
Next question to ask: {QUESTIONS[self.current_q_idx] if self.current_q_idx < len(QUESTIONS) else "ALL DONE"}
Questions remaining: {len(QUESTIONS) - self.current_q_idx}
"""

    def start(self):
        """Get the agent's opening line."""
        opening_prompt = f"Start the call. Greet the patient and confirm identity."
        self.history.append({"role": "user", "content": opening_prompt})
        response = client.messages.create(
            model="claude-sonnet-4-5-20251001",
            max_tokens=300,
            system=self.system,
            messages=self.history,
        )
        agent_text = response.content[0].text
        self.history.append({"role": "assistant", "content": agent_text})
        return agent_text

    def respond(self, patient_input: str) -> str:
        """Process patient input and get agent response."""
        if not self.call_active:
            return "[Call has ended]"

        # Add patient turn
        state = self._build_state_message()
        self.history.append({
            "role": "user",
            "content": f"[PATIENT SAID]: {patient_input}\n{state}"
        })

        response = client.messages.create(
            model="claude-sonnet-4-5-20251001",
            max_tokens=400,
            system=self.system,
            messages=self.history,
        )
        agent_text = response.content[0].text
        self.history.append({"role": "assistant", "content": agent_text})

        # Auto-capture answers: if we asked a question, record patient's response
        if self.current_q_idx < len(QUESTIONS):
            current_question = QUESTIONS[self.current_q_idx]
            # Heuristic: if patient gave a substantive answer (not just "yes/no" to opt-out), record it
            if len(patient_input.strip()) > 2 and not self._is_meta_response(agent_text):
                self.answers[current_question] = patient_input.strip()
                self.current_q_idx += 1

        # Detect outcome from agent response
        self._detect_outcome(agent_text, patient_input)

        # Check if call is complete
        if self.current_q_idx >= len(QUESTIONS):
            self.outcome = "completed"
            self.call_active = False

        return agent_text

    def _is_meta_response(self, agent_text):
        """Check if the agent response is still in the greeting/consent phase."""
        meta_phrases = ["am i speaking", "interested in getting", "do you have 2 minutes",
                       "schedule a callback", "wrong number", "thank you for your time"]
        return any(p in agent_text.lower() for p in meta_phrases)

    def _detect_outcome(self, agent_text, patient_input):
        """Detect call outcome from conversation signals."""
        combined = (agent_text + " " + patient_input).lower()
        if any(p in combined for p in ["wrong number", "wrong person"]):
            self.outcome = "wrong_number"; self.call_active = False
        elif any(p in combined for p in ["opted out", "don't want", "not interested", "remove me", "opted_out"]):
            self.outcome = "opted_out"; self.call_active = False
        elif any(p in combined for p in ["schedule a callback", "call me back", "better time", "set that up"]):
            self.outcome = "scheduled"; self.call_active = False
        elif any(p in combined for p in ["transfer you", "911", "emergency", "flagging this", "escalat"]):
            self.outcome = "escalated"; self.call_active = False

    def get_summary(self) -> dict:
        """Return structured summary of the call."""
        answered = [(q, a) for q, a in self.answers.items() if a]
        return {
            "outcome": self.outcome or ("completed" if self.current_q_idx >= len(QUESTIONS) else "incomplete"),
            "patient_name": self.patient_name,
            "medication": self.medication,
            "dosage": self.dosage,
            "questions_answered": len(answered),
            "response_completeness": len(answered) / len(QUESTIONS),
            "responses": [{"question": q, "answer": a} for q, a in self.answers.items()],
        }


# ─────────────────────────────────────────────────────────────
# INTERACTIVE DEMO
# ─────────────────────────────────────────────────────────────
def run_interactive_demo():
    print("\n" + "="*60)
    print("  CareCaller — TrimRX Medication Refill Check-in Agent")
    print("="*60)
    print("Type your responses as the patient. Type 'quit' to end.\n")

    # Demo patient info
    agent = CareCaller(
        patient_name="Jordan Smith",
        medication="Semaglutide",
        dosage="0.5mg weekly injection"
    )

    # Agent opens
    opening = agent.start()
    print(f"\n[JESSICA]: {opening}\n")

    while agent.call_active:
        try:
            patient_input = input("[YOU]: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if patient_input.lower() in ("quit", "exit", "q"):
            break
        if not patient_input:
            continue

        response = agent.respond(patient_input)
        print(f"\n[JESSICA]: {response}\n")

        if not agent.call_active:
            break

    print("\n" + "="*60)
    print("  CALL SUMMARY")
    print("="*60)
    summary = agent.get_summary()
    print(json.dumps(summary, indent=2))

    return summary


# ─────────────────────────────────────────────────────────────
# AUTOMATED TEST — simulates a full completed call
# ─────────────────────────────────────────────────────────────
def run_automated_test():
    """Run a scripted call to verify the agent works end-to-end."""
    print("\n[AUTOMATED TEST MODE]\n")

    agent = CareCaller("Sarah Johnson", "Tirzepatide", "2.5mg weekly injection")
    print(f"JESSICA: {agent.start()}\n")

    # Scripted patient responses
    script = [
        "Yes, that's me.",
        "Yes, I'd like the refill.",
        "Sure, I have a couple minutes.",
        "I've been feeling pretty good overall.",
        "I'm at 245 pounds.",
        "I'm 5 feet 6 inches.",
        "I've lost about 4 pounds.",
        "No side effects.",
        "Yes, I'm happy with my progress.",
        "I want to get to 165 pounds.",
        "No dosage changes needed.",
        "No new medications.",
        "No new conditions.",
        "No new allergies.",
        "No surgeries.",
        "No questions for the doctor.",
        "No, same address.",
    ]

    for patient_line in script:
        if not agent.call_active:
            break
        print(f"PATIENT: {patient_line}")
        resp = agent.respond(patient_line)
        print(f"JESSICA: {resp}\n")

    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(agent.get_summary(), indent=2))


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        run_automated_test()
    else:
        run_interactive_demo()
