
"""MOTORGUARD AI assistant: hosted AI, Ollama, or grounded fallback."""

import os
import json
import urllib.request
import urllib.error


def _fallback(question: str, ctx: dict | None) -> dict:
    c = ctx or {}
    pred = c.get("predicted_condition", "not available")
    sev = c.get("severity", "not available")
    vib = c.get("vibration_rms", "not available")
    rpm = c.get("rpm", "not available")
    curr = c.get("current_a", "not available")
    anomaly = c.get("anomaly_score", "not available")
    q = question.lower()

    lines = [
        "No hosted or local language model is configured, so I am using the diagnostic fallback.",
        f"Latest model condition: {pred}; severity: {sev}.",
        f"Available readings: vibration RMS={vib}, RPM={rpm}, current={curr}, anomaly score={anomaly}.",
    ]

    if any(w in q for w in ["why", "reason", "cause", "warning", "fault", "anomal"]):
        lines.extend([
            "Interpretation: the model detected a pattern associated with its training data or outside its learned baseline. This is a screening result, not a confirmed diagnosis.",
            "Next checks: compare against a healthy run at the same speed and load, verify sensor mounting and wiring, and inspect the motor mounting and coupling only after electrical power is safely isolated.",
        ])
    elif any(w in q for w in ["vibration", "rms"]):
        lines.append(
            "Vibration RMS summarizes the signal's overall magnitude over a sample window. Compare measurements only when sensor mounting, sampling, load and speed are consistent."
        )
    elif any(w in q for w in ["current", "power", "voltage"]):
        lines.append(
            "Electrical input power is estimated as voltage multiplied by current. It is not mechanical shaft output power."
        )
    elif any(w in q for w in ["accuracy", "model", "train"]):
        lines.append(
            "The initial model uses synthetic demonstration data. Its scores do not establish real-world fault-detection accuracy. Validate using independent, labelled real-motor runs."
        )
    else:
        lines.append(
            "Ask me about the latest prediction, vibration, RPM instability, current, power, model limitations or safe inspection steps."
        )

    return {
        "answer": "\n\n".join(lines),
        "mode": "grounded_local_fallback",
        "model": None,
    }


def _hosted_ai(question: str, context: dict, base: str, model: str, key: str) -> dict:
    """Call a hosted OpenAI-compatible chat-completions endpoint."""
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are MOTORGUARD AI, a careful motor-maintenance assistant. "
                    "Use supplied telemetry for claims about this motor. Distinguish "
                    "observations from hypotheses. Never claim a fault is confirmed "
                    "from these readings alone. Mention synthetic-data limitations "
                    "when relevant. Never invent measurements. Recommend isolating "
                    "electrical power before physical inspection."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Latest motor context JSON:\n"
                    + json.dumps(context, ensure_ascii=False, default=str)
                    + "\n\nQuestion: "
                    + question
                ),
            },
        ],
    }

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=45) as response:
        result = json.loads(response.read().decode("utf-8"))

    content = result["choices"][0]["message"]["content"].strip()
    if not content:
        raise ValueError("Empty response from hosted AI")

    return {
        "answer": content,
        "mode": "hosted_ai",
        "model": model,
    }


def _ollama_ai(question: str, context: dict, base: str, model: str) -> dict:
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are MOTORGUARD AI, a careful motor-maintenance assistant. "
                    "Use only supplied telemetry for claims about this motor. "
                    "Do not claim a confirmed fault from readings alone. "
                    "Mention synthetic-data limitations when relevant. "
                    "Recommend isolating power before physical inspection."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Latest motor context JSON:\n"
                    + json.dumps(context, ensure_ascii=False, default=str)
                    + "\n\nQuestion: "
                    + question
                ),
            },
        ],
    }

    req = urllib.request.Request(
        base.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=45) as response:
        result = json.loads(response.read().decode("utf-8"))

    content = result.get("message", {}).get("content", "").strip()
    if not content:
        raise ValueError("Empty response from Ollama")

    return {
        "answer": content,
        "mode": "ollama_local_llm",
        "model": model,
    }


def answer(question: str, context: dict | None = None) -> dict:
    context = context or {}

    # Prefer a hosted AI API when configured.
    hosted_base = os.getenv("AI_API_BASE_URL", "").strip()
    hosted_model = os.getenv("AI_MODEL", "").strip()
    hosted_key = os.getenv("AI_API_KEY", "").strip()

    if hosted_base and hosted_model:
        try:
            return _hosted_ai(
                question, context, hosted_base, hosted_model, hosted_key
            )
        except Exception as exc:
            result = _fallback(question, context)
            result["notice"] = (
                "Hosted AI request failed; fallback used: "
                + type(exc).__name__
            )
            return result

    # Keep support for the previous Ollama configuration.
    ollama_base = os.getenv("OLLAMA_BASE_URL", "").strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "").strip()

    if ollama_base and ollama_model:
        try:
            return _ollama_ai(question, context, ollama_base, ollama_model)
        except Exception as exc:
            result = _fallback(question, context)
            result["notice"] = (
                "Ollama request failed; fallback used: "
                + type(exc).__name__
            )
            return result

    return _fallback(question, context)
