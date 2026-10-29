"""Grounded assistant: Ollama local LLM when configured, safe local fallback otherwise."""
import os, json, urllib.request, urllib.error

def _fallback(question:str, ctx:dict|None)->dict:
    c=ctx or {}
    pred=c.get("predicted_condition","not available")
    sev=c.get("severity","not available")
    vib=c.get("vibration_rms","not available")
    rpm=c.get("rpm","not available")
    curr=c.get("current_a","not available")
    anomaly=c.get("anomaly_score","not available")
    q=question.lower()
    lines=["I'm using the local diagnostic fallback (no local language model is configured).",f"Latest model condition: {pred}; severity: {sev}.",f"Available readings: vibration RMS={vib}, RPM={rpm}, current={curr}, anomaly score={anomaly}."]
    if any(w in q for w in ["why","reason","cause","warning","fault","anomal"]):
        lines.append("Interpretation: the model found a pattern matching its training data or outside its learned baseline. This is a screening result, not a confirmed component diagnosis.")
        lines.append("Next checks: compare with a known healthy run at the same voltage and load; inspect motor mounting and coupling with power safely isolated; check wiring/sensor mounting; repeat the measurement and review the time trend.")
    elif any(w in q for w in ["vibration","rms"]):
        lines.append("Vibration RMS summarizes the signal's overall magnitude over a sample window. Compare consistent sensor mounting, sampling rate, load and operating speed before comparing values.")
    elif any(w in q for w in ["current","power","voltage"]):
        lines.append("Power shown here is electrical input power estimated as voltage × current. It is not mechanical shaft output power. Check sensor range and polarity if the values look unusual.")
    elif any(w in q for w in ["accuracy","model","train"]):
        lines.append("The current model is initially trained on synthetic demonstration data. Its held-out scores measure only that synthetic exercise, not real-world fault-detection accuracy. Use separate labelled real-motor runs for validation.")
    else:
        lines.append("Ask about the latest prediction, vibration trend, RPM instability, current/power, model limitations, or safe inspection steps.")
    return {"answer":"\n\n".join(lines),"mode":"grounded_local_fallback","model":None}

def answer(question:str, context:dict|None=None)->dict:
    base=os.getenv("OLLAMA_BASE_URL","").strip().rstrip("/")
    model=os.getenv("OLLAMA_MODEL","").strip()
    if not base or not model: return _fallback(question,context)
    payload={"model":model,"stream":False,"messages":[
      {"role":"system","content":"You are MOTORGUARD AI, a careful motor-maintenance assistant. Use only the supplied telemetry and context for claims about this motor. Distinguish observations from hypotheses. Never claim a fault is confirmed from these readings alone. State when the model was trained on synthetic data. Give safe inspection steps and say to isolate electrical power before physical inspection. Do not invent measurements."},
      {"role":"user","content":"Latest context JSON:\n"+json.dumps(context or {},ensure_ascii=False)+"\n\nQuestion: "+question}
    ]}
    req=urllib.request.Request(base+"/api/chat",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"},method="POST")
    try:
        with urllib.request.urlopen(req,timeout=45) as response: result=json.loads(response.read().decode())
        content=result.get("message",{}).get("content","").strip()
        if not content: raise ValueError("Empty response from local model")
        return {"answer":content,"mode":"ollama_local_llm","model":model}
    except Exception as exc:
        out=_fallback(question,context)
        out["notice"]=f"Could not reach the configured local model; fallback used ({type(exc).__name__})."
        return out
