import gradio as gr, json, math, os
from typing import Dict, Any, List

# --- 샘플 케이스 로드 ---
with open("cases.json", "r", encoding="utf-8") as f:
    CASES = json.load(f)

# --- 더미 모델 (당일 실제 모델로 교체) ---
WEIGHTS = {"HR":0.015,"SBP":-0.01,"RR":0.03,"SpO2":-0.05,"Lactate":0.25,"GCS":-0.2,"pH_missing":0.3,"ABG_missing":0.2}
BIAS = -0.5

def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))

def predict_proba(x: Dict[str, float]) -> float:
    z = BIAS + sum(WEIGHTS.get(k, 0.0) * float(x.get(k, 0)) for k in WEIGHTS)
    return sigmoid(z)

# --- 신뢰도/플래그 규칙 ---
def compute_flags(x: Dict[str, Any]) -> (str, List[str]):
    flags = []
    if (x.get("SpO2", 100) < 92) or (x.get("RR", 12) > 24) or (x.get("GCS", 15) <= 12):
        flags.append("Classic_signal=1")
    info_sufficient = all(k in x for k in ["HR","SBP","RR","SpO2","Lactate","GCS"])
    flags.append(f"Info_sufficient={'1' if info_sufficient else '0'}")
    if x.get("Lactate", 0) >= 4 or x.get("HR", 0) >= 120:
        flags.append("Rapid_change=1")
    sparsity = 1 if (x.get("ABG_missing",0)==1 or x.get("pH_missing",0)==1) else 0
    flags.append(f"Data_sparsity={sparsity}")

    label = "높음"
    if "Rapid_change=1" in flags and "Data_sparsity=1" in flags:
        label = "중간"
    if "Info_sufficient=0" in flags:
        label = "낮음"
    return label, flags

def rationale_from_flags(flags: List[str]) -> List[str]:
    pts = []
    if "Classic_signal=1" in flags: pts.append("전형적 신호 있음 (Classic_signal=1)")
    if "Info_sufficient=1" in flags: pts.append("초기 정보 충분 (Info_sufficient=1)")
    if "Rapid_change=1" in flags: pts.append("3~5h 내 급격 변화 가능 (Rapid_change=1)")
    if "Data_sparsity=1" in flags: pts.append("일부 ABG/혈가스 결측 (Data_sparsity=1)")
    return pts or ["특이 근거 없음"]

# --- (옵션) LLM 설명: OPENAI_API_KEY 없으면 자동 비활성화 ---
def llm_explain(case_id, x: Dict[str, Any], p: float, reliability: str, flags: List[str], rationale: List[str]) -> str:
    if not os.getenv("OPENAI_API_KEY"):
        return "LLM 비활성화(OPENAI_API_KEY 미설정). 데모용 고정 설명입니다."
    try:
        from openai import OpenAI
        client = OpenAI()
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        prompt = f"""
환자ID: {case_id or 'N/A'}
예측확률: {p:.2f}
신뢰도: {reliability}
플래그: {", ".join(flags)}
핵심근거: {", ".join(rationale)}
입력특징: {json.dumps(x, ensure_ascii=False)}

중환자 예후 설명 도우미처럼, 3~4문장으로 간결하고 임상적으로 유용하게 설명하세요.
숫자 근거와 한계를 함께 제시하세요.
"""
        r = client.chat.completions.create(
            model = model_name,
            messages = [
                {"role":"system","content":"당신은 중환자실 임상 의사에게 예측 결과를 짧고 명확히 설명하는 보조자입니다."},
                {"role":"user","content":prompt}
            ],
            temperature = 0.2
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"설명 실패: {e}"

# --- Gradio 로직 ---
def run(case_id, HR, SBP, RR, SpO2, Lactate, GCS, pH_missing, ABG_missing, use_llm):
    # 샘플 케이스 선택 시 해당 feature 자동 채움
    if case_id:
        case = next((c for c in CASES if c["id"] == case_id), None)
        if case is None:
            return "케이스를 찾을 수 없습니다."
        x = case["features"]
    else:
        x = dict(
            HR=HR, SBP=SBP, RR=RR, SpO2=SpO2, Lactate=Lactate, GCS=GCS,
            pH_missing=int(bool(pH_missing)), ABG_missing=int(bool(ABG_missing))
        )

    p = predict_proba(x)
    reliability, flags = compute_flags(x)
    rationale = rationale_from_flags(flags)

    explanation = "LLM 설명 비활성화됨."
    if use_llm:
        explanation = llm_explain(case_id, x, p, reliability, flags, rationale)

    # 카드 스타일 텍스트
    bulleted = " - " + "\n - ".join(rationale)
    return f"""환자 ID: {case_id or '(수동 입력)'}
예측결과: 6시간 내 중재 필요 확률 → {p:.2f} ({round(p*100)}%)
모델 신뢰도: {reliability} ({", ".join(flags)})

주요 근거:
{bulleted}

설명:
{explanation}
"""

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# ICU 6시간 내 중재 예측 데모 (Gradio)\n데모 목적. 실환자 식별정보 업로드 금지.")
    with gr.Row():
        case_dd = gr.Dropdown([c["id"] for c in CASES], label="샘플 케이스 선택", value=None)
        use_llm = gr.Checkbox(label="LLM 설명 사용(OPENAI_API_KEY 필요)", value=False)
    with gr.Row():
        HR = gr.Number(value=90, label="HR")
        SBP = gr.Number(value=110, label="SBP")
        RR = gr.Number(value=18, label="RR")
        SpO2 = gr.Number(value=97, label="SpO2")
        Lactate = gr.Number(value=1.5, label="Lactate")
        GCS = gr.Number(value=15, label="GCS")
        pH_missing = gr.Checkbox(False, label="pH_missing")
        ABG_missing = gr.Checkbox(False, label="ABG_missing")
    out = gr.Textbox(label="결과", lines=10)

    gr.Button("예측 실행").click(
        fn=run,
        inputs=[case_dd, HR, SBP, RR, SpO2, Lactate, GCS, pH_missing, ABG_missing, use_llm],
        outputs=out
    )

    gr.Markdown("**Tip:** 케이스 선택 시 입력칸이 자동으로 채워집니다. 직접 수정 후 ‘예측 실행’을 눌러보세요.")
    
if __name__ == "__main__":
    demo.launch()