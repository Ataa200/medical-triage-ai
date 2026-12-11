import re
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictBool
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from triage import TRIAGE_FIELDS, evaluate_triage


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "marbertv2"

MAX_LENGTH = 64
LOW_CONFIDENCE_THRESHOLD = 0.40

URGENT_FIELD_NAMES = {
    "high_fever",
    "persistent_vomiting",
    "severe_pain",
    "sudden_weakness",
    "symptoms_worsening_rapidly",
    "severe_abdominal_pain",
    "signs_of_dehydration",
}


# --------------------------------------------------
# تطبيع النص العربي واستخراج حقول الترياج من الوصف
# --------------------------------------------------

def _normalize_arabic(text: str) -> str:
    norm = text.strip().lower()
    norm = re.sub(r"[إأآا]", "ا", norm)
    norm = re.sub(r"[ىي]", "ي", norm)
    norm = re.sub(r"ؤ", "و", norm)
    norm = re.sub(r"ئ", "ي", norm)
    norm = re.sub(r"ة", "ه", norm)
    norm = re.sub(r"[\u064b-\u065f]", "", norm)
    norm = re.sub(r"\s+", " ", norm)
    return norm


FIELD_PATTERNS: dict[str, list[str]] = {
    "severe_breathing_difficulty_now": [
        r"صعوبه\s*تنفس",
        r"ضيق\s*تنفس\s*شديد",
        r"ضيق\s*في\s*التنفس",
        r"اختناق",
    ],
    "unresponsive_now": [
        r"عدم\s*استجابه",
        r"فقدان\s*الوعي",
        r"اغماء",
        r"فاقد\s*الوعي",
    ],
    "heavy_bleeding_now": [
        r"نزيف\s*شديد",
        r"نزف\s*شديد",
        r"نزيف\s*غزير",
        r"نزيف\s*حاد",
    ],
    "ongoing_convulsion_now": [
        r"تشنج",
        r"نوبه\s*صرع",
    ],
    "suspected_stroke_now": [
        r"سكته\s*دماغيه",
        r"جلطه\s*دماغيه",
    ],
    "severe_chest_pain_now": [
        r"الم\s*صدري\s*شديد",
        r"الم\s*شديد\s*في\s*الصدر",
        r"الم\s*بالصدر\s*شديد",
    ],
    "severe_allergic_reaction_now": [
        r"تفاعل\s*تحسسي\s*شديد",
        r"حساسيه\s*شديده",
        r"تورم\s*في\s*الوجه\s*او\s*اللسان",
    ],
    "high_fever": [
        r"حمي\s*عاليه",
        r"حمي\s*مستمره",
        r"حراره\s*عاليه",
        r"سخونه\s*عاليه",
    ],
    "persistent_vomiting": [
        r"قيء\s*متكرر",
        r"قيء\s*مستمر",
        r"استفراغ\s*متكرر",
        r"استفراغ\s*مستمر",
        r"ترجيع\s*مستمر",
    ],
    "severe_pain": [
        r"الم\s*شديد\s*غير\s*محتمل",
        r"الم\s*شديد",
        r"وجع\s*شديد",
    ],
    "sudden_weakness": [
        r"ضعف\s*مفاجئ",
        r"ضعف\s*في\s*طرف",
        r"ضعف\s*في\s*جانب",
        r"تنميل\s*مفاجئ",
        r"خدر\s*مفاجئ",
    ],
    "symptoms_worsening_rapidly": [
        r"الاعراض\s*تزداد\s*سوءا",
        r"تزداد\s*سوءا",
        r"تتدهور\s*بسرعه",
        r"تزيد\s*بسرعه",
    ],
    "severe_abdominal_pain": [
        r"الم\s*بطني\s*شديد",
        r"الم\s*شديد\s*في\s*البطن",
        r"الم\s*بالبطن\s*شديد",
    ],
    "signs_of_dehydration": [
        r"علامات\s*جفاف",
        r"جفاف\s*شديد",
        r"جفاف",
    ],
}


def extract_triage_from_question(
    question: str,
    base_answers: dict[str, bool | None],
) -> dict[str, bool | None]:
    updated = dict(base_answers)
    norm_q = _normalize_arabic(question)

    for field, patterns in FIELD_PATTERNS.items():
        if field not in updated:
            continue
        if updated[field] is True:
            continue
        if any(re.search(pat, norm_q) for pat in patterns):
            updated[field] = True

    return updated


# --------------------------------------------------
# تحميل النموذج عند بدء الخدمة
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = MODEL_DIR / "config.json"

    if not config_path.is_file():
        raise RuntimeError(
            "ملفات النموذج غير موجودة. "
            "ضعي ملفات MARBERTv2 المدرب داخل models/marbertv2."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
               low_cpu_mem_usage=True,
        local_files_only=True,
    )

    model.to(device)
    model.eval()

    id_to_label = {
        int(key): value
        for key, value in model.config.id2label.items()
    }

    if model.config.num_labels != 13:
        raise RuntimeError(
            "النموذج المحمل لا يحتوي على 13 فئة."
        )

    expected_ids = set(range(model.config.num_labels))

    if set(id_to_label) != expected_ids:
        raise RuntimeError(
            "ترتيب أسماء العيادات غير مكتمل."
        )

    if any(
        str(label).startswith("LABEL_")
        for label in id_to_label.values()
    ):
        raise RuntimeError(
            "أسماء العيادات غير محفوظة في config.json. "
            "يجب استعادة id2label من تجربة التدريب."
        )

    app.state.tokenizer = tokenizer
    app.state.model = model
    app.state.device = device
    app.state.id_to_label = id_to_label

    try:
        yield

    finally:
        del app.state.model
        del app.state.tokenizer


app = FastAPI(
    title="MARBERTv2 Clinic Classification and Triage",
    version="1.2.1",
    lifespan=lifespan,
)


# --------------------------------------------------
# نماذج الطلبات
# --------------------------------------------------

class PredictionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=10000,
    )


class AssessmentRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=10000,
    )

    # يمكن إغفال answers بالكامل أو إرسال بعض الحقول فقط.
    # القيم المسموحة لكل إجابة: true أو false أو null.
    answers: dict[str, StrictBool | None] = Field(
        default_factory=dict,
    )


# --------------------------------------------------
# التحقق من وصف الأعراض
# --------------------------------------------------

def validate_question(question: str) -> str:
    text = question.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="يرجى كتابة السؤال أو وصف الأعراض.",
        )

    return text


# --------------------------------------------------
# تشغيل MARBERTv2 لاقتراح العيادة وحساب الثقة
# --------------------------------------------------

def predict_clinic_with_confidence(text: str) -> tuple[str, float]:
    inputs = app.state.tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    inputs = {
        key: value.to(app.state.device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = app.state.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        confidence = float(probs.max(dim=-1).values.item())
        prediction_id = int(probs.argmax(dim=-1).item())

    return str(app.state.id_to_label[prediction_id]), round(confidence, 4)


# --------------------------------------------------
# فحص حالة الخدمة
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "MARBERTv2",
        "device": str(app.state.device),
        "clinics_count": len(app.state.id_to_label),
        "triage_fields_count": len(TRIAGE_FIELDS),
    }


# --------------------------------------------------
# تصنيف العيادة فقط
# --------------------------------------------------

@app.post("/predict")
def predict(data: PredictionRequest):
    text = validate_question(data.question)

    clinic, confidence = predict_clinic_with_confidence(text)

    return {
        "model": "MARBERTv2",
        "clinic_suggestion": clinic,
        "confidence": confidence,
        "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
        "diagnosis": None,
        "prototype_only": True,
        "message": (
            "اقتراح عيادة ضمن نطاق المشروع، "
            "وليس تشخيصًا أو تقييمًا لحالة الطوارئ."
        ),
    }


# --------------------------------------------------
# الفرز التجريبي واقتراح العيادة
# --------------------------------------------------

@app.post("/assess")
def assess(data: AssessmentRequest):
    text = validate_question(data.question)

    known_fields = set(TRIAGE_FIELDS)

    unknown_fields = (
        set(data.answers) - known_fields
    )

    if unknown_fields:
        raise HTTPException(
            status_code=422,
            detail={
                "message": (
                    "توجد أسماء حقول ترياج غير معروفة."
                ),
                "fields": sorted(unknown_fields),
            },
        )

    base_answers: dict[str, bool | None] = {
        field: data.answers.get(field, None)
        for field in TRIAGE_FIELDS
    }

    answers = extract_triage_from_question(text, base_answers)

    triage_result = evaluate_triage(answers)
    triage_level = str(triage_result.get("triage_level", "")).strip().upper()

    has_urgent_match = any(
        answers.get(field) is True for field in URGENT_FIELD_NAMES
    )

    if triage_level != "EMERGENCY" and has_urgent_match:
        triage_level = "URGENT"
        triage_result["message"] = (
            "تم رصد مؤشرات تستدعي تقييمًا عاجلاً؛ يُرجى حجز موعد في نفس اليوم."
        )

    triage_result["triage_level"] = triage_level

    is_urgent = triage_level in {"EMERGENCY", "URGENT"}
    same_day_booking = triage_level == "URGENT"
    urgent_message = (
        triage_result.get("message")
        if is_urgent
        else None
    )

    # أعلام تعريفية للنموذج الأولي؛ لا تنشئ حجزًا.
    triage_result["allow_automatic_booking"] = False
    triage_result["requires_clinical_review"] = True
    triage_result["prototype_only"] = True
    triage_result["same_day_booking"] = same_day_booking

    answered_count = sum(
        value is not None
        for value in answers.values()
    )

    total_count = len(answers)

    clinic = None
    confidence = None

    levels_for_clinic_suggestion = {
        "URGENT",
        "ROUTINE",
        "CLINICAL_REVIEW",
        "NEEDSINFO",
    }

    if triage_level in levels_for_clinic_suggestion:
        clinic, confidence = predict_clinic_with_confidence(text)

    return {
        "model": "MARBERTv2",
        "model_version": "MARBERTv2",
        "confidence": confidence,
        "triage_method": "question_and_rules",
        "triage": triage_result,
        "triage_level": triage_level,
        "urgent": is_urgent,
        "same_day_booking": same_day_booking,
        "urgent_message": urgent_message,
        "clinic_suggestion": clinic,
        "answers_summary": {
            "answered_count": answered_count,
            "unanswered_count": (
                total_count - answered_count
            ),
            "total_count": total_count,
            "all_questions_answered": (
                answered_count == total_count
            ),
        },
        "diagnosis": None,
        "booking": None,
        "prototype_only": True,
    }