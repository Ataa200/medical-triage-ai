OBGYN_KEYWORDS = (
    "نساء",
    "ولادة",
    "النساء والولادة",
    "obstetrics",
    "gynecology",
    "ob/gyn",
    "obgyn",
)

DANGER_FIELDS = {
    "severe_breathing_difficulty_now": "صعوبة تنفس شديدة الآن",
    "unresponsive_now": "عدم الاستجابة الآن",
    "heavy_bleeding_now": "نزيف شديد الآن",
    "ongoing_convulsion_now": "تشنج مستمر الآن",
    "suspected_stroke_now": "اشتباه سكتة دماغية الآن",
    "severe_chest_pain_now": "ألم صدر شديد الآن",
    "severe_allergic_reaction_now": "تفاعل تحسسي شديد الآن",
}

URGENT_FIELDS = {
    "high_fever": "حمى عالية",
    "persistent_vomiting": "قيء مستمر",
    "severe_pain": "ألم شديد",
    "sudden_weakness": "ضعف مفاجئ",
    "symptoms_worsening_rapidly": "تفاقم سريع للأعراض",
    "severe_abdominal_pain": "ألم بطن شديد",
    "signs_of_dehydration": "علامات جفاف",
}

CONTEXT_FIELDS = {
    "infant_or_elderly": "رضيع أو مسن",
    "pregnant_or_postpartum": "حامل أو بعد الولادة",
    "chronic_condition_or_immunosuppressed": "مرض مزمن أو ضعف مناعة",
}

TRIAGE_FIELDS = {
    **DANGER_FIELDS,
    **URGENT_FIELDS,
    **CONTEXT_FIELDS,
}


def is_male_gender(gender):
    if not gender:
        return False
    val = str(gender).strip().lower()
    return val in {"male", "m", "man", "ذكر", "رجل"}


def is_obgyn_specialty(specialty_name="", clinic_name=""):
    combined = f"{specialty_name or ''} {clinic_name or ''}".strip().lower()
    return any(k in combined for k in OBGYN_KEYWORDS)


def filter_specialty_by_eligibility(
    suggested_specialty,
    suggested_clinic="",
    gender=None,
    fallback_specialty="الطب العام",
    fallback_clinic="عيادة الطب العام",
):
    # يستبعد النساء والولادة فقط إذا كان الجنس ذكراً، ويُبقي أي أنثى مهما كان عمرها
    if is_male_gender(gender) and is_obgyn_specialty(suggested_specialty, suggested_clinic):
        return {
            "specialty": fallback_specialty,
            "clinic": fallback_clinic,
            "adjusted_for_eligibility": True,
        }

    return {
        "specialty": suggested_specialty,
        "clinic": suggested_clinic,
        "adjusted_for_eligibility": False,
    }


def evaluate_triage(answers):
    danger = [
        label
        for key, label in DANGER_FIELDS.items()
        if answers.get(key) is True
    ]

    urgent = [
        label
        for key, label in URGENT_FIELDS.items()
        if answers.get(key) is True
    ]

    context = [
        label
        for key, label in CONTEXT_FIELDS.items()
        if answers.get(key) is True
    ]

    missing = [
        key
        for key in TRIAGE_FIELDS
        if answers.get(key) is None
    ]

    answered_count = sum(
        answers.get(key) is not None
        for key in TRIAGE_FIELDS
    )

    # الحفاظ على أولوية علامة الخطر المؤكدة.
    if danger:
        level = "EMERGENCY"
        reasons = danger

        message = (
            "تم الإبلاغ عن علامة خطر. "
            "اطلبي مساعدة طبية طارئة ولا تنتظري حجز عيادة."
        )

    elif missing:
        level = "NEEDSINFO"

        # لا نخفي المعلومات المؤكدة لمجرد نقص بقية الإجابات.
        reasons = urgent + context

        if urgent:
            message = (
                "الفرز غير مكتمل بسبب نقص الإجابات، "
                "مع وجود أعراض مُبلّغ عنها تندرج ضمن "
                "القواعد العاجلة التجريبية. "
                "يلزم تقييم مختص لتحديد التصرف والتوقيت؛ "
                "نقص المعلومات لا يقلل أهمية هذه الأعراض."
            )

        elif context:
            message = (
                "الفرز غير مكتمل بسبب نقص الإجابات، "
                "وتوجد عوامل سياقية تحتاج مراجعة مختص. "
                "لا يمكن استنتاج أن الحالة آمنة."
            )

        else:
            message = (
                "الفرز غير مكتمل بسبب نقص الإجابات. "
                "يمكن عرض اقتراح العيادة من مصنف النص، "
                "لكن ذلك لا يحدد درجة الاستعجال "
                "ولا يثبت سلامة الحالة."
            )

    elif urgent:
        level = "URGENT"
        reasons = urgent

        message = (
            "تحققت قاعدة عاجلة في النموذج التجريبي؛ "
            "يلزم تقييم مختص لتحديد التصرف والتوقيت."
        )

    elif context:
        level = "CLINICAL_REVIEW"
        reasons = context

        message = (
            "توجد عوامل سياقية تحتاج مراجعة مختص؛ "
            "لن نصنف الحالة روتينية اعتمادًا "
            "على هذه القواعد وحدها."
        )

    else:
        level = "ROUTINE"
        reasons = []

        message = (
            "لم تتحقق قواعد الخطر أو الاستعجال المدرجة. "
            "هذا لا يستبعد الطوارئ ولا يثبت سلامة الحالة."
        )

    return {
        "triage_level": level,
        "reasons": reasons,
        "missing_fields": missing,
        "context_flags": context,
        "reported_urgent_flags": urgent,
        "answers_complete": len(missing) == 0,
        "answered_count": answered_count,
        "total_questions": len(TRIAGE_FIELDS),
        "message": message,
        "allow_automatic_booking": False,
        "requires_clinical_review": True,
        "prototype_only": True,
    }