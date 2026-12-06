SYMPTOM_QUESTIONS = {
    "age": "What is your age?",
    "family_history": "Do you have a strong family history of breast/ovarian cancer or a known BRCA mutation?",
    "lump": "1. Do you feel a new, hard, or painless lump in your breast or underarm area?",
    "nipple_changes": "2. Have you noticed nipple changes, such as inversion (pulling inward) or unexpected fluid/bloody discharge?",
    "skin_changes": "3. Are there any skin changes, such as dimpling, puckering, redness, or a 'peel of an orange' texture?",
    "pain": "4. Are you experiencing persistent, unexplained breast pain that doesn't go away with your menstrual cycle?",
    "size_change": "5. Have you noticed a sudden or unexplained change in the overall size or shape of your breast?",
    "duration_weeks": "How many weeks have you been experiencing these symptoms? (Enter 0 if less than 1 week)"
}


def evaluate_symptoms(responses: dict, demographics: dict) -> dict:
    """
    Evaluates responses based on standard clinical triage guidelines,
    adjusted for age, family history, and symptom duration.
    """
    age = demographics["age"]
    family_history = demographics["family_history"]
    duration = demographics["duration_weeks"]

    high_risk_symptoms = (
        responses["lump"]
        or responses["nipple_changes"]
        or responses["skin_changes"]
    )
    mod_risk_symptoms = responses["pain"] or responses["size_change"]

    # High-Risk / Red Flag Symptoms
    if high_risk_symptoms:
        urgency = "HIGH / URGENT"
        recommendation = (
            "You have reported 'red flag' symptoms (e.g., lump, skin changes, nipple discharge). "
            "While these can be benign, they require immediate clinical evaluation.\n"
        )
        if duration >= 4:
            recommendation += "CRITICAL: Because these symptoms have persisted for 4 weeks or more, do not delay.\n"
        recommendation += "Action: Schedule an appointment with your healthcare provider or a breast clinic within the next 1-3 days."

    # Moderate-Risk Symptoms
    elif mod_risk_symptoms:
        # Escalate moderate symptoms if high-risk demographics or prolonged duration are present
        if family_history or duration >= 4:
            urgency = "HIGH / ESCALATED"
            recommendation = "You reported changes like persistent pain or size changes. "
            if family_history and duration >= 4:
                recommendation += "Normally these are moderate risk, but due to your family history AND the 4+ week duration, your urgency is escalated.\n"
            elif family_history:
                recommendation += "Normally these are moderate risk, but due to your strong family history, your urgency is escalated.\n"
            else:
                recommendation += "Because these symptoms have persisted for 4 weeks or more, your urgency is escalated.\n"

            recommendation += "Action: Please schedule an appointment with a doctor within the next few days."
        else:
            urgency = "MODERATE"
            recommendation = (
                "You reported changes like persistent pain or size changes. "
                "These often have non-cancerous causes (like hormonal changes or cysts), but still require medical attention if they persist.\n"
                "Action: Monitor closely, and schedule a routine check-up with your doctor within the next 1-2 weeks."
            )

    # Low-Risk / No Symptoms
    else:
        urgency = "LOW / ROUTINE"
        recommendation = "You did not report any acute symptoms.\n"

        # Tailor routine advice based on demographics
        if family_history:
            recommendation += "Action: Because you have a family history, consult your doctor about an accelerated early-screening schedule or genetic counseling."
        elif age >= 40:
            recommendation += "Action: Based on your age, ensure you are scheduling your annual or biennial routine mammograms. Continue with self-awareness."
        else:
            recommendation += "Action: Continue with routine breast self-awareness and standard physicals."

    # Clinical Gate: Recommend Stage 2 Mammogram for MODERATE, HIGH / ESCALATED, or HIGH / URGENT
    recommend_mammogram = urgency != "LOW / ROUTINE"

    return {
        "urgency": urgency,
        "recommendation": recommendation,
        "recommend_mammogram": recommend_mammogram,
    }