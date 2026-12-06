# Tri-Modal Breast Cancer Clinical Decision Support System (CDSS)

A sequential gating **Clinical Decision Support System (CDSS)** for breast cancer screening and diagnostic triage. The platform integrates rule-based clinical symptom stratification, high-sensitivity mammography classification (`EfficientNetV2B0`), and 5-pass Test-Time Augmentation (TTA) histopathology confirmation—paired with **Grad-CAM visual saliency overlays**, an **asynchronous SQLite patient case registry**, and **printable multidisciplinary clinical reports**.

---

## System Architecture & Sequential Clinical Gating

To minimize false-negative diagnostic misses while preventing unnecessary invasive procedures, the pipeline enforces a **0.30 (30.0%) sensitivity-prioritized probability cutoff** across imaging gates:

```mermaid
flowchart TD
    A[Patient Entry / Case ID] --> B[Stage 1: Clinical Symptom & Risk Triage]
    B -->|LOW / ROUTINE| C[Exit: Routine Screening & Self-Awareness]
    B -->|MODERATE / HIGH / ESCALATED| D[Stage 2: Diagnostic Mammography<br/>EfficientNetV2B0 • 300×300 • Z-Score Norm]
    D -->|Probability < 30.0%| E[Exit: Benign on Imaging<br/>Invasive Biopsy Spared]
    D -->|Probability ≥ 30.0%| F[Stage 3: Histopathology Biopsy<br/>EfficientNetV2B0 • 224×224 • 5-Pass TTA]
    F -->|Mean TTA < 30.0%| G[Final Verdict: Confirmed Benign<br/>Mammogram False Positive Rescued]
    F -->|Mean TTA ≥ 30.0%| H[Final Verdict: Confirmed Malignant<br/>Urgent Surgical / Medical Oncology Referral]
    D -.-> I[Grad-CAM Saliency Map]
    F -.-> I
    H -.-> J[SQLite Case Registry & Printable PDF Report]
    G -.-> J