# Article submission content

Material for the article planned for this product. The product code on the default branch is unchanged.

| Item | Value |
|------|-------|
| Target venue | MIE 2027 – Medical Informatics Europe |
| Type | conf |
| Deadline | not stated – فراخوان هنوز باز نشده است |
| Official page | https://mie2027.efmi.org/call-for-papers |
| Abstract rule (EasyChair conference) | Plain-text abstract pasted into the EasyChair form; avoid formatting, special symbols and references. Typical length 150–250 words; keywords 3–6. |

## Title
ReadmitCal: Are 30-Day Readmission Models for Patients with Diabetes Already Calibrated? A Negative Result on 69,990 Patients

## Abstract (draft)
Hospital readmission risk models are used to allocate follow-up resources, and calibration of their probabilities is often recommended. We test whether post-hoc recalibration, overall and within subgroups, improves 30-day readmission models for patients with diabetes. Using the UCI Diabetes 130-US hospitals data (69,990 patients) with patient-level splits, we trained standard classifiers and compared Platt scaling, isotonic regression, temperature scaling and the same methods fitted per subgroup. The models were already well calibrated before any correction, with an expected calibration error of about 0.007, and neither recalibration nor subgroup recalibration helped. Discrimination was modest, with an AUROC of only 0.645. We report this as a negative result: for this data set calibration is not the limiting problem and discrimination is. Temporal validation, confidence intervals over several splits and a comparison with published fairness audits are [to be measured]. The study indicates that calibration auditing should check first whether a model is already calibrated and gives a reproducible benchmark for health informatics.

**Keywords:** hospital readmission; calibration; diabetes; negative result; medical informatics

## Before submitting
1. Replace every `[bracketed]` placeholder with values the team measured; nothing marked `[to be measured]` has a result yet.
2. Patent rule: do not disclose methods covered by this product's filed claims; a patent attorney must review before submission.
3. Add author names and affiliations; confirm the abstract limits in the venue's author guidelines (the limits above are typical for the venue family).
4. Numbers are the results recorded for this venue in the page database (owner's own runs). Check them against the paper-drafts before use; anything marked [to be measured] has not been measured.
5. The Word file for the submission system is in the platform repository (`outputs/abstracts/`).
