"""Diabetes inputs: the notebook's feature builder (unchanged) plus the questionnaire the app shows.

The app does NOT re-implement feature engineering. It collects answers, encodes them with the same
BRFSS codes as the LLCP2025 survey file, and passes them through `build_features()` copied verbatim
from `diabetes_prediction_cv_three_models.ipynb` (§2.1). That guarantees the models see inputs
prepared exactly as during training.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- notebook §2.1 (verbatim)
REQUIRED = ["_AGE80", "_BMI5", "PHYSHLTH", "MENTHLTH", "SLEPTIM1", "GENHLTH", "_EDUCAG", "_INCOMG1", "CHECKUP1", "_SMOKER3", "_SEX",
            "BPHIGH6", "TOLDHI3", "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "ASTHMA3", "CHCSCNC1", "CHCOCNC1", "CHCCOPD3", "ADDEPEV3",
            "CHCKDNY2", "HAVARTH4", "EXERANY2", "DIFFWALK", "MEDCOST1", "_RFDRHV9", "_FRTLT1A", "_VEGLT1A", "_HLTHPL2", "_RACE", "EMPLOY1", "MARITAL"]


def build_features(d):
    X = pd.DataFrame(index=d.index)
    X["AGE"] = pd.to_numeric(d["_AGE80"], errors="coerce")
    X["BMI"] = pd.to_numeric(d["_BMI5"], errors="coerce") / 100
    X["PHYS_UNHEALTHY_DAYS"] = d["PHYSHLTH"].replace({88: 0, 77: np.nan, 99: np.nan})
    X["MENT_UNHEALTHY_DAYS"] = d["MENTHLTH"].replace({88: 0, 77: np.nan, 99: np.nan})
    X["SLEEP_HRS"] = d["SLEPTIM1"].replace({77: np.nan, 99: np.nan})
    X["GEN_HEALTH"] = d["GENHLTH"].replace({7: np.nan, 9: np.nan})
    X["EDUCATION"] = d["_EDUCAG"].replace({9: np.nan})
    X["INCOME"] = d["_INCOMG1"].replace({9: np.nan})
    X["CHECKUP"] = d["CHECKUP1"].replace({8: 5, 7: np.nan, 9: np.nan})
    X["SMOKER_STATUS"] = d["_SMOKER3"].replace({9: np.nan})
    X["MALE"] = d["_SEX"].map({1: 1, 2: 0})
    yes_no = {1: 1, 2: 0}
    binary = {"HIGH_BP": "BPHIGH6", "HIGH_CHOL": "TOLDHI3", "HEART_ATTACK": "CVDINFR4", "CHD": "CVDCRHD4", "STROKE": "CVDSTRK3",
              "ASTHMA": "ASTHMA3", "SKIN_CANCER": "CHCSCNC1", "OTHER_CANCER": "CHCOCNC1", "COPD": "CHCCOPD3", "DEPRESSION": "ADDEPEV3",
              "KIDNEY_DISEASE": "CHCKDNY2", "ARTHRITIS": "HAVARTH4", "ANY_EXERCISE": "EXERANY2", "DIFF_WALKING": "DIFFWALK",
              "COST_BARRIER": "MEDCOST1"}
    for name, col in binary.items(): X[name] = d[col].map(yes_no)
    X["HIGH_BP"] = d["BPHIGH6"].map({1: 1, 2: 0, 3: 0, 4: 0})        # BPHIGH6: 1 yes, 2 yes-in-pregnancy-only, 3 no, 4 borderline (7/9 -> missing)
    X["HEAVY_DRINKER"] = d["_RFDRHV9"].map({1: 0, 2: 1})
    X["FRUIT_DAILY"] = d["_FRTLT1A"].map({1: 1, 2: 0})
    X["VEG_DAILY"] = d["_VEGLT1A"].map({1: 1, 2: 0})
    X["NO_INSURANCE"] = d["_HLTHPL2"].map({1: 0, 2: 1})
    X["RACE"] = d["_RACE"].replace({9: np.nan}).astype("object")
    X["EMPLOYMENT"] = d["EMPLOY1"].replace({9: np.nan}).astype("object")
    X["MARITAL"] = d["MARITAL"].replace({9: np.nan}).astype("object")
    X.loc[~X["BMI"].between(12, 70), "BMI"] = np.nan                # implausible values -> missing
    X.loc[~X["SLEEP_HRS"].between(1, 24), "SLEEP_HRS"] = np.nan
    X.loc[~X["AGE"].between(18, 110), "AGE"] = np.nan
    return X


numeric_cols = ["AGE", "BMI", "PHYS_UNHEALTHY_DAYS", "MENT_UNHEALTHY_DAYS", "SLEEP_HRS"]
ordinal_cols = ["GEN_HEALTH", "EDUCATION", "INCOME", "CHECKUP", "SMOKER_STATUS"]
nominal_cols = ["RACE", "EMPLOYMENT", "MARITAL"]


def binary_cols_of(X):
    return [c for c in X.columns if c not in numeric_cols + ordinal_cols + nominal_cols]


# ---------------------------------------------------------------- questionnaire
UNKNOWN = "Don't know / prefer not to say"
YES_NO = [("Yes", 1), ("No", 2)]


def _ask(label):
    return f"Please answer: “{label}”" + ("" if label.endswith("?") else ".")


MAX_UNKNOWN_SHARE = 0.5      # refuse to estimate when most answers are unknown


def _q(raw, feature, label, options=None, unknown_code=None, kind="choice", help=None, **extra):
    return dict(raw=raw, feature=feature, label=label, options=options, unknown_code=unknown_code,
                kind=kind, help=help, **extra)


SECTIONS = [
    ("About you", [
        _q("_AGE80", "AGE", "Age (years)", kind="int", min=18, max=120, required=True,
           help="Must be 18 or older (the survey only includes adults). The survey records ages above 80 as 80."),
        _q("_SEX", "MALE", "Sex", [("Male", 1), ("Female", 2)], 9),
        _q("_RACE", "RACE", "Race / ethnicity", [
            ("White, non-Hispanic", 1), ("Black, non-Hispanic", 2), ("American Indian or Alaskan Native, non-Hispanic", 3),
            ("Asian, non-Hispanic", 4), ("Native Hawaiian or other Pacific Islander, non-Hispanic", 5),
            ("Other race, non-Hispanic", 6), ("Multiracial, non-Hispanic", 7), ("Hispanic", 8)], 9),
        _q("MARITAL", "MARITAL", "Marital status", [
            ("Married", 1), ("Divorced", 2), ("Widowed", 3), ("Separated", 4), ("Never married", 5),
            ("A member of an unmarried couple", 6)], 9),
        _q("_EDUCAG", "EDUCATION", "Highest level of education", [
            ("Did not graduate high school", 1), ("Graduated high school", 2),
            ("Attended college or technical school", 3), ("Graduated from college or technical school", 4)], 9),
        _q("_INCOMG1", "INCOME", "Annual household income (US$)", [
            ("Less than $15,000", 1), ("$15,000 – $24,999", 2), ("$25,000 – $34,999", 3), ("$35,000 – $49,999", 4),
            ("$50,000 – $99,999", 5), ("$100,000 – $199,999", 6), ("$200,000 or more", 7)], 9),
        _q("EMPLOY1", "EMPLOYMENT", "Employment status", [
            ("Employed for wages", 1), ("Self-employed", 2), ("Out of work for 1 year or more", 3),
            ("Out of work for less than 1 year", 4), ("A homemaker", 5), ("A student", 6), ("Retired", 7),
            ("Unable to work", 8)], 9),
    ]),
    ("General health and lifestyle", [
        _q("GENHLTH", "GEN_HEALTH", "In general, how would you rate your health?", [
            ("Excellent", 1), ("Very good", 2), ("Good", 3), ("Fair", 4), ("Poor", 5)], 7),
        _q("PHYSHLTH", "PHYS_UNHEALTHY_DAYS", "Days in the past 30 when your PHYSICAL health was not good",
           kind="int", min=0, max=30, unknown_code=77, help="Include illness and injury. Enter 0 if none."),
        _q("MENTHLTH", "MENT_UNHEALTHY_DAYS", "Days in the past 30 when your MENTAL health was not good",
           kind="int", min=0, max=30, unknown_code=77, help="Include stress, depression and problems with emotions. Enter 0 if none."),
        _q("SLEPTIM1", "SLEEP_HRS", "Average hours of sleep in a 24-hour period",
           kind="int", min=1, max=24, unknown_code=77),
        _q("CHECKUP1", "CHECKUP", "When did you last visit a doctor for a routine check-up?", [
            ("Within the past year", 1), ("1 to 2 years ago", 2), ("2 to 5 years ago", 3),
            ("5 or more years ago", 4), ("Never", 8)], 7),
        _q("EXERANY2", "ANY_EXERCISE", "In the past month, did you do any physical activity or exercise outside your regular job?", YES_NO, 7),
        _q("_SMOKER3", "SMOKER_STATUS", "Smoking status", [
            ("Current smoker – every day", 1), ("Current smoker – some days", 2), ("Former smoker", 3),
            ("Never smoked (fewer than 100 cigarettes in your life)", 4)], 9),
        _q("_RFDRHV9", "HEAVY_DRINKER", "Heavy drinking: more than 14 drinks a week (men) or more than 7 a week (women)?",
           [("Yes", 2), ("No", 1)], 9),
        _q("_FRTLT1A", "FRUIT_DAILY", "Do you usually eat fruit at least once a day?", YES_NO, 9),
        _q("_VEGLT1A", "VEG_DAILY", "Do you usually eat vegetables at least once a day?", YES_NO, 9),
        _q("_HLTHPL2", "NO_INSURANCE", "Do you have any kind of health insurance or health coverage?", YES_NO, 9),
        _q("MEDCOST1", "COST_BARRIER", "In the past 12 months, did cost stop you from seeing a doctor when you needed to?", YES_NO, 7),
        _q("DIFFWALK", "DIFF_WALKING", "Do you have serious difficulty walking or climbing stairs?", YES_NO, 7),
    ]),
    ("Medical history — has a doctor, nurse or other health professional ever told you that you had…", [
        _q("BPHIGH6", "HIGH_BP", "…high blood pressure?", [
            ("Yes", 1), ("Yes, but only during pregnancy", 2), ("No", 3), ("Borderline high / pre-hypertensive", 4)], 7),
        _q("TOLDHI3", "HIGH_CHOL", "…high cholesterol?", YES_NO, 7),
        _q("CVDINFR4", "HEART_ATTACK", "…a heart attack (myocardial infarction)?", YES_NO, 7),
        _q("CVDCRHD4", "CHD", "…angina or coronary heart disease?", YES_NO, 7),
        _q("CVDSTRK3", "STROKE", "…a stroke?", YES_NO, 7),
        _q("CHCKDNY2", "KIDNEY_DISEASE", "…kidney disease? (not kidney stones, bladder infection or incontinence)", YES_NO, 7),
        _q("ASTHMA3", "ASTHMA", "…asthma?", YES_NO, 7),
        _q("CHCCOPD3", "COPD", "…COPD, emphysema or chronic bronchitis?", YES_NO, 7),
        _q("CHCSCNC1", "SKIN_CANCER", "…skin cancer that is not melanoma?", YES_NO, 7),
        _q("CHCOCNC1", "OTHER_CANCER", "…melanoma or any other type of cancer?", YES_NO, 7),
        _q("ADDEPEV3", "DEPRESSION", "…a depressive disorder (depression, major depression, dysthymia)?", YES_NO, 7),
        _q("HAVARTH4", "ARTHRITIS", "…arthritis, rheumatoid arthritis, gout, lupus or fibromyalgia?", YES_NO, 7),
    ]),
]

ALL_QUESTIONS = [q for _, qs in SECTIONS for q in qs]
assert sorted([q["raw"] for q in ALL_QUESTIONS] + ["_BMI5"]) == sorted(REQUIRED), "questionnaire must cover all 33 inputs"

# BMI is asked separately (height/weight or BMI directly)
BMI_MODES = ["Height and weight (metric: cm, kg)", "Height and weight (US: ft/in, lb)", "I know my BMI", UNKNOWN]
BMI_LIMITS = (12.0, 70.0)               # notebook: implausible BMI outside 12-70 -> missing


def compute_bmi(mode, height_cm=None, weight_kg=None, feet=None, inches=None, pounds=None, bmi=None):
    """Return (bmi or None, list of error messages)."""
    errs = []
    if mode == BMI_MODES[0]:
        if height_cm is None or weight_kg is None:
            return None, ["Height and weight: please enter both your height (cm) and weight (kg)."]
        if not 100 <= height_cm <= 250: errs.append("Height must be between 100 and 250 cm.")
        if not 25 <= weight_kg <= 350: errs.append("Weight must be between 25 and 350 kg.")
        if errs: return None, errs
        value = weight_kg / (height_cm / 100) ** 2
    elif mode == BMI_MODES[1]:
        if feet is None or inches is None or pounds is None:
            return None, ["Height and weight: please enter feet, inches and pounds (use 0 inches if needed)."]
        if not 3 <= feet <= 8: errs.append("Height (feet) must be between 3 and 8.")
        if not 0 <= inches < 12: errs.append("Height (inches) must be between 0 and 11.9.")
        if not 50 <= pounds <= 800: errs.append("Weight must be between 50 and 800 lb.")
        if errs: return None, errs
        value = 703.0 * pounds / (feet * 12 + inches) ** 2
    elif mode == BMI_MODES[2]:
        if bmi is None:
            return None, ["BMI: please enter your BMI, or choose another option."]
        value = float(bmi)
    else:
        return None, []
    lo, hi = BMI_LIMITS
    if not lo <= value <= hi:
        what = "the BMI you entered" if mode == BMI_MODES[2] else "your height and weight"
        return None, [f"The BMI works out to {value:.1f}, which is outside the range the models were trained on "
                      f"({lo:.0f}–{hi:.0f}). Please check {what}."]
    return round(value, 1), []


def answers_to_raw(answers: dict, bmi_value, hidden: set = frozenset()):
    """Validate questionnaire answers and encode them as one BRFSS-coded row.

    answers: raw column -> value. For choice questions the value is the option LABEL (or UNKNOWN);
             for numeric questions it is a number, None (not filled in) or UNKNOWN.
    hidden:  raw columns not shown to the user (features the models do not use) -> set to missing.
    Returns (DataFrame with one row of raw BRFSS codes, list of error messages, list of notes).
    """
    row, errors, notes = {}, [], []
    for q in ALL_QUESTIONS:
        col, val = q["raw"], answers.get(q["raw"])
        if col in hidden:
            row[col] = np.nan
            continue
        if q["kind"] == "choice":
            lookup = dict(q["options"])
            if val is None:
                errors.append(_ask(q["label"]))
            elif val == UNKNOWN:
                row[col] = float(q["unknown_code"])
            elif val in lookup:
                row[col] = float(lookup[val])
            else:
                errors.append(f"“{q['label']}”: '{val}' is not one of the allowed answers.")
        else:  # integer question
            if val == UNKNOWN and q.get("unknown_code") is not None:
                row[col] = float(q["unknown_code"]); continue
            if val is None or (isinstance(val, float) and math.isnan(val)):
                errors.append(_ask(q["label"]) + ("" if q.get("required") else f" (or tick “{UNKNOWN}”)."))
                continue
            try:
                v = float(val)
            except (TypeError, ValueError):
                errors.append(f"“{q['label']}” must be a number."); continue
            if v != int(v):
                errors.append(f"“{q['label']}” must be a whole number."); continue
            if not q["min"] <= v <= q["max"]:
                errors.append(f"“{q['label']}” must be between {q['min']} and {q['max']} (you entered {int(v)}).")
                continue
            if col == "_AGE80" and v > 80:
                notes.append("Ages above 80 are recorded as 80 in the training survey, so 80 was used.")
                v = 80.0
            row[col] = v
    row["_BMI5"] = np.nan if bmi_value is None else float(round(bmi_value * 100))
    if bmi_value is None and "_BMI5" not in hidden:
        notes.append("BMI was not given; the models will use a typical value learned from the training data instead.")
    shown = [q for q in ALL_QUESTIONS if q["raw"] not in hidden]
    n_unknown = sum(1 for q in shown if answers.get(q["raw"]) == UNKNOWN)
    if shown and n_unknown / len(shown) > MAX_UNKNOWN_SHARE:
        errors.append(f"{n_unknown} of {len(shown)} questions are answered “{UNKNOWN}”. With that little information "
                      "the estimate would mostly reflect the average survey respondent, not you. Please answer more questions.")
    elif n_unknown:
        notes.append(f"{n_unknown} question(s) were answered “{UNKNOWN}”. Those values are filled in with typical "
                     "values from the training data, which makes the estimate less specific to you.")
    if errors:
        return None, errors, notes
    return pd.DataFrame([row])[REQUIRED], errors, notes
