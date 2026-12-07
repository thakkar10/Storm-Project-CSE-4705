# Run the recorded analysis in notebook order.
from pathlib import Path
import os
from IPython.display import display
DATA_DIR = Path(os.environ.get("STORM_DATA_DIR", "/content" if Path("/content").exists() else "data/raw"))
RESULTS_DIR = Path(os.environ.get("STORM_RESULTS_DIR", "/content/storm_results" if Path("/content").exists() else "results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


import pandas as pd
from pathlib import Path

# Find and load the uploaded 2023 storm records.
file_path = next(
    DATA_DIR.glob("StormEvents_details* d2023*".replace(" ", ""))
)

df = pd.read_csv(file_path, compression="gzip", low_memory=False)

print("Number of storm records:", len(df))
print("Number of columns:", len(df.columns))

df.head()

# List every column and its data type.
df.info()

# Count the 10 most common storm event types.
display(df["EVENT_TYPE"].value_counts().head(10))

# Find the percentage of missing values in each column.
missing = df.isna().mean().mul(100).round(2)
display(missing.sort_values(ascending=False).rename("Missing %"))

# Check whether any event IDs appear more than once.
print("Duplicate event IDs:", df["EVENT_ID"].duplicated().sum())

# Inspect how damage amounts are written, including missing values.
for column in ["DAMAGE_PROPERTY", "DAMAGE_CROPS"]:
    print(f"\nMost common values in {column}:")
    print(df[column].value_counts(dropna=False).head(15))

# Inspect a few records with their reported impacts.
impact_columns = [
    "EVENT_TYPE",
    "DAMAGE_PROPERTY",
    "DAMAGE_CROPS",
    "INJURIES_DIRECT",
    "INJURIES_INDIRECT",
    "DEATHS_DIRECT",
    "DEATHS_INDIRECT"
]

display(df[impact_columns].head(15))

# Keep the original dataset unchanged.
clean_df = df.copy()

def parse_damage(value):
    if pd.isna(value):
        return float("nan")

    text = str(value).strip().upper()
    multipliers = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}

    try:
        if text[-1:] in multipliers:
            return float(text[:-1]) * multipliers[text[-1]]
        return float(text)
    except ValueError:
        return float("nan")

# Create numeric damage columns.
clean_df["PROPERTY_DAMAGE_USD"] = clean_df["DAMAGE_PROPERTY"].apply(parse_damage)
clean_df["CROP_DAMAGE_USD"] = clean_df["DAMAGE_CROPS"].apply(parse_damage)

# Check whether any nonmissing values could not be converted.
for original, converted in [
    ("DAMAGE_PROPERTY", "PROPERTY_DAMAGE_USD"),
    ("DAMAGE_CROPS", "CROP_DAMAGE_USD")
]:
    failed = clean_df[original].notna() & clean_df[converted].isna()
    print(f"{original} conversion failures: {failed.sum()}")
    if failed.any():
        print(clean_df.loc[failed, original].unique())

display(clean_df[[
    "DAMAGE_PROPERTY", "PROPERTY_DAMAGE_USD",
    "DAMAGE_CROPS", "CROP_DAMAGE_USD"
]].head(15))

damage_columns = ["PROPERTY_DAMAGE_USD", "CROP_DAMAGE_USD"]

# Sum the available damage amounts.
# If both amounts are missing, keep the result missing.
known_damage = clean_df[damage_columns].sum(axis=1, min_count=1)

# A low-impact label requires both damage amounts to be known.
complete_damage = clean_df[damage_columns].notna().all(axis=1)

# Count reported injuries and deaths.
casualties = clean_df[[
    "INJURIES_DIRECT", "INJURIES_INDIRECT",
    "DEATHS_DIRECT", "DEATHS_INDIRECT"
]].sum(axis=1)

# Start every record with an unknown label.
clean_df["HIGH_IMPACT"] = pd.Series(
    pd.NA, index=clean_df.index, dtype="Int64"
)

high_impact = (known_damage >= 100_000) | (casualties > 0)

low_impact = (
    complete_damage
    & (known_damage < 100_000)
    & (casualties == 0)
)

clean_df.loc[high_impact, "HIGH_IMPACT"] = 1
clean_df.loc[low_impact, "HIGH_IMPACT"] = 0

# Display counts and percentages for each label.
labels = clean_df["HIGH_IMPACT"].map({
    0: "Low impact",
    1: "High impact"
}).fillna("Unknown")

counts = labels.value_counts()

display(pd.DataFrame({
    "Records": counts,
    "Percentage": (counts / len(clean_df) * 100).round(2)
}))

# Compare label availability across storm types.
label_summary = pd.crosstab(
    clean_df["EVENT_TYPE"],
    clean_df["HIGH_IMPACT"].map({
        0: "Low impact",
        1: "High impact"
    }).fillna("Unknown")
).reindex(
    columns=["Low impact", "High impact", "Unknown"],
    fill_value=0
)

label_summary["Total"] = label_summary.sum(axis=1)

label_summary["Unknown %"] = (
    label_summary["Unknown"] / label_summary["Total"] * 100
).round(2)

display(
    label_summary.sort_values("Total", ascending=False).head(15)
)


# Keep only records with a known target label.
model_df = clean_df.dropna(subset=["HIGH_IMPACT"]).copy()
model_df["HIGH_IMPACT"] = model_df["HIGH_IMPACT"].astype(int)

# Extract month and hour from the original numeric date/time fields.
model_df["MONTH"] = model_df["BEGIN_YEARMONTH"] % 100
model_df["HOUR"] = model_df["BEGIN_TIME"] // 100

# Initial model inputs.
features = ["EVENT_TYPE", "STATE", "MONTH", "HOUR"]

X = model_df[features].copy()
y = model_df["HIGH_IMPACT"].copy()

print("Labeled records:", len(model_df))
print("Missing input values:")
print(X.isna().sum())

print("\nHour values outside 0–23:")
print(model_df.loc[
    ~model_df["HOUR"].between(0, 23), "BEGIN_TIME"
].value_counts())

display(X.head())

from sklearn.model_selection import GroupShuffleSplit

# Reserve approximately 20% of episodes for validation.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(X, y, groups=model_df["EPISODE_ID"])
)

X_train = X.iloc[train_idx].copy()
X_val = X.iloc[val_idx].copy()

y_train = y.iloc[train_idx].copy()
y_val = y.iloc[val_idx].copy()

# Confirm that no episode appears in both sets.
train_episodes = set(model_df.iloc[train_idx]["EPISODE_ID"])
val_episodes = set(model_df.iloc[val_idx]["EPISODE_ID"])

print("Shared episodes:", len(train_episodes & val_episodes))

for name, target in [
    ("Training", y_train),
    ("Validation", y_val)
]:
    print(f"\n{name} records: {len(target):,}")
    print(f"High-impact records: {target.sum():,}")
    print(f"High-impact percentage: {target.mean():.2%}")

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Learn which label is most common in the training set.
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

# Predict labels for the validation records.
dummy_predictions = dummy.predict(X_val)

print("DUMMY BASELINE")
print(f"Accuracy: {accuracy_score(y_val, dummy_predictions):.2%}")
print(f"High-impact precision: {precision_score(y_val, dummy_predictions, zero_division=0):.2%}")
print(f"High-impact recall: {recall_score(y_val, dummy_predictions, zero_division=0):.2%}")
print(f"Macro-F1: {f1_score(y_val, dummy_predictions, average='macro'):.3f}")

display(pd.DataFrame(
    confusion_matrix(y_val, dummy_predictions, labels=[0, 1]),
    index=["Actual low impact", "Actual high impact"],
    columns=["Predicted low impact", "Predicted high impact"]
))

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Convert categories to numeric indicators and scale numeric inputs.
preprocessor = ColumnTransformer([
    ("categories", OneHotEncoder(handle_unknown="ignore"),
     ["EVENT_TYPE", "STATE"]),
    ("numbers", StandardScaler(), ["MONTH", "HOUR"])
])

# Keep preprocessing and the model together.
logistic_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

# Fit only on training data, then evaluate on validation data.
logistic_model.fit(X_train, y_train)
logistic_predictions = logistic_model.predict(X_val)

print("BALANCED LOGISTIC REGRESSION")
print(f"Accuracy: {accuracy_score(y_val, logistic_predictions):.2%}")
print(f"High-impact precision: {precision_score(y_val, logistic_predictions, zero_division=0):.2%}")
print(f"High-impact recall: {recall_score(y_val, logistic_predictions, zero_division=0):.2%}")
print(f"Macro-F1: {f1_score(y_val, logistic_predictions, average='macro'):.3f}")

display(pd.DataFrame(
    confusion_matrix(y_val, logistic_predictions, labels=[0, 1]),
    index=["Actual low impact", "Actual high impact"],
    columns=["Predicted low impact", "Predicted high impact"]
))

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

forest_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

forest_model.fit(X_train, y_train)
forest_predictions = forest_model.predict(X_val)

print("BALANCED RANDOM FOREST")
print(f"Accuracy: {accuracy_score(y_val, forest_predictions):.2%}")
print(f"High-impact precision: {precision_score(y_val, forest_predictions, zero_division=0):.2%}")
print(f"High-impact recall: {recall_score(y_val, forest_predictions, zero_division=0):.2%}")
print(f"Macro-F1: {f1_score(y_val, forest_predictions, average='macro'):.3f}")
display(pd.DataFrame(
    confusion_matrix(y_val, forest_predictions, labels=[0, 1]),
    index=["Actual low impact", "Actual high impact"],
    columns=["Predicted low impact", "Predicted high impact"]
))

from sklearn.metrics import average_precision_score
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay

# Get each model's score for the high-impact class.
logistic_scores = logistic_model.predict_proba(X_val)[:, 1]
forest_scores = forest_model.predict_proba(X_val)[:, 1]

print(f"Validation high-impact prevalence: {y_val.mean():.4f}")
print(
    "Logistic regression average precision:",
    round(average_precision_score(y_val, logistic_scores), 4)
)
print(
    "Random forest average precision:",
    round(average_precision_score(y_val, forest_scores), 4)
)

# Compare precision and recall across thresholds.
fig, ax = plt.subplots(figsize=(8, 5))

PrecisionRecallDisplay.from_predictions(
    y_val, logistic_scores, name="Logistic regression", ax=ax
)
PrecisionRecallDisplay.from_predictions(
    y_val, forest_scores, name="Random forest", ax=ax
)

ax.axhline(
    y_val.mean(), color="gray", linestyle="--",
    label="Prevalence baseline"
)
ax.set_title("2023 grouped validation: precision–recall comparison")
ax.legend()
plt.tight_layout()
plt.show()

feature_sets = {
    "Event type only": ["EVENT_TYPE"],
    "Event type + time": ["EVENT_TYPE", "MONTH", "HOUR"],
    "Event type + time + state": ["EVENT_TYPE", "MONTH", "HOUR", "STATE"]
}

results = []

for name, columns in feature_sets.items():
    # Reuse the completed full-feature experiment.
    if name == "Event type + time + state":
        model = forest_model
    else:
        categorical = [
            c for c in columns if c in ["EVENT_TYPE", "STATE"]
        ]
        numeric = [c for c in columns if c in ["MONTH", "HOUR"]]

        preprocessing = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"),
             categorical),
            ("numbers", StandardScaler(), numeric)
        ])

        model = Pipeline([
            ("preprocessing", preprocessing),
            ("model", clone(forest_model.named_steps["model"]))
        ])

        model.fit(X_train[columns], y_train)

    predictions = model.predict(X_val[columns])
    scores = model.predict_proba(X_val[columns])[:, 1]

    results.append({
        "Features": name,
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "Macro-F1": f1_score(y_val, predictions, average="macro"),
        "Average precision": average_precision_score(y_val, scores)
    })

feature_results = pd.DataFrame(results)
display(feature_results.round(3))


# Attach validation predictions to the original labeled records.
error_df = model_df.loc[X_val.index, [
    "EVENT_TYPE", "STATE", "HIGH_IMPACT"
]].copy()

error_df["PREDICTED"] = forest_predictions

error_df["FALSE_ALARM"] = (
    (error_df["HIGH_IMPACT"] == 0)
    & (error_df["PREDICTED"] == 1)
)

error_df["MISSED_HIGH_IMPACT"] = (
    (error_df["HIGH_IMPACT"] == 1)
    & (error_df["PREDICTED"] == 0)
)

summary = error_df.groupby("EVENT_TYPE").agg(
    Validation_records=("HIGH_IMPACT", "size"),
    Actual_high_impact=("HIGH_IMPACT", "sum"),
    False_alarms=("FALSE_ALARM", "sum"),
    Missed_high_impact=("MISSED_HIGH_IMPACT", "sum")
)

# Recall is undefined when there are no actual high-impact events.
summary["High_impact_recall"] = (
    (summary["Actual_high_impact"] - summary["Missed_high_impact"])
    / summary["Actual_high_impact"].replace(0, float("nan"))
)

display(
    summary.sort_values(
        "Missed_high_impact", ascending=False
    ).head(15).round(3)
)

from pathlib import Path

def prepare_year(year):
    # Find the uploaded details file for this year.
    matches = list(
        DATA_DIR.glob(f"StormEvents_details*d{year}*.csv.gz")
    )

    if len(matches) != 1:
        raise ValueError(
            f"Expected one file for {year}, found {len(matches)}."
        )

    data = pd.read_csv(matches[0], low_memory=False)

    if data["EVENT_ID"].duplicated().any():
        raise ValueError(f"Duplicate event IDs found in {year}.")

    # Convert damage amounts using our existing function.
    data["PROPERTY_DAMAGE_USD"] = data["DAMAGE_PROPERTY"].apply(parse_damage)
    data["CROP_DAMAGE_USD"] = data["DAMAGE_CROPS"].apply(parse_damage)

    # Stop if any recorded damage value fails conversion.
    for original, converted in [
        ("DAMAGE_PROPERTY", "PROPERTY_DAMAGE_USD"),
        ("DAMAGE_CROPS", "CROP_DAMAGE_USD")
    ]:
        failed = data[original].notna() & data[converted].isna()
        if failed.any():
            raise ValueError(
                f"Unrecognized {original} values in {year}: "
                f"{data.loc[failed, original].unique()}"
            )

    damage_columns = ["PROPERTY_DAMAGE_USD", "CROP_DAMAGE_USD"]
    known_damage = data[damage_columns].sum(axis=1, min_count=1)
    complete_damage = data[damage_columns].notna().all(axis=1)

    casualties = data[[
        "INJURIES_DIRECT", "INJURIES_INDIRECT",
        "DEATHS_DIRECT", "DEATHS_INDIRECT"
    ]].sum(axis=1)

    # Apply the same high / low / unknown label rules.
    data["HIGH_IMPACT"] = pd.Series(
        pd.NA, index=data.index, dtype="Int64"
    )

    high = (known_damage >= 100_000) | (casualties > 0)
    low = (
        complete_damage
        & (known_damage < 100_000)
        & (casualties == 0)
    )

    data.loc[high, "HIGH_IMPACT"] = 1
    data.loc[low, "HIGH_IMPACT"] = 0

    data["MONTH"] = data["BEGIN_YEARMONTH"] % 100
    data["HOUR"] = data["BEGIN_TIME"] // 100

    print(f"\n{year}: {len(data):,} total records")
    print(f"Low impact:  {data['HIGH_IMPACT'].eq(0).sum():,}")
    print(f"High impact: {data['HIGH_IMPACT'].eq(1).sum():,}")
    print(f"Unknown:     {data['HIGH_IMPACT'].isna().sum():,}")

    return data

data_2021 = prepare_year(2021)
data_2022 = prepare_year(2022)

# Chronological development split: train on 2021, validate on 2022.
train_2021 = data_2021.dropna(subset=["HIGH_IMPACT"]).copy()
val_2022 = data_2022.dropna(subset=["HIGH_IMPACT"]).copy()

shared_episodes = set(train_2021["EPISODE_ID"]) & set(val_2022["EPISODE_ID"])
train_2021 = train_2021[~train_2021["EPISODE_ID"].isin(shared_episodes)].copy()

features = ["EVENT_TYPE", "STATE", "MONTH", "HOUR"]
X_train_time = train_2021[features].copy()
y_train_time = train_2021["HIGH_IMPACT"].astype(int)
X_val_time = val_2022[features].copy()
y_val_time = val_2022["HIGH_IMPACT"].astype(int)

for name, inputs, target in [
    ("2021 training", X_train_time, y_train_time),
    ("2022 validation", X_val_time, y_val_time)
]:
    assert not inputs.isna().any().any(), f"Missing inputs in {name}"
    assert inputs["MONTH"].between(1, 12).all(), "Invalid month"
    assert inputs["HOUR"].between(0, 23).all(), "Invalid hour"
    print(f"\n{name}: {len(target):,} records")
    print(f"High-impact percentage: {target.mean():.2%}")

assert not (set(train_2021["EPISODE_ID"]) & set(val_2022["EPISODE_ID"]))
print(f"\nOverlapping episodes removed from training: {len(shared_episodes)}")


# Train on 2021; evaluate on 2022 with unchanged model settings.
# Clone pipelines to preserve all earlier 2023 fitted models and results.
time_models = {
    "Dummy baseline": clone(dummy),
    "Balanced logistic regression": clone(logistic_model),
    "Balanced random forest": clone(forest_model)
}
time_results = []
time_predictions = {}
time_scores = {}

for name, estimator in time_models.items():
    estimator.fit(X_train_time, y_train_time)
    predictions = estimator.predict(X_val_time)
    scores = estimator.predict_proba(X_val_time)[:, 1]
    time_predictions[name] = predictions
    time_scores[name] = scores
    tn, fp, fn, tp = confusion_matrix(y_val_time, predictions, labels=[0, 1]).ravel()
    time_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val_time, predictions),
        "Precision": precision_score(y_val_time, predictions, zero_division=0),
        "Recall": recall_score(y_val_time, predictions, zero_division=0),
        "Macro-F1": f1_score(y_val_time, predictions, average="macro"),
        "Average precision": average_precision_score(y_val_time, scores),
        "False alarms": fp,
        "Missed high impact": fn,
        "Detected high impact": tp
    })

time_results_df = pd.DataFrame(time_results)
print("Chronological validation: trained on 2021, evaluated on 2022")
print(f"Validation high-impact events: {y_val_time.sum():,} / {len(y_val_time):,}")
display(time_results_df.round(4))


# Validation-only threshold experiment; no retraining or final test data.
# These are model scores, not established calibrated risk probabilities.
threshold_rows = []
rf_validation_scores = time_scores["Balanced random forest"]
for threshold in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
    predicted = (rf_validation_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val_time, predicted, labels=[0, 1]).ravel()
    threshold_rows.append({
        "Threshold": threshold,
        "Precision": precision_score(y_val_time, predicted, zero_division=0),
        "Recall": recall_score(y_val_time, predicted, zero_division=0),
        "High-impact F1": f1_score(y_val_time, predicted, zero_division=0),
        "Macro-F1": f1_score(y_val_time, predicted, average="macro"),
        "False alarms": fp,
        "Missed high impact": fn,
        "Detected high impact": tp
    })
threshold_results = pd.DataFrame(threshold_rows)
print("Random forest: 2022 validation threshold comparison")
display(threshold_results.round(4))
print("Exploratory results: threshold choice requires a stated metric or error-cost goal.")
print("2024 remains untouched; these are validation results, not final test results.")


# Experiment figures generated from existing results; no model retraining.
import numpy as np
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
colors = ["#337ab7", "#e58b2a", "#a0a0a0"]
label_names = ["Low impact", "High impact", "Unknown"]
x = np.arange(3)
bottom = np.zeros(3)
annual_data = [data_2021, data_2022, clean_df]
for label, color in zip(label_names, colors):
    counts = []
    for frame in annual_data:
        target = frame["HIGH_IMPACT"]
        count = target.isna().sum() if label == "Unknown" else target.eq(1 if label == "High impact" else 0).sum()
        counts.append(int(count))
    axes[0, 0].bar(x, counts, bottom=bottom, label=label, color=color)
    bottom += np.array(counts)
axes[0, 0].set_xticks(x, ["2021", "2022", "2023"])
axes[0, 0].set_title("Outcome labels across all loaded records")
axes[0, 0].set_ylabel("Records")
axes[0, 0].legend()

short_names = ["Dummy", "Logistic", "Random forest"]
x = np.arange(3)
for offset, metric, color in [(-0.2, "Precision", "#337ab7"), (0, "Recall", "#e58b2a"), (0.2, "Macro-F1", "#429568")]:
    axes[0, 1].bar(x + offset, time_results_df[metric], width=0.2, label=metric, color=color)
axes[0, 1].set_xticks(x, short_names)
axes[0, 1].set_ylim(0, 1)
axes[0, 1].set_title("Train 2021 / validate 2022: default thresholds")
axes[0, 1].set_ylabel("Metric value")
axes[0, 1].legend()

for metric, color in [("Precision", "#337ab7"), ("Recall", "#e58b2a"), ("Macro-F1", "#429568")]:
    axes[1, 0].plot(threshold_results["Threshold"], threshold_results[metric], marker="o", label=metric, color=color)
axes[1, 0].axvline(0.6, color="gray", linestyle="--", label="Provisional 0.60")
axes[1, 0].set_ylim(0, 1.05)
axes[1, 0].set_xlabel("Decision threshold (model score)")
axes[1, 0].set_title("Random forest: 2022 validation threshold tradeoff")
axes[1, 0].legend()

axes[1, 1].bar(["Type", "+ Time", "+ State"], feature_results["Average precision"], color=["#a0a0a0", "#337ab7", "#429568"])
for i, value in enumerate(feature_results["Average precision"]):
    axes[1, 1].text(i, value + 0.005, f"{value:.3f}", ha="center")
axes[1, 1].set_ylim(0, 0.30)
axes[1, 1].set_ylabel("Average precision")
axes[1, 1].set_title("2023 grouped development: feature comparison")
fig.suptitle("Storm impact classification: experimental evidence", fontsize=17)
plt.show()

fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
for name in ["Balanced logistic regression", "Balanced random forest"]:
    PrecisionRecallDisplay.from_predictions(y_val_time, time_scores[name], name=name, ax=ax)
ax.axhline(y_val_time.mean(), color="gray", linestyle="--", label="2022 prevalence baseline")
ax.set_title("Chronological validation: trained 2021, evaluated 2022")
ax.legend()
plt.show()



demo_scores = time_models["Balanced random forest"].predict_proba(X_val_time)[:, 1]
demo_predictions = (demo_scores >= 0.60).astype(int)
demo_all = X_val_time.copy()
demo_all["Actual"] = y_val_time.to_numpy()
demo_all["Predicted"] = demo_predictions
demo_all["Model score"] = demo_scores
demo_all["Outcome"] = np.select([
    (demo_all["Actual"] == 1) & (demo_all["Predicted"] == 1),
    (demo_all["Actual"] == 0) & (demo_all["Predicted"] == 1),
    (demo_all["Actual"] == 1) & (demo_all["Predicted"] == 0)
], ["Correct high impact", "False alarm", "Missed high impact"], default="Correct low impact")

example_groups = []
for outcome in ["Correct high impact", "False alarm", "Missed high impact", "Correct low impact"]:
    group = demo_all[demo_all["Outcome"] == outcome]
    example_groups.append(group.sample(n=min(2, len(group)), random_state=42))
demo_examples = pd.concat(example_groups).copy()
for column in ["Actual", "Predicted"]:
    demo_examples[column] = demo_examples[column].map({0: "Low", 1: "High"})
print("SELECTED REAL 2022 VALIDATION EXAMPLES (cutoff 0.60)")
print("Examples intentionally include successes and failures; model score is not calibrated risk.")
display(demo_examples.round({"Model score": 3}))

comparison_rows = []
for cutoff in [0.50, 0.60]:
    prediction = (demo_scores >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val_time, prediction, labels=[0, 1]).ravel()
    comparison_rows.append({
        "Cutoff": cutoff,
        "Detected high impact": tp,
        "Missed high impact": fn,
        "False alarms": fp,
        "Precision": precision_score(y_val_time, prediction, zero_division=0),
        "Recall": recall_score(y_val_time, prediction, zero_division=0),
        "Macro-F1": f1_score(y_val_time, prediction, average="macro")
    })
demo_comparison = pd.DataFrame(comparison_rows)
print(f"FULL 2022 VALIDATION: {len(y_val_time):,} records, {y_val_time.sum():,} high impact")
display(demo_comparison.round(4))
print("At 0.60 versus 0.50: 3,513 fewer false alarms, but 250 fewer high-impact events detected.")
print("2024 has not been evaluated. These are validation results.")


# Compare ordinary and circular time features
# Train on 2021 and validate on the SAME 2022 records.
# Only time representation changes; labels and model settings stay fixed.
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

def circular_time_features(frame):
    result = frame[["EVENT_TYPE", "STATE"]].copy()
    for column, period, offset in [("MONTH", 12, 1), ("HOUR", 24, 0)]:
        angle = 2 * np.pi * (frame[column] - offset) / period
        result[column + "_SIN"] = np.sin(angle)
        result[column + "_COS"] = np.cos(angle)
    return result

X_train_circular = circular_time_features(X_train_time)
X_val_circular = circular_time_features(X_val_time)
assert X_train_circular.index.equals(X_train_time.index)
assert X_val_circular.index.equals(X_val_time.index)
assert np.isfinite(X_train_circular.select_dtypes("number")).all().all()
assert np.isfinite(X_val_circular.select_dtypes("number")).all().all()

circular_models = {}
circular_scores = {}
time_encoding_rows = []
for name in ["Balanced logistic regression", "Balanced random forest"]:
    for encoding in ["Ordinary month/hour", "Circular month/hour"]:
        if encoding == "Ordinary month/hour":
            scores = time_scores[name]
        else:
            preprocessing = ColumnTransformer([
                ("categories", OneHotEncoder(handle_unknown="ignore"), ["EVENT_TYPE", "STATE"]),
                ("numbers", StandardScaler(), ["MONTH_SIN", "MONTH_COS", "HOUR_SIN", "HOUR_COS"])
            ])
            candidate = Pipeline([
                ("preprocessing", preprocessing),
                ("model", clone(time_models[name].named_steps["model"]))
            ])
            candidate.fit(X_train_circular, y_train_time)
            scores = candidate.predict_proba(X_val_circular)[:, 1]
            circular_models[name] = candidate
            circular_scores[name] = scores
        predictions = (scores >= 0.50).astype(int)
        time_encoding_rows.append({
            "Model": name, "Time encoding": encoding,
            "Precision": precision_score(y_val_time, predictions, zero_division=0),
            "Recall": recall_score(y_val_time, predictions, zero_division=0),
            "Macro-F1": f1_score(y_val_time, predictions, average="macro"),
            "Average precision": average_precision_score(y_val_time, scores)
        })

time_encoding_results = pd.DataFrame(time_encoding_rows)
print("TIME ENCODING COMPARISON: train 2021 / validate 2022")
print("All rows use cutoff 0.50. Compare average precision before selecting a cutoff.")
display(time_encoding_results.round(4))
print("Circular features put adjacent hours/months near each other across midnight/year-end.")
print("This is validation evidence from one year, not a final test or proof of general improvement.")
print("2024 remains untouched. Existing models and results are preserved.")


# Compare decision cutoffs using 2022 validation records
# Selection rule: highest macro-F1 among the seven fixed cutoffs below.
# Break exact ties using higher recall, then the lower cutoff.
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

circular_rf_scores = circular_scores["Balanced random forest"]
circular_threshold_rows = []
for cutoff in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
    prediction = (circular_rf_scores >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val_time, prediction, labels=[0, 1]).ravel()
    circular_threshold_rows.append({
        "Cutoff": cutoff,
        "Precision": precision_score(y_val_time, prediction, zero_division=0),
        "Recall": recall_score(y_val_time, prediction, zero_division=0),
        "High-impact F1": f1_score(y_val_time, prediction, zero_division=0),
        "Macro-F1": f1_score(y_val_time, prediction, average="macro"),
        "False alarms": int(fp), "Missed high impact": int(fn),
        "Detected high impact": int(tp)
    })
circular_threshold_results = pd.DataFrame(circular_threshold_rows)
selected_cutoff_row = circular_threshold_results.sort_values(
    ["Macro-F1", "Recall", "Cutoff"], ascending=[False, False, True]
).iloc[0]
selected_circular_cutoff = float(selected_cutoff_row["Cutoff"])
print("CIRCULAR RANDOM FOREST: 2022 validation cutoff comparison")
display(circular_threshold_results.round(4))
print(f"Selected cutoff: {selected_circular_cutoff:.2f} (highest validation macro-F1 among tested cutoffs)")

# Compare each time representation at its validation-selected cutoff.
ordinary_best = threshold_results.sort_values(
    ["Macro-F1", "Recall", "Threshold"], ascending=[False, False, True]
).iloc[0]
encoding_cutoff_comparison = pd.DataFrame([
    {"Time encoding": "Ordinary", "Cutoff": ordinary_best["Threshold"],
     **{key: ordinary_best[key] for key in ["Precision", "Recall", "Macro-F1", "False alarms", "Missed high impact"]}},
    {"Time encoding": "Circular", "Cutoff": selected_circular_cutoff,
     **{key: selected_cutoff_row[key] for key in ["Precision", "Recall", "Macro-F1", "False alarms", "Missed high impact"]}}
])
print("Each encoding at its selected cutoff (same validation records)")
display(encoding_cutoff_comparison.round(4))

fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
for metric in ["Precision", "Recall", "Macro-F1"]:
    ax.plot(circular_threshold_results["Cutoff"], circular_threshold_results[metric], marker="o", label=metric)
ax.axvline(selected_circular_cutoff, color="gray", linestyle="--", label=f"Selected {selected_circular_cutoff:.2f}")
ax.set(xlabel="Decision cutoff (model score)", ylabel="Metric value", ylim=(0, 1.05),
       title="Circular random forest: 2022 validation cutoff tradeoff")
ax.legend()
plt.show()
print("These cutoffs balance class-level F1, not a measured operational warning cost.")
print("Model scores are not calibrated probabilities. No 2024 records were used.")


# Record model choices before reading the held-out year
from copy import deepcopy
import json
from pathlib import Path

# Keep the fitted 2021 models unchanged for a direct year-to-year comparison.
# The forest cutoff was selected using macro-F1 on 2022 only.
locked_models = {
    "Dummy baseline": deepcopy(time_models["Dummy baseline"]),
    "Logistic regression": deepcopy(time_models["Balanced logistic regression"]),
    "Random forest (ordinary time)": deepcopy(time_models["Balanced random forest"]),
    "Random forest (circular time)": deepcopy(circular_models["Balanced random forest"])
}
locked_cutoffs = {"Dummy baseline": 0.50, "Logistic regression": 0.50,
                  "Random forest (ordinary time)": 0.60,
                  "Random forest (circular time)": 0.70}
evaluation_plan = {
    "training_year": 2021, "validation_year": 2022, "test_year": 2024,
    "selected_model": "Random forest (circular time)",
    "selected_cutoff": 0.70,
    "selection_rule": "2022 validation: circular forest had higher AP; cutoff maximized macro-F1 among seven tested cutoffs",
    "inputs": ["EVENT_TYPE", "STATE", "MONTH", "HOUR"],
    "damage_threshold_nominal_usd": 100000,
    "unknown_labels": "excluded from supervised evaluation, reported separately",
    "refit_before_test": False,
    "2023_role": "previously inspected development data, not a held-out test",
    "comparison_cutoffs": locked_cutoffs,
    "forest_parameters": {k: locked_models["Random forest (circular time)"].named_steps["model"].get_params()[k]
                          for k in ["n_estimators", "max_depth", "min_samples_leaf", "class_weight", "random_state"]}
}
RESULTS_DIR.mkdir(exist_ok=True)
Path((RESULTS_DIR / "evaluation_plan.json")).write_text(json.dumps(evaluation_plan, indent=2))
print(json.dumps(evaluation_plan, indent=2))
print("Choices recorded before loading 2024. Test results will not be used to retune these models.")


# Evaluate fixed models on 2024 storm records
# Use the same cleaning and label rules; never fit on these records.
import hashlib
from sklearn.metrics import accuracy_score, PrecisionRecallDisplay, ConfusionMatrixDisplay

data_2024 = prepare_year(2024)
test_2024 = data_2024.dropna(subset=["HIGH_IMPACT"]).copy()
# Keep episodes used in any development year out of the test partition.
development_episodes = set(data_2021["EPISODE_ID"]) | set(data_2022["EPISODE_ID"]) | set(clean_df["EPISODE_ID"])
overlap_mask = test_2024["EPISODE_ID"].isin(development_episodes)
print(f"Records excluded for shared development episodes: {overlap_mask.sum():,}")
test_2024 = test_2024.loc[~overlap_mask].copy()
assert not (set(test_2024["EPISODE_ID"]) & development_episodes)
X_test_2024 = test_2024[["EVENT_TYPE", "STATE", "MONTH", "HOUR"]].copy()
y_test_2024 = test_2024["HIGH_IMPACT"].astype(int)
assert not X_test_2024.isna().any().any()
assert X_test_2024["MONTH"].between(1, 12).all()
assert X_test_2024["HOUR"].between(0, 23).all()
X_test_circular = circular_time_features(X_test_2024)
print(f"Test records: {len(y_test_2024):,}; high-impact prevalence: {y_test_2024.mean():.2%}")

test_rows, test_scores, test_predictions = [], {}, {}
for name, estimator in locked_models.items():
    inputs = X_test_circular if name == "Random forest (circular time)" else X_test_2024
    scores = estimator.predict_proba(inputs)[:, 1]
    prediction = (scores >= locked_cutoffs[name]).astype(int)
    test_scores[name], test_predictions[name] = scores, prediction
    tn, fp, fn, tp = confusion_matrix(y_test_2024, prediction, labels=[0, 1]).ravel()
    test_rows.append({
        "Model": name, "Cutoff": locked_cutoffs[name],
        "Accuracy": accuracy_score(y_test_2024, prediction),
        "Precision": precision_score(y_test_2024, prediction, zero_division=0),
        "Recall": recall_score(y_test_2024, prediction, zero_division=0),
        "Macro-F1": f1_score(y_test_2024, prediction, average="macro"),
        "Average precision": average_precision_score(y_test_2024, scores),
        "True negatives": int(tn), "False alarms": int(fp),
        "Missed high impact": int(fn), "Detected high impact": int(tp)
    })
test_results = pd.DataFrame(test_rows)
print("2024 HELD-OUT RESULTS: all models trained on 2021; cutoffs fixed using development data")
display(test_results.round(4))
test_results.to_csv((RESULTS_DIR / "test_2024_metrics.csv"), index=False)
file_2024 = next(DATA_DIR.glob("StormEvents_details*d2024*.csv.gz"))
evaluation_plan["test_file"] = file_2024.name
evaluation_plan["test_file_sha256"] = hashlib.sha256(file_2024.read_bytes()).hexdigest()
Path((RESULTS_DIR / "evaluation_plan.json")).write_text(json.dumps(evaluation_plan, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
for name in locked_models:
    if name != "Dummy baseline":
        PrecisionRecallDisplay.from_predictions(y_test_2024, test_scores[name], name=name, ax=axes[0])
axes[0].axhline(y_test_2024.mean(), linestyle="--", color="gray", label="2024 prevalence")
axes[0].set_title("2024 held-out precision-recall comparison")
axes[0].legend(fontsize=8)
ConfusionMatrixDisplay.from_predictions(y_test_2024,
    test_predictions["Random forest (circular time)"], labels=[0, 1],
    display_labels=["Low impact", "High impact"], ax=axes[1], colorbar=False, values_format="d")
axes[1].set_title("Circular random forest: fixed cutoff 0.70")
fig.savefig((RESULTS_DIR / "test_2024_comparison.png"), dpi=180)
plt.show()

# Inspect errors without changing the model or cutoff.
test_errors = test_2024[["EVENT_ID", "EPISODE_ID", "EVENT_TYPE", "STATE", "HIGH_IMPACT"]].copy()
test_errors["PREDICTED"] = test_predictions["Random forest (circular time)"]
test_errors["MODEL_SCORE"] = test_scores["Random forest (circular time)"]
test_errors["FALSE_ALARM"] = test_errors["HIGH_IMPACT"].eq(0) & test_errors["PREDICTED"].eq(1)
test_errors["MISSED"] = test_errors["HIGH_IMPACT"].eq(1) & test_errors["PREDICTED"].eq(0)
test_error_summary = test_errors.groupby("EVENT_TYPE").agg(
    Records=("HIGH_IMPACT", "size"), Actual_high_impact=("HIGH_IMPACT", "sum"),
    False_alarms=("FALSE_ALARM", "sum"), Missed_high_impact=("MISSED", "sum"))
test_error_summary["Recall"] = (test_error_summary["Actual_high_impact"] - test_error_summary["Missed_high_impact"]) / test_error_summary["Actual_high_impact"].replace(0, np.nan)
print("Event types with the most missed high-impact events (selected model)")
display(test_error_summary.sort_values("Missed_high_impact", ascending=False).head(15).round(3))
test_error_summary.to_csv((RESULTS_DIR / "test_2024_errors_by_type.csv"))
test_errors.to_csv((RESULTS_DIR / "test_2024_predictions.csv"), index=False)
print("Test evaluation completed. Do not use these results to retune and claim another untouched evaluation.")
