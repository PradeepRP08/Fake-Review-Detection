#!/usr/bin/env python3
# coding: utf-8

import os
import re
import warnings
import pandas as pd
from collections import Counter
import pickle
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings("ignore")

# ---- NLTK setup (first run will download) ----
for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(pkg)
    except LookupError:
        nltk.download(pkg)

STOPWORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# -------------------------
# Label normalization helper
# -------------------------
def normalize_label(lbl: str) -> str:
    if not isinstance(lbl, str):
        return "Original"
    s = lbl.strip().lower()
    fake_keywords = ["fake", "fraud", "spam", "bot", "scam", "cg", "false", "synthetic"]
    orig_keywords = ["original", "or", "real", "genuine", "authentic", "true"]
    sus_keywords = ["suspicious", "sus", "dubious", "uncertain", "likely fake"]
    for k in fake_keywords:
        if k in s:
            return "Fake"
    for k in sus_keywords:
        if k in s:
            return "Suspicious"
    for k in orig_keywords:
        if k in s:
            return "Original"
    # numeric conventions (common)
    if s in ("1", "true", "t", "y", "yes"):
        return "Fake"
    if s in ("0", "false", "f", "n", "no"):
        return "Original"
    # fallback: treat unknown as Original
    return "Original"

# -------------------------
# Text preprocessing / analyzer
# -------------------------
def clean_and_tokenize(text: str):
    text = str(text).strip().lower()
    # remove urls/emails
    text = re.sub(r"http\S+|www\.\S+|\S+@\S+\.\S+", " ", text)
    tokens = word_tokenize(text)
    # lemmatize & remove stopwords & keep alpha tokens
    tokens = [lemmatizer.lemmatize(tok) for tok in tokens if tok.isalpha() and tok not in STOPWORDS]
    return tokens

def analyzer_for_vectorizer(text: str):
    return clean_and_tokenize(text)

# -------------------------
# Rich fake reason generator (~20 checks)
# -------------------------
def fake_reason(review: str):
    review_raw = str(review)
    review_l = review_raw.lower()
    reasons = []

    # 1. exaggerated positive words
    positive_words = ["amazing","best","awesome","fantastic","perfect","excellent","great","superb","incredible","love","highly recommend"]
    if any(p in review_l for p in positive_words):
        reasons.append("Contains exaggerated/overly positive words (e.g. 'amazing', 'best').")

    # 2. excessive punctuation
    if review_raw.count("!") > 2:
        reasons.append("Excessive exclamation marks.")
    if review_raw.count("?") > 2:
        reasons.append("Excessive question marks.")

    # 3. promotional phrases
    promo = ["buy now","limited time","discount","sale","offer","best price","click here"]
    if any(p in review_l for p in promo):
        reasons.append("Promotional / marketing-like tone (contains 'buy', 'discount', etc.).")

    # 4. very short
    words = [w for w in re.findall(r"\w+", review_l)]
    if len(words) < 5:
        reasons.append("Very short review — lacks detail.")

    # 5. repetitive words (word repeated > 3)
    counts = Counter(words)
    repeated = [w for w,c in counts.items() if c > 3]
    if repeated:
        reasons.append(f"Repetitive words detected: {', '.join(repeated)}.")

    # 6. many short sentences
    sentences = [s.strip() for s in re.split(r"[.!?]+", review_raw) if s.strip()]
    short_sentences = [s for s in sentences if len(re.findall(r"\w+", s)) < 3]
    if sentences and len(short_sentences)/len(sentences) > 0.5:
        reasons.append("Multiple very short sentences (robot-like or templated).")

    # 7. all-caps tokens
    all_caps = [tok for tok in re.findall(r"\b[A-Z]{2,}\b", review_raw)]
    if all_caps:
        reasons.append(f"Uses ALL-CAPS words: {', '.join(all_caps)} (shouting/emphasis).")

    # 8. unnatural punctuation sequences
    if re.search(r"[!?.]{4,}", review_raw):
        reasons.append("Unnatural punctuation sequences (e.g., '!!!').")

    # 9. contains URL or email
    if re.search(r"http\S+|www\.\S+|\S+@\S+\.\S+", review_raw):
        reasons.append("Contains URL or email — often promotional/spammy.")

    # 10. many numeric-only tokens
    nums = [tok for tok in re.findall(r"\b\d+\b", review_raw)]
    if len(nums) > 2:
        reasons.append("Contains many numeric tokens — could be templated data.")

    # 11. adjective-heavy ratio heuristic
    adj_like = sum(1 for w in words if any(w.endswith(s) for s in ("ly","ive","ous","al","ic","ful","less")))
    if len(words) >= 5 and adj_like/len(words) > 0.4:
        reasons.append("High proportion of adjective-like words — may be promotional.")

    # 12. superlatives
    superlatives = ["best","greatest","ultimate","unbeatable"]
    if any(s in review_l for s in superlatives):
        reasons.append("Contains superlatives (e.g., 'best').")

    # 13. repeated punctuation tokens
    if re.search(r"(!{2,}|\.{2,}|-{2,})", review_raw):
        reasons.append("Repetitive punctuation patterns (e.g., '!!', '...').")

    # 14. explicit rating mentions like '5 stars'
    if re.search(r"\b[1-5]\s*stars?\b", review_l):
        reasons.append("Mentions rating explicitly (e.g., '5 stars'), common in fake reviews.")

    # 15. many short comma fragments
    if "," in review_raw:
        parts = [p for p in review_raw.split(",") if re.search(r"\w+", p)]
        short_parts = [p for p in parts if len(re.findall(r"\w+", p)) < 3]
        if parts and len(short_parts)/len(parts) > 0.5:
            reasons.append("Many comma-separated very short fragments — templated style.")

    # 16. emojis or non-ascii chars
    if re.search(r"[^\x00-\x7F]", review_raw) or re.search(r"[:;][\)\(D]", review_raw):
        reasons.append("Contains emojis or non-ASCII characters often used in spammy posts.")

    # 17. call-to-action phrases
    cta = ["order now","shop now","click here","limited offer","subscribe"]
    if any(c in review_l for c in cta):
        reasons.append("Contains call-to-action phrases ('order now', 'click here').")

    # 18. generic phrases like 'works fine'
    if re.search(r"(works (fine|well)|does the job|does its job)", review_l):
        reasons.append("Generic phrasing like 'works fine' — may lack genuine detail.")

    # 19. suspicious spacing around punctuation
    if re.search(r"\s[!?.,;:]\s", review_raw):
        reasons.append("Odd punctuation spacing detected — often copy-paste or generated text.")

    # 20. repeated short n-gram sequences
    trigrams = [" ".join(words[i:i+3]) for i in range(max(0,len(words)-2))]
    trig_counts = Counter(trigrams)
    common_trigs = [t for t,c in trig_counts.items() if c > 1]
    if common_trigs:
        reasons.append(f"Repeated short phrases detected (e.g., '{common_trigs[0]}').")

    if not reasons:
        reasons.append("No strong heuristics matched, but model indicates possible suspicious pattern.")

    return reasons[:20]

# -------------------------
# Plot helpers
# -------------------------
def plot_accuracy_bar(results: dict, output_path: str = "model_accuracies.png") -> None:
    names = list(results.keys())
    scores = [results[n]["accuracy"] for n in names]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, scores, color=["#4c78a8", "#f58518", "#54a24b", "#e45756"])
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Fake Review Detection - Model Accuracies")
    plt.grid(axis="y", linestyle=":", alpha=0.4)
    for b, s in zip(bars, scores):
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{s:.2f}", ha="center")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved accuracy bar chart to: {output_path}")


def plot_confusion(best_name: str, y_true, y_pred, output_path: str = "confusion_matrix.png") -> None:
    cm = confusion_matrix(y_true, y_pred, labels=["Original", "Fake"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=["Original", "Fake"], 
                yticklabels=["Original", "Fake"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved confusion matrix to: {output_path}")

def plot_feature_importance(results: dict, output_path: str = "feature_importance.png") -> None:
    """Plot feature importance for tree-based models"""
    tree_models = ["RandomForest", "DecisionTree"]
    
    # Count how many models we can actually plot
    plottable_models = []
    for model_name in tree_models:
        if model_name in results:
            try:
                pipeline = results[model_name]["pipeline"]
                classifier = pipeline.named_steps['clf']
                
                # Handle CalibratedClassifierCV
                if hasattr(classifier, 'base_estimator'):
                    base_classifier = classifier.base_estimator
                else:
                    base_classifier = classifier
                
                if hasattr(base_classifier, 'feature_importances_'):
                    plottable_models.append(model_name)
            except:
                pass
    
    if not plottable_models:
        print("No models with feature importances found. Creating alternative plot...")
        # Create a simple text-based plot showing model accuracies instead
        plt.figure(figsize=(10, 6))
        model_names = list(results.keys())
        accuracies = [results[name]["accuracy"] for name in model_names]
        
        bars = plt.bar(model_names, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        plt.title('Model Accuracies (Feature Importance Not Available)')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved alternative plot to: {output_path}")
        return
    
    # Create subplots based on available models
    n_models = len(plottable_models)
    fig, axes = plt.subplots(1, n_models, figsize=(8*n_models, 6))
    if n_models == 1:
        axes = [axes]
    
    for idx, model_name in enumerate(plottable_models):
        try:
            pipeline = results[model_name]["pipeline"]
            classifier = pipeline.named_steps['clf']
            
            # Handle CalibratedClassifierCV
            if hasattr(classifier, 'base_estimator'):
                base_classifier = classifier.base_estimator
            else:
                base_classifier = classifier
            
            # Get feature names and importances
            vectorizer = pipeline.named_steps['bow']
            feature_names = vectorizer.get_feature_names_out()
            importances = base_classifier.feature_importances_
            
            # Get top 15 features (reduced for better readability)
            top_indices = np.argsort(importances)[-15:]
            top_features = [feature_names[i] for i in top_indices]
            top_importances = importances[top_indices]
            
            # Create horizontal bar plot
            y_pos = np.arange(len(top_features))
            bars = axes[idx].barh(y_pos, top_importances, alpha=0.7, color='skyblue')
            axes[idx].set_yticks(y_pos)
            axes[idx].set_yticklabels(top_features, fontsize=9)
            axes[idx].set_xlabel('Feature Importance')
            axes[idx].set_title(f'Top 15 Features - {model_name}')
            axes[idx].grid(axis='x', alpha=0.3)
            axes[idx].invert_yaxis()
            
            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, top_importances)):
                axes[idx].text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                             f'{val:.3f}', va='center', fontsize=8)
                
        except Exception as e:
            print(f"Error plotting feature importance for {model_name}: {e}")
            axes[idx].text(0.5, 0.5, f'Error plotting\n{model_name}\n{str(e)[:50]}...', 
                         ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].set_title(f'{model_name} - Error')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved feature importance plot to: {output_path}")

def plot_roc_curves(results: dict, X_test, y_test, output_path: str = "roc_curves.png") -> None:
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 8))
    
    # Convert labels to binary for ROC calculation
    y_test_binary = (y_test == "Fake").astype(int)
    
    for name, info in results.items():
        pipeline = info["pipeline"]
        try:
            # Get probability of positive class (Fake)
            y_proba = pipeline.predict_proba(X_test)
            if "Fake" in pipeline.classes_:
                fake_idx = list(pipeline.classes_).index("Fake")
                y_scores = y_proba[:, fake_idx]
            else:
                # If Fake is not in classes, use the second class
                y_scores = y_proba[:, 1]
            
            fpr, tpr, _ = roc_curve(y_test_binary, y_scores)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, linewidth=2, 
                    label=f'{name} (AUC = {roc_auc:.3f})')
        except Exception as e:
            print(f"Could not plot ROC for {name}: {e}")
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Model Comparison')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved ROC curves to: {output_path}")

def save_models(results: dict, output_dir: str = "saved_models") -> None:
    """Save all trained models as pickle files"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for name, info in results.items():
        model_path = os.path.join(output_dir, f"{name.lower()}_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(info["pipeline"], f)
        print(f"Saved {name} model to: {model_path}")
    
    # Save model metadata
    metadata = {
        "model_accuracies": {name: info["accuracy"] for name, info in results.items()},
        "best_model": max(results, key=lambda k: results[k]["accuracy"]),
        "feature_columns": ["text_"],
        "label_columns": ["label"]
    }
    
    metadata_path = os.path.join(output_dir, "model_metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"Saved model metadata to: {metadata_path}")

# -------------------------
# Train & calibrate models
# -------------------------
def train_models(X_train, X_test, y_train, y_test):
    # base estimators (with class balancing to reduce bias)
    base_estimators = {
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "DecisionTree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    }

    results = {}
    for name, base in base_estimators.items():
        print(f"\n===== Training {name} (with calibration) =====")
        # calibrate probabilities with 3-fold CV for better probability estimates
        calibrated = CalibratedClassifierCV(base, cv=3, method="sigmoid")
        pipe = Pipeline([
            ("bow", CountVectorizer(analyzer=analyzer_for_vectorizer, ngram_range=(1,2), min_df=3, max_features=20000)),
            ("tfidf", TfidfTransformer()),
            ("clf", calibrated)
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"{name} Accuracy on test set: {acc:.4f}")
        print(classification_report(y_test, preds, zero_division=0))
        results[name] = {"pipeline": pipe, "accuracy": acc, "test_pred": preds}
    return results

# -------------------------
# Decision logic for interactive predictions
# -------------------------
def decide_label(input_results: dict, review_text: str) -> tuple:
    # Thresholds to reduce false 'Fake' on genuine reviews
    FAKE_PROB_STRONG = 0.80
    FAKE_MIN_MODELS = 2  # at least two models must be confident

    # majority vote
    votes = Counter(r["prediction"] for r in input_results.values())
    top_label, top_votes = votes.most_common(1)[0]

    # aggregate confidences for Fake
    fake_confidences = [r["confidence"] for r in input_results.values() if r["prediction"].lower()=="fake"]
    max_conf = max((r["confidence"] for r in input_results.values()), default=0.0)

    # if strong consensus and high confidence for Fake, require reasons too
    if top_label.lower()=="fake" and len(fake_confidences) >= FAKE_MIN_MODELS and max(fake_confidences) >= FAKE_PROB_STRONG:
        reasons = fake_reason(review_text)
        if reasons:
            return ("Fake", {"reasons": reasons, "basis": "high_confidence_consensus"})

    # Suspicious if: low max confidence OR disagreement among models
    if max_conf < 0.70 or len(votes) > 1:
        return ("Suspicious", {"basis": "low_confidence_or_disagreement"})

    # Otherwise trust the majority label
    return (top_label, {"basis": "majority_vote"})

# -------------------------
# Main program
# -------------------------
def main(csv_path="fake reviews dataset.csv", text_col="text_", label_col="label"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise KeyError(f"CSV must contain columns '{text_col}' and '{label_col}'")
    df = df.dropna(subset=[text_col, label_col]).copy()
    df[text_col] = df[text_col].astype(str).map(lambda s: s.strip())
    df[label_col] = df[label_col].astype(str).map(normalize_label)

    print(f"\nDataset loaded with {len(df)} records (labels normalized to 'Fake'/'Original'/'Suspicious').")

    # For training, collapse 'Suspicious' into nearest class (Original) to reduce noise
    df_train = df.copy()
    df_train[label_col] = df_train[label_col].replace({"Suspicious": "Original"})

    X_train, X_test, y_train, y_test = train_test_split(
        df_train[text_col], df_train[label_col], test_size=0.30, random_state=42, stratify=df_train[label_col]
    )

    results = train_models(X_train, X_test, y_train, y_test)

    # Overall best model on test set
    best_model_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model_acc = results[best_model_name]["accuracy"]
    best_model = results[best_model_name]["pipeline"]
    best_pred = results[best_model_name]["test_pred"]

    print("\n===== Overall Model Accuracy Summary =====")
    for name, info in results.items():
        print(f"{name}: {info['accuracy']:.4f}")
    print(f"\n🏆 Best Model Overall: {best_model_name} (Accuracy: {best_model_acc:.4f})\n")

    # Save models as pickle files
    try:
        save_models(results)
    except Exception as e:
        print(f"Model saving failed: {e}")

    # Create all 4 plots
    try:
        print("\n===== Creating Visualizations =====")
        plot_accuracy_bar(results, "plot1_model_accuracies.png")
        plot_confusion(best_model_name, y_test, best_pred, "plot2_confusion_matrix.png")
        plot_feature_importance(results, "plot3_feature_importance.png")
        plot_roc_curves(results, X_test, y_test, "plot4_roc_curves.png")
        print("All plots created successfully!")
    except Exception as e:
        print(f"Plotting failed: {e}")

    # Interaction loop
    print("Enter reviews to predict. Type 'exit' or 'quit' to stop.\n")
    while True:
        review = input("Enter a review: ").strip()
        if review.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        if not review:
            print("⚠️ Please enter a review.\n")
            continue

        print("\n===== Prediction Results for this review =====")
        input_results = {}
        for name, info in results.items():
            pipe = info["pipeline"]
            pred_label = pipe.predict([review])[0]
            try:
                proba = pipe.predict_proba([review])[0]
                # probability of predicted class
                label_index = list(pipe.classes_).index(pred_label)
                confidence = float(proba[label_index])
            except Exception:
                confidence = 0.5
            input_results[name] = {"prediction": pred_label, "confidence": confidence}
            print(f"{name}: Predicted='{pred_label}', Confidence={confidence:.2f}")

        final_label, info = decide_label(input_results, review)
        if final_label.lower() == "fake":
            print("\n⚠️ Final Prediction: FAKE review (likely spam/templated/machine-generated)")
            for r in info.get("reasons", []):
                print(f" - {r}")
        elif final_label.lower() == "suspicious":
            print("\n❓ Final Prediction: SUSPICIOUS review (uncertain/low-confidence)")
        else:
            print("\n✅ Final Prediction: ORIGINAL (likely genuine human-written review)")

        max_conf = max(r["confidence"] for r in input_results.values())
        print(f"\n🏆 Best model confidence for this review: {max_conf:.2f}")
        print("------------------------------------------------\n")

if __name__ == "__main__":
    main()
