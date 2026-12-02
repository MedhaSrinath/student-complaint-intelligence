
import joblib
import pandas as pd
import re
from functools import lru_cache

from complaint_database import create_database, save_complaint
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from duplicate_detection import (
    find_recurring_complaint_groups as group_submitted_complaints,
    find_similar_submitted_complaints as match_submitted_complaints,
)
from duration_extraction import extract_duration_mentions
from department_routing import rank_department_predictions
from emotion_detection import detect_emotion


@lru_cache(maxsize=1)
def _load_department_model():
    return joblib.load("models/department_model.pkl")


@lru_cache(maxsize=1)
def _load_urgency_model():
    return joblib.load("models/urgency_model.pkl")


@lru_cache(maxsize=1)
def get_spacy_resources():
    try:
        import spacy

        return spacy, spacy.load("en_core_web_sm")
    except Exception:
        return None, None


@lru_cache(maxsize=1)
def _load_sentiment_model():
    from transformers import pipeline

    return pipeline(
        "text-classification",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    )


@lru_cache(maxsize=1)
def _load_similarity_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
    )


@lru_cache(maxsize=1)
def _load_reference_data():
    reference_df = pd.read_csv("dataset/complaints.csv")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=15000
    )
    vectors = vectorizer.fit_transform(reference_df["text"])

    return reference_df, vectorizer, vectors


@lru_cache(maxsize=1)
def _load_reference_embeddings():
    reference_df, _, _ = _load_reference_data()
    embeddings = _load_similarity_model().encode(
        reference_df["text"].tolist(),
        convert_to_tensor=True
    )
    return embeddings


critical_keywords = [
    "fire", "smoke", "gas leak", "electrical sparks",
    "exposed wire", "live wire", "electric shock",
    "flooding electrical room", "ceiling collapse",
    "structural collapse", "medical emergency"
]

time_sensitive_keywords = [
    "urgent", "immediately", "right now", "today",
    "deadline", "exam closes", "in progress",
    "time sensitive", "emergency"
]


def has_keyword(text, keywords):
    return any(re.search(rf"\b{re.escape(k)}\b", text, re.IGNORECASE) for k in keywords)

campus_locations = [
    "Block A", "Block B", "Block C", "Block D",
    "Block E", "Library", "Main Gate", "Admin Block",
    "Academic Block", "Hostel", "Auditorium",
    "Cafeteria", "Parking Area", "Computer Lab",
    "Science Lab", "Sports Ground"
]

DEPARTMENT_REVIEW_CUTOFF = 50


def classify_department(text):

    department_model = _load_department_model()
    probabilities = department_model.predict_proba([text])[0]
    classes = department_model.classes_

    predictions = [
        {
            "department": classes[i],
            "confidence": round(float(probabilities[i]) * 100, 2)
        }
        for i in probabilities.argsort()[::-1]
    ]

    return rank_department_predictions(text, predictions)


def analyze_urgency(text):

    urgency_model = _load_urgency_model()
    probabilities = urgency_model.predict_proba([text])[0]
    classes = urgency_model.classes_

    index = probabilities.argmax()

    return {
        "urgency": classes[index],
        "confidence": round(probabilities[index] * 100, 2),
        "probabilities": {
            classes[i]: round(probabilities[i] * 100, 2)
            for i in range(len(classes))
        }
    }


def analyze_sentiment(text):

    result = _load_sentiment_model()(text[:512])[0]

    labels = {
        "positive": "Positive",
        "negative": "Negative",
        "neutral": "Neutral"
    }

    return {
        "sentiment": labels.get(
            result["label"].lower(),
            result["label"]
        ),
        "confidence": round(result["score"] * 100, 2)
    }


def find_similar_complaints(text, top_n=5):

    from sentence_transformers import util

    reference_df, _, _ = _load_reference_data()
    query_embedding = _load_similarity_model().encode(
        text,
        convert_to_tensor=True
    )

    semantic_scores = util.cos_sim(
        query_embedding,
        _load_reference_embeddings()
    )[0]

    indices = semantic_scores.argsort(descending=True)[:top_n]

    results = []

    for index in indices:

        i = index.item()

        results.append({
            "complaint": reference_df.iloc[i]["text"],
            "department": reference_df.iloc[i]["department"],
            "urgency": reference_df.iloc[i]["urgency"],
            "similarity": round(
                semantic_scores[i].item() * 100, 2
            )
        })

    return results


def find_tfidf_similarity(text, top_n=5):

    reference_df, vectorizer, complaint_vectors = _load_reference_data()
    query_vector = vectorizer.transform([text])

    scores = cosine_similarity(
        query_vector,
        complaint_vectors
    )[0]

    indices = scores.argsort()[::-1][:top_n]

    return [
        {
            "complaint": reference_df.iloc[i]["text"],
            "department": reference_df.iloc[i]["department"],
            "urgency": reference_df.iloc[i]["urgency"],
            "similarity": round(scores[i] * 100, 2)
        }
        for i in indices
    ]


def find_similar_submitted_complaints(text, complaints, top_n=3, min_similarity=20.0):
    _, vectorizer, _ = _load_reference_data()
    return match_submitted_complaints(
        text,
        complaints,
        vectorizer,
        top_n=top_n,
        min_similarity=min_similarity
    )


def find_recurring_submitted_complaint_groups(complaints):
    _, vectorizer, _ = _load_reference_data()
    return group_submitted_complaints(
        complaints,
        vectorizer,
    )


def extract_keywords(text):

    _, nlp = get_spacy_resources()
    if nlp is not None:
        try:
            doc = nlp(text)
            keywords = []
            for token in doc:
                if (
                    token.pos_ in ["NOUN", "PROPN"]
                    and not token.is_stop
                    and len(token.text) > 2
                ):
                    keywords.append(token.lemma_.lower())
            if keywords:
                return list(dict.fromkeys(keywords))
        except Exception:
            pass

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    custom_stops = set(ENGLISH_STOP_WORDS).union({
        "please", "kindly", "request", "issue", "problem", "complaint"
    })
    keywords = [w for w in words if w not in custom_stops]
    return list(dict.fromkeys(keywords))[:10]


def extract_entities(text):

    spacy_module, nlp = get_spacy_resources()
    entities = []

    if nlp is not None:
        try:
            doc = nlp(text)
            for ent in doc.ents:
                entities.append({
                    "entity": ent.text,
                    "type": ent.label_,
                    "description": spacy_module.explain(ent.label_) if hasattr(spacy_module, "explain") else ent.label_
                })
        except Exception:
            pass

    for location in campus_locations:

        pattern = r"\b" + re.escape(location) + r"\b"

        for match in re.finditer(pattern, text, re.IGNORECASE):

            entities.append({
                "entity": match.group(),
                "type": "CAMPUS_LOCATION",
                "description": "Recognised campus location"
            })

    entities.extend(extract_duration_mentions(text))

    unique_entities = []
    seen = set()

    for entity in entities:

        key = (entity["entity"].lower(), entity["type"])

        if key not in seen:
            unique_entities.append(entity)
            seen.add(key)

    return unique_entities


def calculate_priority(text, urgency_result):

    probabilities = urgency_result["probabilities"]

    base_scores = {
        "Low": 10,
        "Medium": 35,
        "High": 65
    }

    score = sum(
        probabilities[label] * base_scores[label] / 100
        for label in base_scores
    )

    critical = has_keyword(text, critical_keywords)

    time_sensitive = has_keyword(text, time_sensitive_keywords)

    if time_sensitive:
        score += 10

    score = min(round(score, 2), 100)

    if critical:
        priority = "Critical"
    elif score >= 50:
        priority = "High"
    elif score >= 25:
        priority = "Medium"
    else:
        priority = "Low"

    return {
        "score": score,
        "priority": priority,
        "critical_indicator": critical,
        "time_sensitive": time_sensitive,
        "needs_human_review": (
            priority in ["Critical", "High"]
            or urgency_result["confidence"] < 55
        )
    }


def route_department_for_manual_review(departments, sentiment):
    review_reasons = []
    suggested_department = departments[0] if departments else None

    if str(sentiment.get("sentiment", "")).casefold() == "positive":
        review_reasons.append(
            "Positive sentiment was detected; manual review is required."
        )

    if suggested_department is None:
        review_reasons.append(
            "No department prediction was available; manual review is required."
        )
    else:
        confidence = suggested_department.get("confidence")
        has_rule_based_route = bool(suggested_department.get("routing_reason"))
        if confidence is None or (
            float(confidence) < DEPARTMENT_REVIEW_CUTOFF
            and not has_rule_based_route
        ):
            review_reasons.append(
                f"Top department confidence is below "
                f"{DEPARTMENT_REVIEW_CUTOFF}%; manual review is required."
            )

    if not review_reasons:
        return departments, None

    other_prediction = {
        "department": "Others",
        "confidence": None,
        "routing_reason": " ".join(review_reasons),
    }
    if suggested_department is not None:
        other_prediction["suggested_department"] = suggested_department["department"]
        other_prediction["suggested_confidence"] = suggested_department.get(
            "confidence"
        )

    return [other_prediction], other_prediction["routing_reason"]


def process_complaint(text, progress_callback=None):

    if progress_callback:
        progress_callback("Finding the right team and urgency")
    departments = classify_department(text)
    urgency = analyze_urgency(text)

    if progress_callback:
        progress_callback("Checking tone and emotion")
    sentiment = analyze_sentiment(text)
    emotion = detect_emotion(text)
    departments, department_review_reason = route_department_for_manual_review(
        departments,
        sentiment,
    )

    if progress_callback:
        progress_callback("Assessing priority")
    priority = calculate_priority(text, urgency)
    if department_review_reason:
        priority["needs_human_review"] = True

    if progress_callback:
        progress_callback("Finding keywords, locations, and durations")
    keywords = extract_keywords(text)
    entities = extract_entities(text)

    if progress_callback:
        progress_callback("Comparing with similar reports")
    semantic_matches = find_similar_complaints(text)
    tfidf_matches = find_tfidf_similarity(text)

    return {
        "department_predictions": departments,
        "department_review_reason": department_review_reason,
        "urgency": urgency,
        "sentiment": sentiment,
        "emotion": emotion,
        "priority": priority,
        "keywords": keywords,
        "entities": entities,
        "semantic_similar_complaints": semantic_matches,
        "tfidf_similar_complaints": tfidf_matches
    }


if __name__ == "__main__":

    complaint = (
        "The university shuttle is consistently arriving 30 minutes "
        "late, causing students to miss their first lecture."
    )

    result = process_complaint(complaint)

    create_database()
    complaint_id = save_complaint(complaint, result)

    print(f"\nComplaint saved successfully! ID: {complaint_id}")

    print("\n========== CAMPUSPULSE NLP PIPELINE ==========\n")

    for section, values in result.items():

        print(f"\n{section.upper()}")

        if isinstance(values, list):

            for item in values:
                print(item)

        else:
            print(values)

    