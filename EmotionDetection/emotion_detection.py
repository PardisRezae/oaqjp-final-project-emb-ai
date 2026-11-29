"""Call the Skills Network Watson emotion model."""

import json

import requests

URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
HEADERS = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")


def emotion_detector(text_to_analyze):
    """Return the five emotion scores and the dominant emotion."""
    payload = {"raw_document": {"text": text_to_analyze}}
    response = requests.post(URL, headers=HEADERS, json=payload, timeout=20)
    response.raise_for_status()

    prediction = json.loads(response.text)["emotionPredictions"][0]["emotion"]
    scores = {name: prediction[name] for name in EMOTIONS}
    return {**scores, "dominant_emotion": max(scores, key=scores.get)}