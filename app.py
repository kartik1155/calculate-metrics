# # This is a sample Python script.
#
# # Press ⌃R to execute it or replace it with your code.
# # Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.
#
#
# def print_hi(name):
#     # Use a breakpoint in the code line below to debug your script.
#     print(f'Hi, {name}')  # Press ⌘F8 to toggle the breakpoint.
#
#
# # Press the green button in the gutter to run the script.
# if __name__ == '__main__':
#     print_hi('PyCharm')
#
# # See PyCharm help at https://www.jetbrains.com/help/pycharm/
from fastapi import FastAPI
from pydantic import BaseModel
import re
from collections import Counter
from math import sqrt


app = FastAPI()


# ==================================================
# ROOT ENDPOINT
# ==================================================

@app.get("/")
def home():
    return {
        "message": "Video Metrics API Running"
    }


# ==================================================
# REQUEST BODY MODEL
# ==================================================

class VideoMetricsRequest(BaseModel):
    user_idea: str
    ai_idea: str
    final_prompt: str


# ==================================================
# TEXT CLEANER
# ==================================================

def clean_text(text):
    return re.findall(r'\w+', text.lower())


# ==================================================
# COSINE SIMILARITY
# ==================================================

def cosine_similarity_score(text1, text2):

    words1 = clean_text(text1)
    words2 = clean_text(text2)

    freq1 = Counter(words1)
    freq2 = Counter(words2)

    all_words = set(freq1.keys()).union(set(freq2.keys()))

    vec1 = [freq1[word] for word in all_words]
    vec2 = [freq2[word] for word in all_words]

    dot_product = sum(a * b for a, b in zip(vec1, vec2))

    magnitude1 = sqrt(sum(a * a for a in vec1))
    magnitude2 = sqrt(sum(b * b for b in vec2))

    if magnitude1 == 0 or magnitude2 == 0:
        return 0

    return dot_product / magnitude1 / magnitude2


# ==================================================
# SIMPLE BLEU SCORE
# ==================================================

def bleu_score(reference, candidate):

    ref_words = clean_text(reference)
    cand_words = clean_text(candidate)

    if len(cand_words) == 0:
        return 0

    overlap = sum(
        1 for word in cand_words
        if word in ref_words
    )

    return overlap / len(cand_words)


# ==================================================
# EXPANSION RATIO
# ==================================================

def expansion_ratio(input_text, final_text):

    input_count = len(clean_text(input_text))
    final_count = len(clean_text(final_text))

    if input_count == 0:
        return 0

    return final_count / input_count


# ==================================================
# LEXICAL DIVERSITY
# ==================================================

def lexical_diversity(text):

    words = clean_text(text)

    if len(words) == 0:
        return 0

    return len(set(words)) / len(words)


# ==================================================
# KEYWORD RETENTION
# ==================================================

def keyword_retention(input_text, final_text):

    keywords = clean_text(input_text)

    if len(keywords) == 0:
        return 0

    matches = sum(
        1 for word in keywords
        if word in final_text.lower()
    )

    return matches / len(keywords)


# ==================================================
# POST API ENDPOINT
# ==================================================

@app.post("/calculate-metrics")
def calculate_metrics(data: VideoMetricsRequest):

    user_idea = data.user_idea
    ai_idea = data.ai_idea
    final_prompt = data.final_prompt

    cosine_score = cosine_similarity_score(
        user_idea,
        ai_idea
    )

    bleu = bleu_score(
        ai_idea,
        final_prompt
    )

    expansion = expansion_ratio(
        user_idea,
        final_prompt
    )

    diversity = lexical_diversity(
        final_prompt
    )

    retention = keyword_retention(
        user_idea,
        final_prompt
    )

    final_score = (
        (cosine_score * 0.30) +
        (bleu * 0.25) +
        (retention * 0.20) +
        (diversity * 0.15) +
        (min(expansion / 20, 1) * 0.10)
    )

    return {

        "user_idea": user_idea,
        "ai_idea": ai_idea,
        "final_prompt": final_prompt,

        "cosine_similarity": round(cosine_score, 4),
        "bleu_score": round(bleu, 4),
        "expansion_ratio": round(expansion, 2),
        "lexical_diversity": round(diversity, 4),
        "keyword_retention": round(retention, 4),

        "final_quality_score": round(final_score, 4)
    }