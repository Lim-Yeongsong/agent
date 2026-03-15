"""
텍스트 임베딩 예제 - OpenAI Embeddings API 사용
"""

import os
import numpy as np
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"


def get_embedding(text: str) -> list[float]:
    """단일 텍스트의 임베딩 벡터를 반환합니다."""
    text = text.replace("\n", " ")
    response = client.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return response.data[0].embedding


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """여러 텍스트의 임베딩 벡터를 한 번에 반환합니다."""
    texts = [t.replace("\n", " ") for t in texts]
    response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [item.embedding for item in response.data]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """두 벡터 간의 코사인 유사도를 계산합니다 (0~1, 높을수록 유사)."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def find_most_similar(query: str, candidates: list[str]) -> tuple[str, float]:
    """쿼리 텍스트와 가장 유사한 후보 텍스트를 반환합니다."""
    all_texts = [query] + candidates
    embeddings = get_embeddings(all_texts)
    query_embedding = embeddings[0]
    candidate_embeddings = embeddings[1:]

    similarities = [
        cosine_similarity(query_embedding, emb) for emb in candidate_embeddings
    ]
    best_idx = int(np.argmax(similarities))
    return candidates[best_idx], similarities[best_idx]


if __name__ == "__main__":
    # 예제 1: 단일 텍스트 임베딩
    print("=== 예제 1: 단일 텍스트 임베딩 ===")
    text = "안녕하세요, 텍스트 임베딩 예제입니다."
    embedding = get_embedding(text)
    print(f"텍스트: {text}")
    print(f"임베딩 차원: {len(embedding)}")
    print(f"임베딩 앞 5개 값: {embedding[:5]}\n")

    # 예제 2: 유사도 비교
    print("=== 예제 2: 텍스트 유사도 비교 ===")
    pairs = [
        ("강아지가 공원에서 뛰어놀고 있다.", "개가 야외에서 놀고 있다."),
        ("강아지가 공원에서 뛰어놀고 있다.", "오늘 날씨가 매우 덥다."),
    ]
    for text_a, text_b in pairs:
        emb_a = get_embedding(text_a)
        emb_b = get_embedding(text_b)
        sim = cosine_similarity(emb_a, emb_b)
        print(f"  A: {text_a}")
        print(f"  B: {text_b}")
        print(f"  유사도: {sim:.4f}\n")

    # 예제 3: 가장 유사한 문장 찾기
    print("=== 예제 3: 가장 유사한 문장 찾기 ===")
    query = "파이썬으로 머신러닝을 배우고 싶다."
    candidates = [
        "자바스크립트는 웹 개발에 사용된다.",
        "Python은 AI와 데이터 과학에 널리 쓰인다.",
        "오늘 점심으로 비빔밥을 먹었다.",
        "딥러닝 프레임워크 PyTorch와 TensorFlow를 비교해보자.",
    ]
    best_match, score = find_most_similar(query, candidates)
    print(f"쿼리: {query}")
    print(f"가장 유사한 문장: {best_match}")
    print(f"유사도 점수: {score:.4f}")
