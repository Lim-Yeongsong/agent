"""
텍스트+이미지 임베딩 파이프라인
- CSV(row per turn) 로드 → sample_id 기준 그룹화
- 이미지 포함 턴: GPT-4o로 이미지 캡셔닝 후 텍스트와 결합
- 턴별 / 샘플별 임베딩 생성 및 저장
"""

import os
import base64
import json
import pandas as pd
import numpy as np
from pathlib import Path
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"
VISION_MODEL = "gpt-4o-mini"


# ─── 이미지 처리 ───────────────────────────────────────────────

def encode_image(image_path: str) -> str:
    """이미지를 base64로 인코딩합니다."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def caption_image(image_path: str) -> str:
    """GPT-4o-mini로 이미지를 한국어로 설명합니다."""
    ext = Path(image_path).suffix.lower()
    media_type_map = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".gif": "gif", ".webp": "webp"}
    media_type = f"image/{media_type_map.get(ext, 'jpeg')}"

    image_data = encode_image(image_path)
    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{image_data}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            "이 이미지를 한국어로 상세히 설명해 주세요. "
                            "이미지에 있는 주요 객체, 장면의 맥락, 색상, 분위기를 포함하세요. "
                            "3~5문장으로 작성하세요."
                        ),
                    },
                ],
            }
        ],
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


# ─── 데이터 로드 ────────────────────────────────────────────────

def load_data(csv_path: str) -> dict[str, list[dict]]:
    """
    CSV를 로드하여 sample_id별 대화 턴 목록으로 반환합니다.

    CSV 필수 컬럼: sample_id, role, content
    선택 컬럼: image_path (이미지 있는 턴만 존재)

    반환: {sample_id: [{"role": ..., "content": ..., "image_path": ...}, ...]}
    """
    df = pd.read_csv(csv_path)
    required = {"sample_id", "role", "content"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV에 필수 컬럼이 없습니다: {missing}")

    if "image_path" not in df.columns:
        df["image_path"] = None

    samples: dict[str, list[dict]] = {}
    for sample_id, group in df.groupby("sample_id", sort=False):
        turns = group[["role", "content", "image_path"]].to_dict("records")
        samples[str(sample_id)] = turns

    print(f"로드 완료: {len(samples)}개 샘플, 총 {len(df)}개 턴")
    return samples


# ─── 턴 텍스트 구성 ─────────────────────────────────────────────

def build_turn_text(turn: dict, image_cache: dict) -> str:
    """
    하나의 턴을 임베딩용 텍스트로 변환합니다.
    이미지가 있으면 캡셔닝 결과를 앞에 붙입니다.
    """
    parts = []

    image_path = turn.get("image_path")
    if image_path and pd.notna(image_path) and Path(image_path).exists():
        if image_path not in image_cache:
            print(f"  이미지 캡셔닝: {image_path}")
            image_cache[image_path] = caption_image(image_path)
        parts.append(f"[이미지 설명] {image_cache[image_path]}")

    role_label = "사용자" if turn["role"].lower() in ("user", "human") else "AI"
    parts.append(f"[{role_label}] {turn['content']}")

    return "\n".join(parts)


# ─── 임베딩 생성 ────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """여러 텍스트를 배치로 임베딩합니다 (최대 2048개씩)."""
    all_embeddings = []
    batch_size = 100  # OpenAI 배치 권장 크기
    for i in range(0, len(texts), batch_size):
        batch = [t.replace("\n", " ") for t in texts[i : i + batch_size]]
        response = client.embeddings.create(input=batch, model=EMBEDDING_MODEL)
        all_embeddings.extend([item.embedding for item in response.data])
    return all_embeddings


def aggregate_turn_embeddings(turn_embeddings: list[list[float]]) -> list[float]:
    """턴별 임베딩을 평균 풀링하여 샘플 수준 임베딩을 생성합니다."""
    arr = np.array(turn_embeddings)
    mean_vec = arr.mean(axis=0)
    # L2 정규화
    norm = np.linalg.norm(mean_vec)
    return (mean_vec / norm).tolist() if norm > 0 else mean_vec.tolist()


# ─── 메인 파이프라인 ────────────────────────────────────────────

def run_pipeline(csv_path: str, output_path: str = "embeddings.json") -> dict:
    """
    전체 파이프라인 실행.

    반환 구조:
    {
      "sample_id": {
        "turns": [
          {"role": ..., "content": ..., "image_path": ...,
           "turn_text": ..., "embedding": [...]}
        ],
        "sample_embedding": [...],   # 모든 턴의 평균 임베딩
      }
    }
    """
    samples = load_data(csv_path)
    image_cache: dict[str, str] = {}
    results: dict[str, dict] = {}

    # 1. 각 턴의 텍스트 구성 (이미지 캡셔닝 포함)
    print("\n[1/3] 턴 텍스트 구성 중...")
    for sample_id, turns in samples.items():
        results[sample_id] = {"turns": []}
        for turn in turns:
            turn_text = build_turn_text(turn, image_cache)
            results[sample_id]["turns"].append(
                {
                    "role": turn["role"],
                    "content": turn["content"],
                    "image_path": turn.get("image_path"),
                    "turn_text": turn_text,
                    "embedding": None,
                }
            )

    # 2. 모든 턴을 배치로 임베딩
    print("\n[2/3] 임베딩 생성 중...")
    all_turn_texts: list[str] = []
    turn_index: list[tuple[str, int]] = []  # (sample_id, turn_idx)

    for sample_id, data in results.items():
        for i, turn in enumerate(data["turns"]):
            all_turn_texts.append(turn["turn_text"])
            turn_index.append((sample_id, i))

    embeddings = embed_texts(all_turn_texts)

    for (sample_id, turn_idx), embedding in zip(turn_index, embeddings):
        results[sample_id]["turns"][turn_idx]["embedding"] = embedding

    # 3. 샘플 수준 임베딩 (모든 턴 평균)
    print("\n[3/3] 샘플 수준 임베딩 집계 중...")
    for sample_id, data in results.items():
        turn_embeddings = [t["embedding"] for t in data["turns"]]
        data["sample_embedding"] = aggregate_turn_embeddings(turn_embeddings)

    # 저장
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n완료! 결과 저장: {output_path}")

    return results


if __name__ == "__main__":
    import sys

    csv_file = sys.argv[1] if len(sys.argv) > 1 else "data.csv"
    if not Path(csv_file).exists():
        print(f"CSV 파일을 찾을 수 없습니다: {csv_file}")
        print("사용법: python embedding_pipeline.py <csv_path> [output_path]")
        sys.exit(1)

    output_file = sys.argv[2] if len(sys.argv) > 2 else "embeddings.json"
    run_pipeline(csv_file, output_file)
