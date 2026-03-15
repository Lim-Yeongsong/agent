"""
임베딩 분석 모듈
1. 맥락 중심 vs 객체 중심 분류 (GPT 제로샷)
2. 턴별 의미 변화 추적 (코사인 유사도)
3. 샘플 클러스터링 (KMeans)
4. 시각화 (UMAP + matplotlib)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 헤드리스 환경 대응
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from openai import OpenAI
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    from sklearn.decomposition import PCA
    UMAP_AVAILABLE = False

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# ── 한글 폰트 설정 (시스템에 설치된 폰트 자동 탐색) ─────────────
def _set_korean_font():
    candidates = [
        "NanumGothic", "NanumBarunGothic", "Malgun Gothic",
        "Apple SD Gothic Neo", "DejaVu Sans",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False

_set_korean_font()


# ─── 1. 맥락 중심 vs 객체 중심 분류 ────────────────────────────

CLASSIFY_PROMPT = """다음은 이미지에 대한 한국어 대화 프롬프트입니다.

대화 내용:
{conversation}

이 대화 프롬프트가 다음 중 어느 유형에 가까운지 판단해 주세요.
- 맥락 중심(context): 전체 장면, 서사, 감정, 분위기, 상황적 관계에 집중
- 객체 중심(object): 특정 사물, 인물, 색상, 위치, 속성 등 구체적 요소에 집중

JSON 형식으로만 답하세요:
{{"label": "context" 또는 "object", "confidence": 0.0~1.0, "reason": "한 문장 이유"}}"""


def classify_prompt_type(conversation_text: str) -> dict:
    """GPT로 맥락 중심 / 객체 중심 분류."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": CLASSIFY_PROMPT.format(conversation=conversation_text),
            }
        ],
        response_format={"type": "json_object"},
        max_tokens=200,
        temperature=0,
    )
    return json.loads(response.choices[0].message.content)


def classify_all_samples(embeddings_data: dict) -> pd.DataFrame:
    """26개 샘플 전체 분류."""
    records = []
    for sample_id, data in embeddings_data.items():
        # 대화 전체 텍스트 구성
        conv_lines = [
            f"[{t['role']}] {t['content']}" for t in data["turns"]
        ]
        conversation_text = "\n".join(conv_lines)

        print(f"  분류 중: sample {sample_id}")
        result = classify_prompt_type(conversation_text)
        records.append(
            {
                "sample_id": sample_id,
                "label": result.get("label", "unknown"),
                "confidence": result.get("confidence", 0.0),
                "reason": result.get("reason", ""),
                "num_turns": len(data["turns"]),
            }
        )
    return pd.DataFrame(records)


# ─── 2. 턴별 의미 변화 추적 ─────────────────────────────────────

def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def compute_semantic_drift(embeddings_data: dict) -> pd.DataFrame:
    """
    각 샘플 내 연속 턴 간 코사인 유사도를 계산합니다.
    유사도가 낮을수록 의미 변화가 큽니다.
    """
    records = []
    for sample_id, data in embeddings_data.items():
        turns = data["turns"]
        for i in range(1, len(turns)):
            sim = cosine_similarity(turns[i - 1]["embedding"], turns[i]["embedding"])
            records.append(
                {
                    "sample_id": sample_id,
                    "turn_pair": f"{i}->{i+1}",
                    "from_turn": i,
                    "to_turn": i + 1,
                    "cosine_similarity": sim,
                    "semantic_change": 1 - sim,
                }
            )
    return pd.DataFrame(records)


def plot_semantic_drift(drift_df: pd.DataFrame, output_path: str = "semantic_drift.png"):
    """샘플별 대화 흐름에 따른 의미 변화를 시각화합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (a) 샘플별 평균 의미 변화 바 차트
    mean_change = (
        drift_df.groupby("sample_id")["semantic_change"].mean().sort_values(ascending=False)
    )
    axes[0].bar(range(len(mean_change)), mean_change.values, color="steelblue", alpha=0.8)
    axes[0].set_xticks(range(len(mean_change)))
    axes[0].set_xticklabels(mean_change.index, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("샘플별 평균 의미 변화량 (1 - cosine similarity)")
    axes[0].set_xlabel("sample_id")
    axes[0].set_ylabel("semantic change")

    # (b) 턴 위치별 평균 의미 변화 (전반부 vs 후반부)
    turn_mean = drift_df.groupby("from_turn")["semantic_change"].mean()
    axes[1].plot(turn_mean.index, turn_mean.values, marker="o", color="coral")
    axes[1].set_title("턴 위치별 평균 의미 변화")
    axes[1].set_xlabel("대화 턴 번호")
    axes[1].set_ylabel("semantic change")
    axes[1].set_xticks(turn_mean.index)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"저장: {output_path}")


# ─── 3. 클러스터링 ──────────────────────────────────────────────

def find_optimal_k(embeddings: np.ndarray, k_range: range = range(2, 7)) -> int:
    """실루엣 점수로 최적 클러스터 수를 탐색합니다."""
    best_k, best_score = 2, -1
    for k in k_range:
        if k >= len(embeddings):
            break
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(embeddings)
        score = silhouette_score(embeddings, labels)
        print(f"  k={k}: silhouette={score:.4f}")
        if score > best_score:
            best_score, best_k = score, k
    print(f"  최적 k={best_k} (score={best_score:.4f})")
    return best_k


def cluster_samples(embeddings_data: dict, n_clusters: int | None = None) -> pd.DataFrame:
    """샘플 수준 임베딩으로 KMeans 클러스터링."""
    sample_ids = list(embeddings_data.keys())
    matrix = np.array([embeddings_data[sid]["sample_embedding"] for sid in sample_ids])
    matrix = normalize(matrix, norm="l2")

    print("최적 클러스터 수 탐색 중...")
    if n_clusters is None:
        n_clusters = find_optimal_k(matrix)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(matrix)

    return pd.DataFrame({"sample_id": sample_ids, "cluster": labels})


# ─── 4. UMAP / PCA 시각화 ──────────────────────────────────────

def reduce_dimensions(embeddings: np.ndarray) -> np.ndarray:
    """UMAP 또는 PCA로 2D 축소."""
    if UMAP_AVAILABLE:
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=min(15, len(embeddings) - 1))
        return reducer.fit_transform(embeddings)
    else:
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=42).fit_transform(embeddings)


def plot_clusters(
    embeddings_data: dict,
    cluster_df: pd.DataFrame,
    label_df: pd.DataFrame | None = None,
    output_path: str = "cluster_plot.png",
):
    """샘플 클러스터 + 맥락/객체 분류를 2D로 시각화합니다."""
    sample_ids = list(embeddings_data.keys())
    matrix = np.array([embeddings_data[sid]["sample_embedding"] for sid in sample_ids])
    matrix = normalize(matrix, norm="l2")

    coords = reduce_dimensions(matrix)
    method = "UMAP" if UMAP_AVAILABLE else "PCA"

    merged = pd.DataFrame({"sample_id": sample_ids})
    merged["x"] = coords[:, 0]
    merged["y"] = coords[:, 1]
    merged = merged.merge(cluster_df, on="sample_id")
    if label_df is not None:
        merged = merged.merge(label_df[["sample_id", "label"]], on="sample_id", how="left")

    n_clusters = merged["cluster"].nunique()
    colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))

    fig, axes = plt.subplots(1, 2 if label_df is not None else 1, figsize=(14, 6))
    if label_df is None:
        axes = [axes]

    # (a) 클러스터 시각화
    ax = axes[0]
    for c in range(n_clusters):
        mask = merged["cluster"] == c
        ax.scatter(
            merged.loc[mask, "x"], merged.loc[mask, "y"],
            c=[colors[c]], label=f"Cluster {c}", s=80, alpha=0.8,
        )
        for _, row in merged[mask].iterrows():
            ax.annotate(row["sample_id"], (row["x"], row["y"]), fontsize=7, alpha=0.7)
    ax.set_title(f"샘플 클러스터링 ({method})")
    ax.legend()

    # (b) 맥락/객체 분류 시각화
    if label_df is not None:
        ax2 = axes[1]
        type_colors = {"context": "royalblue", "object": "tomato", "unknown": "gray"}
        for label_val, color in type_colors.items():
            mask = merged["label"] == label_val
            if mask.any():
                ax2.scatter(
                    merged.loc[mask, "x"], merged.loc[mask, "y"],
                    c=color, label=label_val, s=80, alpha=0.8,
                )
                for _, row in merged[mask].iterrows():
                    ax2.annotate(row["sample_id"], (row["x"], row["y"]), fontsize=7, alpha=0.7)
        ax2.set_title(f"맥락 중심 vs 객체 중심 ({method})")
        ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"저장: {output_path}")


# ─── 전체 분석 실행 ─────────────────────────────────────────────

def run_analysis(
    embeddings_path: str = "embeddings.json",
    output_dir: str = ".",
):
    """임베딩 결과를 로드하고 전체 분석을 실행합니다."""
    print(f"임베딩 로드: {embeddings_path}")
    with open(embeddings_path, encoding="utf-8") as f:
        embeddings_data = json.load(f)

    print(f"\n=== 1. 맥락/객체 중심 분류 ({len(embeddings_data)}개 샘플) ===")
    label_df = classify_all_samples(embeddings_data)
    label_csv = f"{output_dir}/label_results.csv"
    label_df.to_csv(label_csv, index=False, encoding="utf-8-sig")
    print(f"\n분류 결과 저장: {label_csv}")
    print(label_df[["sample_id", "label", "confidence"]].to_string(index=False))
    print(f"\n레이블 분포:\n{label_df['label'].value_counts().to_string()}")

    print("\n=== 2. 턴별 의미 변화 분석 ===")
    drift_df = compute_semantic_drift(embeddings_data)
    drift_csv = f"{output_dir}/semantic_drift.csv"
    drift_df.to_csv(drift_csv, index=False, encoding="utf-8-sig")
    print(f"의미 변화 저장: {drift_csv}")
    print(f"전체 평균 의미 변화: {drift_df['semantic_change'].mean():.4f}")
    print(f"가장 큰 의미 변화 샘플:\n{drift_df.nlargest(3, 'semantic_change')[['sample_id','turn_pair','semantic_change']].to_string(index=False)}")
    plot_semantic_drift(drift_df, f"{output_dir}/semantic_drift.png")

    print("\n=== 3. 클러스터링 ===")
    cluster_df = cluster_samples(embeddings_data)
    cluster_csv = f"{output_dir}/cluster_results.csv"
    cluster_df.to_csv(cluster_csv, index=False, encoding="utf-8-sig")
    print(f"클러스터 저장: {cluster_csv}")
    print(f"\n클러스터 분포:\n{cluster_df['cluster'].value_counts().sort_index().to_string()}")

    print("\n=== 4. 시각화 ===")
    plot_clusters(
        embeddings_data, cluster_df, label_df,
        output_path=f"{output_dir}/cluster_plot.png",
    )

    # 최종 통합 결과
    final_df = label_df.merge(cluster_df, on="sample_id")
    final_csv = f"{output_dir}/analysis_results.csv"
    final_df.to_csv(final_csv, index=False, encoding="utf-8-sig")
    print(f"\n최종 분석 결과 저장: {final_csv}")
    print("\n분석 완료!")

    return {"labels": label_df, "drift": drift_df, "clusters": cluster_df}


if __name__ == "__main__":
    import sys

    emb_path = sys.argv[1] if len(sys.argv) > 1 else "embeddings.json"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
    run_analysis(emb_path, out_dir)
