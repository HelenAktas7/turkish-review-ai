from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.analyze_review import ReviewAnalyzer, TOPIC_LABELS_TR

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


# 1) Yaşam döngüsü (lifespan): Sunucu açılırken modelleri SADECE 1 KEZ yükler.
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Modeller belleğe yükleniyor (duygu + konu + aciliyet)...")
    app.state.analyzer = ReviewAnalyzer()
    print("Modeller hazır!")
    yield
    # Sunucu kapanırken temizlik gerekiyorsa buraya yazılır.


app = FastAPI(
    title="Turkish Review AI API",
    description="Türkçe müşteri yorumlarını duygu, konu ve aciliyet açısından analiz eden REST API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_web_ui():
    return FileResponse(WEB_DIR / "index.html")


# 2) Girdi ve çıktı JSON şemaları (Pydantic)
class ReviewRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=2,
        max_length=5000,
        description="Analiz edilecek Türkçe müşteri yorumu.",
        examples=["Kargo çok geç geldi ama ürün kaliteli, satıcı da ilgiliydi."],
    )


class BatchReviewRequest(BaseModel):
    reviews: list[str] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Toplu analiz edilecek yorum listesi (en fazla 50 yorum).",
    )


class TopicScore(BaseModel):
    code: str
    label: str
    probability: float


class ReviewResponse(BaseModel):
    sentiment: str
    negative_score: float
    sentiment_keywords: list[str]
    topic: str
    topic_label: str
    topic_confidence: float
    secondary_topic: str | None = None
    topic_scores: list[TopicScore]
    urgency: str
    urgent_score: float
    safety_hit: bool


# 3) ReviewAnalyzer çıktısını temiz API yanıtına dönüştüren yardımcı fonksiyon
def format_response(raw: dict) -> ReviewResponse:
    scores = [
        TopicScore(
            code=code,
            label=TOPIC_LABELS_TR.get(code, code),
            probability=round(prob, 4),
        )
        for code, prob in raw["topic_scores"]
    ]
    secondary = scores[1].code if len(scores) > 1 and scores[1].probability >= 0.25 else None

    return ReviewResponse(
        sentiment=raw["sentiment"],
        negative_score=round(raw["negative_score"], 4),
        sentiment_keywords=raw["sentiment_keywords"],
        topic=raw["topic"],
        topic_label=TOPIC_LABELS_TR.get(raw["topic"], raw["topic"]),
        topic_confidence=round(raw["topic_confidence"], 4),
        secondary_topic=secondary,
        topic_scores=scores,
        urgency=raw["urgency"],
        urgent_score=round(raw["urgent_score"], 4),
        safety_hit=raw["safety_hit"],
    )


# 4) Endpoint'ler (API uç noktaları)
@app.get("/health", summary="Servis sağlık kontrolü")
def health_check():
    loaded = hasattr(app.state, "analyzer") and app.state.analyzer is not None
    return {"status": "ok", "models_loaded": loaded}


@app.post("/analyze", response_model=ReviewResponse, summary="Tek yorumu analiz et")
def analyze_single_review(payload: ReviewRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Yorum metni sadece boşluktan oluşamaz.")

    result = app.state.analyzer.analyze(text)
    return format_response(result)


@app.post("/analyze/batch", response_model=list[ReviewResponse], summary="Toplu yorum analizi")
def analyze_batch_reviews(payload: BatchReviewRequest):
    results = []
    for item in payload.reviews:
        cleaned = item.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Liste içinde boş yorum var.")
        results.append(format_response(app.state.analyzer.analyze(cleaned)))
    return results