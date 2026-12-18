const healthPill = document.getElementById("health-pill");
const healthText = document.getElementById("health-text");

const reviewInput = document.getElementById("review-input");
const charCount = document.getElementById("char-count");
const analyzeBtn = document.getElementById("analyze-btn");
const clearBtn = document.getElementById("clear-btn");
const singleError = document.getElementById("single-error");
const singleResults = document.getElementById("single-results");

const batchInput = document.getElementById("batch-input");
const batchLineCount = document.getElementById("batch-line-count");
const batchSampleBtn = document.getElementById("batch-sample-btn");
const batchClearBtn = document.getElementById("batch-clear-btn");
const batchAnalyzeBtn = document.getElementById("batch-analyze-btn");
const batchError = document.getElementById("batch-error");
const batchResults = document.getElementById("batch-results");
const batchTableBody = document.getElementById("batch-table-body");

const BATCH_SAMPLES = [
  "Kargo 6 gün geç geldi ve kutu ezilmişti, paketleme berbat.",
  "Bu fiyata gerçekten çok kaliteli, piyasadaki emsallerinden çok daha ucuz.",
  "Ürün elime hızlıca ulaştı ama birkaç kullanım sonrası cihaz çok ısındı ve ses gelmeye başladı, hemen geri iade sağladılar.",
  "Ürünü genel olarak beğendim ama şarj adaptörü ısınırken elektrik çarpıyor, çok tehlikeli.",
  "Çok sessiz çalışıyor, malzeme kalitesi harika, kurulumu da 5 dakika sürdü."
];

function setLoading(button, isLoading) {
  button.disabled = isLoading;
  button.querySelector(".spinner").classList.toggle("hidden", !isLoading);
}

function showError(el, message) {
  el.textContent = message;
  el.classList.remove("hidden");
}

function hideError(el) {
  el.classList.add("hidden");
  el.textContent = "";
}

function sentimentTone(sentiment) {
  if (sentiment === "OLUMSUZ") return "rose";
  if (sentiment.startsWith("KARIŞIK")) return "amber";
  return "green";
}

function urgencyTone(urgency, safetyHit) {
  if (safetyHit || urgency.startsWith("YÜKSEK") || urgency.startsWith("MÜDAHALE")) return "rose";
  if (urgency.startsWith("DÜŞÜK")) return "amber";
  return "green";
}

function setBadge(el, text, tone) {
  el.textContent = text;
  el.className = `status-badge badge-${tone}`;
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error();
    const data = await res.json();
    if (data.models_loaded) {
      healthPill.className = "health-pill ok";
      healthText.textContent = "API Hazır (3 Model Aktif)";
    } else {
      healthPill.className = "health-pill";
      healthText.textContent = "Modeller yükleniyor...";
    }
  } catch {
    healthPill.className = "health-pill error";
    healthText.textContent = "API Bağlantısı Yok";
  }
}

function renderSingleResult(data) {
  // 1) Duygu
  const sTone = sentimentTone(data.sentiment);
  setBadge(document.getElementById("res-sentiment-badge"), data.sentiment, sTone);
  document.getElementById("res-neg-score").textContent = data.negative_score.toFixed(3);
  const negBar = document.getElementById("res-neg-bar");
  negBar.className = `progress-fill fill-${sTone}`;
  negBar.style.width = `${Math.min(100, Math.round(data.negative_score * 100))}%`;

  const kwBox = document.getElementById("res-keywords");
  kwBox.innerHTML = "";
  if (data.sentiment_keywords && data.sentiment_keywords.length > 0) {
    data.sentiment_keywords.forEach((kw) => {
      const span = document.createElement("span");
      span.className = "keyword-pill";
      span.textContent = kw;
      kwBox.appendChild(span);
    });
  } else {
    const empty = document.createElement("span");
    empty.className = "hint";
    empty.textContent = "Belirgin anahtar kelime bulunamadı.";
    kwBox.appendChild(empty);
  }

  // 2) Konu
  document.getElementById("res-topic-title").textContent = data.topic_label;
  const confPct = (data.topic_confidence * 100).toFixed(1);
  document.getElementById("res-topic-conf").textContent = `%${confPct}`;
  document.getElementById("res-topic-bar").style.width = `${confPct}%`;

  const secondaryBox = document.getElementById("res-secondary-box");
  if (data.secondary_topic && data.topic_scores.length > 1) {
    const second = data.topic_scores[1];
    secondaryBox.textContent = `İkincil konu sinyali güçlü: ${second.label} (%${(second.probability * 100).toFixed(1)})`;
    secondaryBox.classList.remove("hidden");
  } else {
    secondaryBox.classList.add("hidden");
  }

  // 3) Aciliyet
  const uTone = urgencyTone(data.urgency, data.safety_hit);
  setBadge(document.getElementById("res-urgency-badge"), data.urgency, uTone);
  const urgPct = (data.urgent_score * 100).toFixed(1);
  document.getElementById("res-urgent-score").textContent = `%${urgPct}`;
  const urgBar = document.getElementById("res-urgent-bar");
  urgBar.className = `progress-fill fill-${uTone}`;
  urgBar.style.width = `${Math.min(100, Number(urgPct))}%`;

  document.getElementById("res-safety-alert").classList.toggle("hidden", !data.safety_hit);

  // 4) Konu Olasılıkları
  const barsContainer = document.getElementById("res-topic-bars");
  barsContainer.innerHTML = "";
  data.topic_scores.forEach((item, index) => {
    const pct = (item.probability * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = `topic-bar-row${index === 0 ? " top" : ""}`;

    const name = document.createElement("span");
    name.className = "topic-bar-name";
    name.textContent = item.label;

    const track = document.createElement("div");
    track.className = "progress-track";
    const fill = document.createElement("div");
    fill.className = `progress-fill ${index === 0 ? "fill-indigo" : "fill-green"}`;
    fill.style.opacity = index === 0 ? "1" : "0.45";
    fill.style.width = `${pct}%`;
    track.appendChild(fill);

    const pctEl = document.createElement("span");
    pctEl.className = "topic-bar-pct";
    pctEl.textContent = `%${pct}`;

    row.append(name, track, pctEl);
    barsContainer.appendChild(row);
  });

  // 5) Ham JSON
  document.getElementById("res-raw-json").textContent = JSON.stringify(data, null, 2);
  singleResults.classList.remove("hidden");
}

async function runSingleAnalysis() {
  hideError(singleError);
  const text = reviewInput.value.trim();
  if (text.length < 2) {
    showError(singleError, "Lütfen en az 2 karakterlik bir yorum yazın.");
    return;
  }

  setLoading(analyzeBtn, true);
  try {
    const res = await fetch("/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "API analiz sırasında hata döndürdü.");
    }
    renderSingleResult(data);
  } catch (err) {
    showError(singleError, err.message || "Sunucuya bağlanılamadı.");
  } finally {
    setLoading(analyzeBtn, false);
  }
}

function getBatchLines() {
  return batchInput.value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

function renderBatchResults(reviews, results) {
  const total = results.length;
  const negOrMixed = results.filter((r) => r.sentiment !== "OLUMLU").length;
  const urgentCount = results.filter(
    (r) => r.safety_hit || r.urgency.startsWith("YÜKSEK") || r.urgency.startsWith("MÜDAHALE")
  ).length;

  const topicCounts = {};
  results.forEach((r) => {
    topicCounts[r.topic_label] = (topicCounts[r.topic_label] || 0) + 1;
  });
  const topTopic = Object.entries(topicCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || "—";

  document.getElementById("kpi-total").textContent = total;
  document.getElementById("kpi-neg").textContent = negOrMixed;
  document.getElementById("kpi-urgent").textContent = urgentCount;
  document.getElementById("kpi-top-topic").textContent = topTopic;

  batchTableBody.innerHTML = "";
  results.forEach((r, idx) => {
    const tr = document.createElement("tr");

    const tdIdx = document.createElement("td");
    tdIdx.textContent = String(idx + 1);

    const tdReview = document.createElement("td");
    tdReview.className = "cell-review";
    tdReview.textContent = reviews[idx];

    const tdSent = document.createElement("td");
    const sBadge = document.createElement("span");
    sBadge.className = `table-badge badge-${sentimentTone(r.sentiment)}`;
    sBadge.textContent = r.sentiment;
    const sSub = document.createElement("span");
    sSub.className = "cell-sub";
    sSub.textContent = `Puan: ${r.negative_score.toFixed(3)}`;
    tdSent.append(sBadge, sSub);

    const tdTopic = document.createElement("td");
    const tBadge = document.createElement("span");
    tBadge.className = "table-badge badge-indigo";
    tBadge.textContent = r.topic_label;
    const tSub = document.createElement("span");
    tSub.className = "cell-sub";
    tSub.textContent = `Güven: %${(r.topic_confidence * 100).toFixed(1)}`;
    tdTopic.append(tBadge, tSub);

    const tdUrg = document.createElement("td");
    const uBadge = document.createElement("span");
    uBadge.className = `table-badge badge-${urgencyTone(r.urgency, r.safety_hit)}`;
    uBadge.textContent = r.urgency;
    const uSub = document.createElement("span");
    uSub.className = "cell-sub";
    uSub.textContent = `Olasılık: %${(r.urgent_score * 100).toFixed(1)}`;
    tdUrg.append(uBadge, uSub);

    tr.append(tdIdx, tdReview, tdSent, tdTopic, tdUrg);
    batchTableBody.appendChild(tr);
  });

  batchResults.classList.remove("hidden");
}

async function runBatchAnalysis() {
  hideError(batchError);
  const reviews = getBatchLines();
  if (reviews.length === 0) {
    showError(batchError, "Lütfen en az bir yorum satırı girin.");
    return;
  }
  if (reviews.length > 50) {
    showError(batchError, "Tek seferde en fazla 50 yorum analiz edilebilir.");
    return;
  }

  setLoading(batchAnalyzeBtn, true);
  try {
    const res = await fetch("/analyze/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reviews })
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Toplu analiz sırasında hata oluştu.");
    }
    renderBatchResults(reviews, data);
  } catch (err) {
    showError(batchError, err.message || "Sunucuya bağlanılamadı.");
  } finally {
    setLoading(batchAnalyzeBtn, false);
  }
}

// Tab geçişleri
document.querySelectorAll(".tab").forEach((tabBtn) => {
  tabBtn.addEventListener("click", () => {
    const target = tabBtn.dataset.tab;
    document.querySelectorAll(".tab").forEach((b) => {
      b.classList.toggle("active", b === tabBtn);
      b.setAttribute("aria-selected", String(b === tabBtn));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${target}`);
    });
  });
});

// Event listener'lar
reviewInput.addEventListener("input", () => {
  charCount.textContent = `${reviewInput.value.length} / 5000`;
});

reviewInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    runSingleAnalysis();
  }
});

document.querySelectorAll(".sample-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    reviewInput.value = chip.dataset.sample;
    charCount.textContent = `${reviewInput.value.length} / 5000`;
    runSingleAnalysis();
  });
});

analyzeBtn.addEventListener("click", runSingleAnalysis);
clearBtn.addEventListener("click", () => {
  reviewInput.value = "";
  charCount.textContent = "0 / 5000";
  hideError(singleError);
  singleResults.classList.add("hidden");
});

batchInput.addEventListener("input", () => {
  batchLineCount.textContent = `${getBatchLines().length} satır`;
});

batchSampleBtn.addEventListener("click", () => {
  batchInput.value = BATCH_SAMPLES.join("\n");
  batchLineCount.textContent = `${BATCH_SAMPLES.length} satır`;
});

batchClearBtn.addEventListener("click", () => {
  batchInput.value = "";
  batchLineCount.textContent = "0 satır";
  hideError(batchError);
  batchResults.classList.add("hidden");
});

batchAnalyzeBtn.addEventListener("click", runBatchAnalysis);

checkHealth();
