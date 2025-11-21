const API_BASE = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);
const fileInput = $("file");
const btn = $("btnAnalyze");
const statusEl = $("status");
const previewEl = $("preview");
const overlayEl = $("overlay");
const faceShapeEl = $("faceShape");
const hairTypeEl = $("hairType");
const hairLengthEl = $("hairLength");
const hairLengthConfEl = $("hairLengthConf");
const hairTypeConfEl = $("hairTypeConf");
const recStatusEl = $("recStatus");
const recContainerEl = $("recommendations");

let lastPreviewUrl = null;
const pct = (x) => (typeof x === "number" ? ` (${(x * 100).toFixed(1)}%)` : "");
const prettyHairType = (raw) => {
  const map = {
    straight_fine: "Lurus tipis / halus",
    straight_thick: "Lurus tebal / bervolume",
    wavy_loose: "Bergelombang ringan",
    wavy_defined: "Bergelombang tegas",
    curly: "Keriting",
    coily: "Keriting rapat / coily",
  };
  return map[raw] ?? raw;
};

function renderRecommendations(styles) {
  recContainerEl.innerHTML = "";
  if (!styles || styles.length === 0) {
    recContainerEl.innerHTML = `<p class="text-slate-500 text-sm">Tidak ada rekomendasi spesifik.</p>`;
    return;
  }
  for (const st of styles) {
    const card = document.createElement("div");
    card.className = "border border-slate-200 rounded-lg p-3 bg-slate-50";
    card.innerHTML = `
      <div class="font-semibold text-slate-900">${st.name}</div>
      <div class="text-xs text-slate-500 mb-2">ID: ${st.style_id}</div>
      <div class="text-sm text-slate-700">${st.why}</div>`;
    recContainerEl.appendChild(card);
  }
}

function fetchWithTimeout(url, opts = {}, ms = 30000) {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), ms);
  return fetch(url, { ...opts, signal: ctl.signal }).finally(() => clearTimeout(t));
}

// UI reset saat pilih file
fileInput.addEventListener("change", () => {
  const f = fileInput.files?.[0];
  if (!f) return;
  if (lastPreviewUrl) URL.revokeObjectURL(lastPreviewUrl);
  lastPreviewUrl = URL.createObjectURL(f);
  previewEl.src = lastPreviewUrl;
  previewEl.classList.remove("hidden");

  statusEl.textContent = "Status: siap analisis";
  btn.disabled = false;

  faceShapeEl.textContent = "-";
  hairTypeEl.textContent = "-";
  hairLengthEl.textContent = "-";
  hairTypeConfEl.textContent = "";
  hairLengthConfEl.textContent = "";
  overlayEl.classList.add("hidden");
  overlayEl.src = "";
  recContainerEl.innerHTML = "";
  recStatusEl.textContent = "Belum dianalisis";
});

// Analisis
btn.addEventListener("click", async () => {
  const f = fileInput.files?.[0];
  if (!f) {
    statusEl.textContent = "Status: tidak ada file";
    return;
  }
  btn.disabled = true;
  statusEl.textContent = "Status: memproses...";
  faceShapeEl.textContent = "-";
  hairTypeEl.textContent = "-";
  hairLengthEl.textContent = "-";
  hairTypeConfEl.textContent = "";
  hairLengthConfEl.textContent = "";
  overlayEl.classList.add("hidden");
  overlayEl.src = "";
  recStatusEl.textContent = "Menyiapkan rekomendasi...";
  recContainerEl.innerHTML = "";

  try {
    // 1) /analyze (timeout)
    const form = new FormData();
    form.append("file", f);
    const res = await fetchWithTimeout(`${API_BASE}/analyze`, { method: "POST", body: form }, 30000);
    if (!res.ok) throw new Error(`Analyze gagal (${res.status}): ${await res.text()}`);
    const data = await res.json();

    const faceShape = data.face_shape;
    const hairTypeRaw = data.hair_type;
    const hairLength = data.hair_length;
    const hairTypeConf = data.hair_type_conf;
    const hairLengthConf = data.hair_length_conf;

    faceShapeEl.textContent = faceShape ?? "-";
    hairTypeEl.textContent = prettyHairType(hairTypeRaw ?? "-");
    hairLengthEl.textContent = hairLength ?? "-";
    hairTypeConfEl.textContent = pct(hairTypeConf);
    hairLengthConfEl.textContent = pct(hairLengthConf);
    statusEl.textContent = "Status: analisis selesai ✅";

    // 2) overlay
    const ovRes = await fetchWithTimeout(`${API_BASE}/overlay/${data.photo_filename}`, {}, 15000);
    if (ovRes.ok) {
      const baseNoExt = data.photo_filename.replace(/\.(jpg|jpeg|png)$/i, "");
      overlayEl.src = `${API_BASE}/media/${baseNoExt}_ov.jpg?t=${Date.now()}`;
      overlayEl.classList.remove("hidden");
    }

    // 3) /suggest
    recStatusEl.textContent = "Mendapatkan rekomendasi gaya...";
    const suggestRes = await fetchWithTimeout(`${API_BASE}/suggest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ face_shape: faceShape, hair_type: hairTypeRaw, hair_length: hairLength }),
    }, 15000);
    if (!suggestRes.ok) throw new Error(`Suggest gagal (${suggestRes.status}): ${await suggestRes.text()}`);
    const suggestData = await suggestRes.json();
    recStatusEl.textContent = "Rekomendasi untuk kamu ✨";
    renderRecommendations(suggestData.suggestions);
  } catch (err) {
    statusEl.textContent = "Status: ERROR → " + (err.message || err);
    recStatusEl.textContent = "Gagal memuat rekomendasi";
    recContainerEl.innerHTML = `<p class="text-red-600 text-sm">${err.message || err}</p>`;
  } finally {
    btn.disabled = false;
  }
});
