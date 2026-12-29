import os
import io
import csv
import json
import time
import base64
import hashlib
import subprocess
import tempfile
from datetime import datetime, date
from pathlib import Path

import streamlit as st
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(page_title="Hitabet Koçu Mentor", page_icon="🎙️", layout="centered")


def get_secret(key: str) -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


API_KEY = get_secret("GEMINI_API_KEY")
DRIVE_WEBHOOK_URL = get_secret("DRIVE_WEBHOOK_URL")
MODEL_NAME = "gemini-3.5-flash-lite"
MAX_DURATION_SEC = 600  # 10 dakika
MAX_DRIVE_MB = 35
COMPRESS_THRESHOLD_MB = 25
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

MOD_LISTESI = [
    "Ses Analizi ve Gelişimi",
    "Günlük Hitabet",
    "Mühendislik Sunumları",
    "Mülakat Provası",
    "Hızlı Ses Modu (Sadece Ses)",
]


# -----------------------------
# YARDIMCI FONKSİYONLAR
# -----------------------------
def get_calendar_day(profile: dict) -> tuple[int, str]:
    today = date.today()
    start_str = profile.get("baslangic_tarihi", "")
    if start_str:
        try:
            start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
            return max(1, (today - start_date).days + 1), start_str
        except Exception:
            pass
    return 1, today.strftime("%Y-%m-%d")


def get_file_hash(file_path: str) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# -----------------------------
# DRIVE HAFIZA, YEDEKLEME VE SIFIRLAMA
# -----------------------------
def drive_read_text(filename: str) -> str:
    if not DRIVE_WEBHOOK_URL:
        return ""
    try:
        r = requests.get(DRIVE_WEBHOOK_URL, params={"filename": filename}, timeout=30)
        if r.ok:
            data = r.json()
            if data.get("found"):
                return data.get("content", "")
    except Exception:
        pass
    return ""


def drive_write_text(filename: str, content: str, mime_type: str = "text/plain") -> str:
    if not DRIVE_WEBHOOK_URL:
        return "Drive bağlı değil"
    payload = {
        "folder": "sistem",
        "filename": filename,
        "mimeType": mime_type,
        "content": content,
    }
    r = requests.post(DRIVE_WEBHOOK_URL, json=payload, timeout=60)
    r.raise_for_status()
    return r.json().get("url", "Kaydedildi")


def drive_upload_binary(file_path: str, filename: str, folder_type: str, mime_type: str) -> str:
    if not DRIVE_WEBHOOK_URL:
        return "Drive bağlı değil"
    with open(file_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    payload = {
        "folder": folder_type,
        "filename": filename,
        "mimeType": mime_type,
        "content": encoded,
    }
    r = requests.post(DRIVE_WEBHOOK_URL, json=payload, timeout=180)
    r.raise_for_status()
    return r.json().get("url", "Yedeklendi")


def drive_reset_all() -> dict:
  if not DRIVE_WEBHOOK_URL:
    return {"ok": False, "error": "Drive bağlantısı yok"}
  r = requests.post(DRIVE_WEBHOOK_URL, json={"action": "reset"}, timeout=120)
  try:
    return r.json()
  except ValueError:
    raise RuntimeError(f"HTTP {r.status_code} | Yanıt: {r.text[:300]}")


def load_profile() -> dict:
    raw = drive_read_text("profil.json")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    return {}


def save_profile(profile: dict) -> None:
    drive_write_text("profil.json", json.dumps(profile, ensure_ascii=False, indent=2), "application/json")


def append_csv(row: dict) -> None:
    existing = drive_read_text("gecmis.csv")
    fieldnames = [
        "tarih", "gun", "tur", "mod", "zorluk", "oz_puan", "sure_sn",
        "genel_puan", "ses_tonu_puan", "akicilik_puan", "icerik_puan",
        "beden_dili_puan", "dolgu_kelime", "ort_perde_hz", "perde_std_hz", "sessizlik_yuzde"
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    if not existing.strip():
        writer.writeheader()
    else:
        buf.write(existing.rstrip("\n") + "\n")
    writer.writerow(row)
    drive_write_text("gecmis.csv", buf.getvalue(), "text/csv")


# -----------------------------
# SES / VİDEO ANALİZİ
# -----------------------------
def get_duration(file_path: str) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", file_path]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def extract_wav(file_path: str, out_wav: str) -> None:
    cmd = ["ffmpeg", "-y", "-i", file_path, "-vn", "-ac", "1", "-ar", "16000", out_wav]
    subprocess.run(cmd, capture_output=True, check=True)


def compress_video(input_path: str, output_path: str) -> str:
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vf", "scale='min(854,iw)':-2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
        "-c:a", "aac", "-b:a", "64k", "-ac", "1",
        output_path,
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return output_path


def analyze_audio(wav_path: str, chart_path: str) -> dict:
    y, sr = librosa.load(wav_path, sr=16000)
    duration = len(y) / sr
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    times = librosa.times_like(rms, sr=sr, hop_length=512)
    rms_db = librosa.amplitude_to_db(rms + 1e-9, ref=np.max)
    silent_ratio = float(np.mean(rms_db < -28)) * 100.0

    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr)
    valid_f0 = f0[~np.isnan(f0)]
    if len(valid_f0) > 10:
        pitch_mean = float(np.mean(valid_f0))
        pitch_std = float(np.std(valid_f0))
    else:
        pitch_mean, pitch_std = 0.0, 0.0

    if pitch_std < 18:
        monoton_yorum = "Düşük perde değişkenliği (monotonlaşma riski)"
    elif pitch_std < 40:
        monoton_yorum = "Dengeli ve doğal perde değişkenliği"
    else:
        monoton_yorum = "Yüksek ve canlı perde değişkenliği"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
    fig.patch.set_facecolor("#0F172A")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#CBD5E1")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#334155")
        ax.spines["left"].set_color("#334155")

    f0_plot = f0[:len(times)] if len(f0) >= len(times) else np.pad(f0, (0, len(times) - len(f0)), constant_values=np.nan)
    ax1.plot(times, f0_plot, color="#38BDF8", linewidth=1.2)
    ax1.set_ylabel("Perde (Hz)", color="#E2E8F0")
    ax1.set_title("Ses Tonu (Pitch) ve Enerji Grafiği", color="#F8FAFC", fontsize=11)

    ax2.plot(times, rms_db, color="#34D399", linewidth=1.0)
    ax2.axhline(-28, color="#F59E0B", linestyle="--", linewidth=0.9, label="Sessizlik Eşiği")
    ax2.set_ylabel("Enerji (dB)", color="#E2E8F0")
    ax2.set_xlabel("Süre (sn)", color="#E2E8F0")
    ax2.legend(loc="lower right", facecolor="#1E293B", edgecolor="#334155", labelcolor="#CBD5E1")

    plt.tight_layout()
    plt.savefig(chart_path, dpi=130)
    plt.close(fig)

    return {
        "sure_sn": round(duration, 1),
        "ort_perde_hz": round(pitch_mean, 1),
        "perde_std_hz": round(pitch_std, 1),
        "sessizlik_yuzde": round(silent_ratio, 1),
        "monoton_yorum": monoton_yorum,
    }


def analyze_with_gemini(file_path: str, is_video: bool, context: dict, metrics: dict) -> dict:
    client = genai.Client(api_key=API_KEY)
    uploaded = client.files.upload(file=file_path)
    while uploaded.state.name == "PROCESSING":
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state.name == "FAILED":
        raise RuntimeError("Dosya Gemini tarafından işlenemedi.")

    media_note = (
        "Bu bir VİDEO kaydıdır. Hem sesi hem de beden dilini (göz teması, duruş, jestler) analiz et."
        if is_video
        else "Bu yalnızca bir SES kaydıdır. Beden dili alanına 'Hızlı Ses Modu: sadece ses yüklendi' yaz."
    )

    plan_suresi = context["plan_suresi"]
    if context["is_onboarding"]:
        gorev_talimati = f"""
Bu kullanıcının İLK BAŞLANGIÇ (TEŞHİS) videosudur (hedef plan: {plan_suresi} gün, tempo: {context['tempo']}).
Öncelikli 3 ana eksikliğini önem sırasına göre belirle ve 1. günden {plan_suresi}. güne kadar TAM {plan_suresi} GÜNLÜK bir eğitim planı oluştur.
"""
    else:
        gorev_talimati = f"""
Kullanıcının mevcut hafıza profili (profil.json):
{json.dumps(context['profile'], ensure_ascii=False)}

Bugün {context['aktif_gun']}. gün. Tarih: {date.today().strftime('%d.%m.%Y')}. Tür: {context['kayit_turu']}.
Kullanıcının konu zorluğu beyanı: {context['zorluk']}.
Kullanıcının kendi tahmin ettiği ses/enerji puanı: {context['oz_puan']}/10.
Zorlandığını belirttiği yer: {context['oz_not']}.

'egitim_plani' alanında 1. günden {plan_suresi}. güne kadar planı döndür; özellikle {context['aktif_gun']}. günden itibaren olan günleri yeni tespitlerine göre güncelle.
Eğer kullanıcı üst üste 3 gün aktif odakta iyiye gittiyse 'odak_durumu' alanına 'SEVIYE_ATLA' yaz.
Eğer son 2 gün zorlandıysa veya gerilediyse 'odak_durumu' alanına 'SADELESTIR' yaz. Aksi halde 'DEVAM' yaz.
"""

    prompt = f"""
Sen 20 yıl deneyimli, gerçekçi, dürüst ve bilimsel çalışan bir ses, diksiyon, vokal pedagoji ve hitabet mentorunusun.
Gereksiz övgü yapma; ne görüyorsan ve duyuyorsan profesyonelce söyle.
Mod: {context['mod']}
{media_note}

{gorev_talimati}

Kullanıcının özel hedefi: Sesini yapaylaşmadan, zorlamadan **daha kalın, tok ve doğal bir frekansa** oturtmak istiyor.
Objektif değerlendirme kuralı:
- Python'dan gelen ortalama perde değerine ({metrics['ort_perde_hz']} Hz) ve ses tınısına (göğüs rezonansı vs. boğaz/burun baskısı) bak.
- Doğal ses tonu zaten dengeli ve tok ise bunu DÜRÜSTÇE söyle ve gereksiz yere sesini daha da kalınlaştırmamasını açıkla.
- Eğer gerginlik, heyecan veya nefes yetersizliği yüzünden ses olduğundan tiz çıkıyorsa, bunu doğal yollarla (diyafram desteği, göğüs rezonansı, gevşek çene/gırtlak) nasıl oturtacağını egzersizlere ekle.

Python (librosa) objektif ses ölçümleri:
- Süre: {metrics['sure_sn']} sn
- Ortalama Perde: {metrics['ort_perde_hz']} Hz
- Perde Değişkenliği (Std): {metrics['perde_std_hz']} Hz ({metrics['monoton_yorum']})
- Sessizlik/Duraksama Oranı: %{metrics['sessizlik_yuzde']}

SADECE aşağıdaki JSON yapısında Türkçe yanıt ver:
{{
  "genel_puan": 0,
  "ses_tonu_puan": 0,
  "akicilik_puan": 0,
  "icerik_puan": 0,
  "beden_dili_puan": 0,
  "dolgu_kelime_sayisi": 0,
  "odak_durumu": "DEVAM",
  "oncelikli_3_eksik": ["1. eksik", "2. eksik", "3. eksik"],
  "aktif_odak_onerisi": "Odaklanılacak tek ana başlık",
  "oz_degerlendirme_kiyas": "Kullanıcının kendi tahmini ile gerçek ölçüm arasındaki fark yorumu",
  "ses_tonu_ve_frekans_degerlendirmesi": "Mevcut frekansın ({metrics['ort_perde_hz']} Hz) ve tının gerçekçi yorumu",
  "ses_kullanimi_ozet": "Sesimi doğru kullanıyor muyum sorusuna net ve teknik ama anlaşılır cevap",
  "guclu_yonler": ["...", "..."],
  "zaman_damgali_hatalar": [
    {{"zaman": "00:35", "kategori": "Tonlama/Hız/Dolgu/Beden Dili", "tespit": "..."}}
  ],
  "beden_dili_notu": "...",
  "egzersiz_programi": [
    {{
      "ad": "Egzersiz adı",
      "mantigi": "Bu egzersiz neden yapılır?",
      "nasil_yapilir": "Adım adım uygulama",
      "sure": "Örn: 3 dakika",
      "tekrar_ve_set": "Örn: 3 set x 8 tekrar",
      "siklik_ve_zaman": "Örn: Günde 2 kez",
      "ipucu": "Ses telini yormamak için tek kritik uyarı"
    }}
  ],
  "egitim_plani": [
    {{
      "gun": 1,
      "baslik": "Günün kısa başlığı",
      "kategori": "Ses Analizi / Günlük Hitabet / Mühendislik Sunumları / Mülakat Provası",
      "hedef": "O günün somut hedefi",
      "egzersizler": ["Kısa ve uygulanabilir egzersiz 1", "Kısa ve uygulanabilir egzersiz 2"]
    }}
  ],
  "yarin_gorevi": {{
    "sure": "60-90 saniye",
    "konu": "Yarın anlatılacak konu",
    "basari_kriteri": "Tek somut başarı kriteri"
  }},
  "koc_ozet_notu": "Bir sonraki günün hafızasına kaydedilecek 1-2 cümlelik kısa not"
}}
Puanlar 10 üzerinden olsun. 'egitim_plani' listesi tam {plan_suresi} eleman içersin (1..{plan_suresi}).
"""

    response = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[uploaded, prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            break
        except Exception as err:
            if ("503" in str(err) or "UNAVAILABLE" in str(err) or "429" in str(err)) and attempt < 2:
                time.sleep(5 * (attempt + 1))
            else:
                raise
    try:
        client.files.delete(name=uploaded.name)
    except Exception:
        pass
    return json.loads(response.text)


def build_html_report(title: str, file_name: str, metrics: dict, report: dict, chart_b64: str) -> str:
    guclu = "".join(f"<li>{x}</li>" for x in report.get("guclu_yonler", []))
    hatalar = "".join(
        f"<tr><td><b>{h.get('zaman','')}</b></td><td>{h.get('kategori','')}</td><td>{h.get('tespit','')}</td></tr>"
        for h in report.get("zaman_damgali_hatalar", [])
    )
    egzersiz_html = "".join(
        f"""<div class='ex'><b>{e.get('ad','')}</b> ({e.get('sure','')} | {e.get('tekrar_ve_set','')})<br>
        <i>Mantığı:</i> {e.get('mantigi','')}<br>
        <i>Uygulama:</i> {e.get('nasil_yapilir','')}<br>
        <i>Zaman/Sıklık:</i> {e.get('siklik_ve_zaman','')}<br>
        <i>İpucu:</i> {e.get('ipucu','')}</div>"""
        for e in report.get("egzersiz_programi", [])
    )
    yarin = report.get("yarin_gorevi", {})
    return f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{font-family:'Segoe UI',sans-serif;background:#0F172A;color:#E2E8F0;padding:18px;margin:0}}
.box{{max-width:840px;margin:auto;background:#1E293B;padding:22px;border-radius:14px}}
h1,h2{{color:#38BDF8}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin:14px 0}}
.card{{background:#0F172A;padding:12px;border-radius:10px;text-align:center}}
.val{{font-size:22px;font-weight:bold;color:#34D399}}
table{{width:100%;border-collapse:collapse}} th,td{{border:1px solid #334155;padding:8px;text-align:left}}
.ex{{background:#0F172A;padding:12px;border-radius:8px;margin-bottom:10px;border-left:4px solid #38BDF8}}
.tip{{background:#0F172A;border-left:4px solid #F59E0B;padding:12px;border-radius:8px;margin-top:14px}}
img{{width:100%;border-radius:10px;margin-top:8px}}
</style></head><body><div class="box">
<h1>{title}</h1>
<p><b>Dosya:</b> {file_name} | <b>Tarih:</b> {datetime.now().strftime('%d.%m.%Y %H:%M')}</p>
<div class="grid">
  <div class="card"><div class="val">{report.get('genel_puan',0)}/10</div>Genel</div>
  <div class="card"><div class="val">{report.get('ses_tonu_puan',0)}/10</div>Ses & Ton</div>
  <div class="card"><div class="val">{report.get('akicilik_puan',0)}/10</div>Akıcılık</div>
  <div class="card"><div class="val">{report.get('icerik_puan',0)}/10</div>İçerik</div>
  <div class="card"><div class="val">{report.get('beden_dili_puan',0)}/10</div>Beden Dili</div>
</div>
<h2>Objektif Ses Analizi</h2>
<p>Süre: <b>{metrics['sure_sn']} sn</b> | Ort. Perde: <b>{metrics['ort_perde_hz']} Hz</b> |
Perde Değişkenliği: <b>{metrics['perde_std_hz']} Hz</b> ({metrics['monoton_yorum']}) |
Sessizlik: <b>%{metrics['sessizlik_yuzde']}</b> | Dolgu Kelime: <b>{report.get('dolgu_kelime_sayisi',0)}</b></p>
<img src="data:image/png;base64,{chart_b64}">
<h2>Doğal Frekans ve Ses Kalınlığı Değerlendirmesi</h2><p>{report.get('ses_tonu_ve_frekans_degerlendirmesi','')}</p>
<h2>Sesimi Doğru Kullanıyor muyum?</h2><p>{report.get('ses_kullanimi_ozet','')}</p>
<div class="tip"><b>Öz Değerlendirme Kıyaslaması:</b> {report.get('oz_degerlendirme_kiyas','')}</div>
<h2>Güçlü Yönler</h2><ul>{guclu}</ul>
<h2>Zaman Damgalı Hatalar</h2><table><tr><th>Zaman</th><th>Kategori</th><th>Tespit</th></tr>{hatalar}</table>
<h2>Beden Dili</h2><p>{report.get('beden_dili_notu','')}</p>
<h2>Kişiye Özel Egzersiz Reçetesi</h2>{egzersiz_html}
<div class="tip"><b>Yarınki Görev ({yarin.get('sure','60-90 sn')}):</b> {yarin.get('konu','')}<br><b>Başarı Kriteri:</b> {yarin.get('basari_kriteri','')}</div>
</div></body></html>"""


# -----------------------------
# ARAYÜZ
# -----------------------------
st.title("🎙️ Hitabet Koçu Mentor")

if "profile" not in st.session_state:
    st.session_state["profile"] = load_profile()

profile = st.session_state["profile"]
is_onboarding = not bool(profile)
today_str = date.today().strftime("%d.%m.%Y")

tab_analiz, tab_plan, tab_zincir = st.tabs(["🎙️ Video Analiz", "📅 Eğitim Planım", "🔥 Zinciri Kırma"])

# --- SEKME 1: VİDEO ANALİZ ---
with tab_analiz:
    if is_onboarding:
        st.info(f"👋 **Başlangıç Kurulumu (1. Gün — {today_str}):** İlk olarak **en fazla 10 dakikalık** teşhis videonu yükle. Sana özel 3 öncelikli eksik ve tam eğitim planını çıkarayım.")
        plan_suresi = st.selectbox("Eğitim Planı Süresi", [7, 10, 30], index=1, format_func=lambda x: f"{x} Günlük Plan")
        tempo = st.selectbox("Eğitim Temposu", ["Yoğun (Günde 20 dk + 1 video)", "Orta (Günde 10 dk + 1 video)", "Hafif (Haftada 3 gün)"])
        mod = st.selectbox("Başlangıç Odak Modu", MOD_LISTESI)
        kayit_turu = "Teşhis (İlk Video)"
        zorluk = "Orta"
        oz_puan = 5
        oz_not = "İlk teşhis kaydı"
        aktif_gun = 1
        baslangic_tarihi = date.today().strftime("%Y-%m-%d")
    else:
        aktif_gun, baslangic_tarihi = get_calendar_day(profile)
        plan_suresi = profile.get("plan_suresi", 10)
        tempo = profile.get("tempo", "Orta (Günde 10 dk + 1 video)")
        is_benchmark = (aktif_gun % 7 == 0) or (aktif_gun == plan_suresi)
        kayit_turu = "Ara Kontrol (Benchmark 3-5 dk)" if is_benchmark else "Günlük Pratik (60-90 sn)"

        with st.container(border=True):
            st.markdown(f"### 📅 {plan_suresi} Günlük Plan — **{aktif_gun}. Gün** ({today_str})")
            st.markdown(f"**Aktif Odak:** {profile.get('aktif_odak', '')}")
            yarin = profile.get("sonraki_gorev", {})
            if yarin:
                st.markdown(f"**Bugünkü Görev ({yarin.get('sure', '60-90 sn')}):** {yarin.get('konu', '')}")
            if is_benchmark:
                st.warning("⭐ Bugün **Ara Kontrol Testi** günü! Gelişimini ölçmek için **3–5 dakikalık** video yükle.")
            st.caption(f"Başlangıç: {baslangic_tarihi} | Tempo: {tempo} | Aynı gün tekrar analiz gün sayısını değiştirmez.")

        mod = st.selectbox("Çalışma Modu", MOD_LISTESI)
        zorluk = st.radio("Bugünkü Konunun Zorluğu", ["Rahat (Hakimim)", "Orta", "Zor (Doğaçlama)"], horizontal=True)
        oz_puan = st.slider("Sence bugünkü ses enerjin ve tonlaman 10 üzerinden kaçtı?", 1, 10, 6)
        oz_not = st.text_input("Bu kayıtta en çok nerede zorlandın? (opsiyonel)", "")

    uploaded_file = st.file_uploader(
        "Video veya Ses Seç (Galeri / Dosyalar)",
        type=["mp4", "mov", "mkv", "avi", "webm", "mp3", "wav", "m4a", "ogg", "flac"],
    )

    if uploaded_file and st.button("🚀 Yedekle, Analiz Et ve Planı Güncelle", type="primary", use_container_width=True):
        if not API_KEY:
            st.error("GEMINI_API_KEY tanımlı değil!")
            st.stop()

        with tempfile.TemporaryDirectory() as tmp:
            suffix = Path(uploaded_file.name).suffix.lower()
            is_video = (suffix in VIDEO_EXTS) and (mod != "Hızlı Ses Modu (Sadece Ses)")
            raw_path = os.path.join(tmp, f"input{suffix}")
            wav_path = os.path.join(tmp, "audio.wav")
            chart_path = os.path.join(tmp, "chart.png")

            with open(raw_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            try:
                with st.status("Analiz ve planlama çalışıyor...", expanded=True) as status:
                    duration = get_duration(raw_path)
                    if duration > MAX_DURATION_SEC:
                        max_min = int(MAX_DURATION_SEC // 60)
                        status.update(label=f"Dosya {max_min} dakikadan uzun!", state="error")
                        st.error(f"Dosya süresi {round(duration/60, 1)} dakika. Maksimum {max_min} dakika yükleyebilirsin.")
                        st.stop()

                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    file_hash = get_file_hash(raw_path)
                    yuklenen_videolar = dict(profile.get("yuklenen_videolar", {}))
                    video_sayisi = profile.get("video_sayisi", len(yuklenen_videolar))
                    zaten_yuklu = file_hash in yuklenen_videolar

                    upload_path = raw_path
                    upload_mime = uploaded_file.type or "application/octet-stream"
                    if is_video and os.path.getsize(raw_path) > COMPRESS_THRESHOLD_MB * 1024 * 1024:
                        st.write("Video büyük, Drive ve Gemini için otomatik sıkıştırılıyor...")
                        compressed_path = os.path.join(tmp, "compressed.mp4")
                        upload_path = compress_video(raw_path, compressed_path)
                        upload_mime = "video/mp4"
                        st.write(f"Sıkıştırma tamamlandı: **{round(os.path.getsize(upload_path)/(1024*1024), 1)} MB**")

                    st.write("1/5 Drive’a yedekleniyor...")
                    if zaten_yuklu:
                        safe_name = yuklenen_videolar[file_hash]
                        st.write(f"Bu video daha önce **{safe_name}** olarak kaydedilmiş, tekrar yüklenmedi.")
                    elif os.path.getsize(upload_path) <= MAX_DRIVE_MB * 1024 * 1024:
                        video_sayisi += 1
                        hedef_uzanti = ".mp4" if upload_mime == "video/mp4" else suffix
                        safe_name = f"Video_{video_sayisi}{hedef_uzanti}"
                        try:
                            drive_upload_binary(upload_path, safe_name, "video", upload_mime)
                            yuklenen_videolar[file_hash] = safe_name
                            st.write(f"Video **{safe_name}** adıyla Drive'a yedeklendi.")
                        except Exception as drive_err:
                            video_sayisi -= 1
                            st.warning(f"Drive yedeklemesi atlandı ({drive_err}), analiz devam ediyor.")
                    else:
                        safe_name = f"Video_{video_sayisi + 1}{suffix}"
                        st.warning(f"Sıkıştırma sonrası dosya hâlâ {MAX_DRIVE_MB} MB üstünde; Drive yedeği atlandı.")

                    st.write("2/5 Objektif ses ve perde analizi yapılıyor...")
                    extract_wav(raw_path, wav_path)
                    metrics = analyze_audio(wav_path, chart_path)

                    st.write("3/5 Gemini Mentor videoyu ve hafızayı inceliyor...")
                    ctx = {
                        "is_onboarding": is_onboarding,
                        "plan_suresi": plan_suresi,
                        "tempo": tempo,
                        "mod": mod,
                        "kayit_turu": kayit_turu,
                        "zorluk": zorluk,
                        "oz_puan": oz_puan,
                        "oz_not": oz_not,
                        "aktif_gun": aktif_gun,
                        "profile": profile,
                    }
                    report = analyze_with_gemini(upload_path, is_video, ctx, metrics)

                    # Geçmiş günlerin planını koru, sadece aktif_gun ve sonrasını güncelle
                    eski_plan = {int(d["gun"]): d for d in profile.get("egitim_plani", []) if "gun" in d}
                    yeni_plan_list = report.get("egitim_plani", [])
                    birlesik_plan = []
                    for d in yeni_plan_list:
                        g_no = int(d.get("gun", 0))
                        if not is_onboarding and g_no < aktif_gun and g_no in eski_plan:
                            birlesik_plan.append(eski_plan[g_no])
                        else:
                            birlesik_plan.append(d)
                    birlesik_plan.sort(key=lambda x: int(x.get("gun", 0)))

                    st.write("4/5 Hafıza (profil.json ve gecmis.csv) güncelleniyor...")
                    new_profile = {
                        "baslangic_tarihi": baslangic_tarihi,
                        "plan_suresi": plan_suresi,
                        "tempo": tempo,
                        "aktif_gun": aktif_gun,
                        "oncelikli_3_eksik": report.get("oncelikli_3_eksik", profile.get("oncelikli_3_eksik", [])),
                        "aktif_odak": report.get("aktif_odak_onerisi", profile.get("aktif_odak", "")),
                        "son_durum": report.get("odak_durumu", "DEVAM"),
                        "son_koc_notu": report.get("koc_ozet_notu", ""),
                        "sonraki_gorev": report.get("yarin_gorevi", {}),
                        "egitim_plani": birlesik_plan if birlesik_plan else profile.get("egitim_plani", []),
                        "tikler": profile.get("tikler", {}),
                        "video_sayisi": video_sayisi,
                        "yuklenen_videolar": yuklenen_videolar,
                        "son_guncelleme": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    }
                    try:
                        save_profile(new_profile)
                        st.session_state["profile"] = new_profile
                        append_csv({
                            "tarih": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "gun": aktif_gun,
                            "tur": kayit_turu,
                            "mod": mod,
                            "zorluk": zorluk,
                            "oz_puan": oz_puan,
                            "sure_sn": metrics["sure_sn"],
                            "genel_puan": report.get("genel_puan", 0),
                            "ses_tonu_puan": report.get("ses_tonu_puan", 0),
                            "akicilik_puan": report.get("akicilik_puan", 0),
                            "icerik_puan": report.get("icerik_puan", 0),
                            "beden_dili_puan": report.get("beden_dili_puan", 0),
                            "dolgu_kelime": report.get("dolgu_kelime_sayisi", 0),
                            "ort_perde_hz": metrics["ort_perde_hz"],
                            "perde_std_hz": metrics["perde_std_hz"],
                            "sessizlik_yuzde": metrics["sessizlik_yuzde"],
                        })
                    except Exception as mem_err:
                        st.warning(f"Hafıza dosyası Drive'a yazılamadı ({mem_err}).")

                    st.write("5/5 HTML karne oluşturuluyor...")
                    with open(chart_path, "rb") as cf:
                        chart_b64 = base64.b64encode(cf.read()).decode("utf-8")
                    html_str = build_html_report(f"Gün {aktif_gun} — {kayit_turu}", safe_name, metrics, report, chart_b64)
                    html_path = os.path.join(tmp, f"rapor_gun{aktif_gun}_{stamp}.html")
                    with open(html_path, "w", encoding="utf-8") as hf:
                        hf.write(html_str)
                    try:
                        drive_upload_binary(html_path, f"rapor_gun{aktif_gun}_{stamp}.html", "rapor", "text/html")
                    except Exception as r_err:
                        st.warning(f"HTML karne Drive'a yedeklenemedi ({r_err}), aşağıdan indirebilirsin.")

                    status.update(label="Tamamlandı!", state="complete")

                st.success(f"İşlem tamamlandı! ({safe_name} | Gün {aktif_gun}) — **Plan Durumu: {report.get('odak_durumu','DEVAM')}**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Genel", f"{report.get('genel_puan',0)}/10")
                c2.metric("Ses & Ton", f"{report.get('ses_tonu_puan',0)}/10")
                c3.metric("Akıcılık", f"{report.get('akicilik_puan',0)}/10")
                c4.metric("Dolgu", f"{report.get('dolgu_kelime_sayisi',0)}")

                st.image(chart_path, caption=f"Ort. Frekans: {metrics['ort_perde_hz']} Hz | {metrics['monoton_yorum']} | Sessizlik: %{metrics['sessizlik_yuzde']}")
                st.warning(f"🎯 **Doğal Frekans & Ses Kalınlığı:** {report.get('ses_tonu_ve_frekans_degerlendirmesi','')}")
                st.info(f"🪞 **Öz Değerlendirme Kıyaslaması:** {report.get('oz_degerlendirme_kiyas','')}")
                st.subheader("Sesimi Doğru Kullanıyor muyum?")
                st.write(report.get("ses_kullanimi_ozet", ""))

                st.subheader("Kişiye Özel Egzersiz Reçetesi")
                for ex in report.get("egzersiz_programi", []):
                    with st.expander(f"💪 {ex.get('ad','')} ({ex.get('sure','')})"):
                        st.markdown(f"- **Mantığı:** {ex.get('mantigi','')}")
                        st.markdown(f"- **Nasıl yapılır?** {ex.get('nasil_yapilir','')}")
                        st.markdown(f"- **Set / Tekrar:** {ex.get('tekrar_ve_set','')}")
                        st.markdown(f"- **Sıklık ve Zaman:** {ex.get('siklik_ve_zaman','')}")
                        st.caption(f"⚠️ İpucu: {ex.get('ipucu','')}")

                yg = report.get("yarin_gorevi", {})
                st.success(f"🎬 **Yarınki Görev ({yg.get('sure','60-90 sn')}):** {yg.get('konu','')}\n\n**Başarı Kriteri:** {yg.get('basari_kriteri','')}")

                st.download_button(
                    "📄 Detaylı HTML Karneni İndir",
                    data=html_str.encode("utf-8"),
                    file_name=f"rapor_gun{aktif_gun}_{stamp}.html",
                    mime="text/html",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Hata oluştu: {e}")

# --- SEKME 2: EĞİTİM PLANIM (1–10 GÜN + TİKLEME) ---
with tab_plan:
    plan_list = profile.get("egitim_plani", [])
    if not plan_list:
        st.info("Henüz bir eğitim planı oluşturulmadı. **Video Analiz** sekmesinden ilk teşhis videonu yüklediğinde tüm planın burada görünecek.")
    else:
        aktif_gun_p, _ = get_calendar_day(profile)
        tikler = dict(profile.get("tikler", {}))
        degisti = False

        st.markdown(f"### 📅 {len(plan_list)} Günlük Yol Haritan")
        for gun_item in plan_list:
            g_no = int(gun_item.get("gun", 0))
            egz_list = gun_item.get("egzersizler", [])
            done_count = sum(1 for i in range(len(egz_list)) if tikler.get(f"g{g_no}_e{i}", False))
            if egz_list and done_count == len(egz_list):
                durum_ikon = "✅"
            elif done_count > 0:
                durum_ikon = "🟡"
            else:
                durum_ikon = "⚪"

            etiket = f"{durum_ikon} **Gün {g_no}:** {gun_item.get('baslik', '')} ({gun_item.get('kategori', '')}) — {done_count}/{len(egz_list)}"
            with st.expander(etiket, expanded=(g_no == aktif_gun_p)):
                st.markdown(f"**Hedef:** {gun_item.get('hedef', '')}")
                for i, egz_ad in enumerate(egz_list):
                    tkey = f"g{g_no}_e{i}"
                    eski_val = bool(tikler.get(tkey, False))
                    yeni_val = st.checkbox(egz_ad, value=eski_val, key=f"cb_{tkey}")
                    if yeni_val != eski_val:
                        tikler[tkey] = yeni_val
                        degisti = True

        if degisti:
            profile["tikler"] = tikler
            st.session_state["profile"] = profile
            try:
                save_profile(profile)
                st.toast("İlerlemen Drive'a kaydedildi!", icon="✅")
            except Exception as e:
                st.warning(f"Tikler yerel oturumda güncellendi ama Drive'a yazılamadı: {e}")

# --- SEKME 3: ZİNCİRİ KIRMA ---
with tab_zincir:
    plan_list = profile.get("egitim_plani", [])
    if not plan_list:
        st.info("Zinciri kırma takibi, ilk teşhis videondan sonra başlayacak.")
    else:
        tikler = profile.get("tikler", {})
        gun_durumlari = []
        kategori_ozet = {}

        for gun_item in plan_list:
            g_no = int(gun_item.get("gun", 0))
            kat = gun_item.get("kategori", "Genel")
            egz_list = gun_item.get("egzersizler", [])
            done_c = sum(1 for i in range(len(egz_list)) if tikler.get(f"g{g_no}_e{i}", False))
            tam = bool(egz_list) and done_c == len(egz_list)
            kismi = done_c > 0 and not tam
            gun_durumlari.append((g_no, tam, kismi))

            if kat not in kategori_ozet:
                kategori_ozet[kat] = [0, 0]
            kategori_ozet[kat][0] += done_c
            kategori_ozet[kat][1] += len(egz_list)

        # Ardışık seri (streak) hesabı
        seri = 0
        for _, tam, _ in gun_durumlari:
            if tam:
                seri += 1
            else:
                break

        toplam_tam = sum(1 for _, tam, _ in gun_durumlari if tam)
        c1, c2, c3 = st.columns(3)
        c1.metric("Güncel Seri", f"{seri} Gün")
        c2.metric("Tamamlanan Gün", f"{toplam_tam}/{len(plan_list)}")
        toplam_egz = sum(v[1] for v in kategori_ozet.values())
        yapilan_egz = sum(v[0] for v in kategori_ozet.values())
        yuzde = int((yapilan_egz / toplam_egz) * 100) if toplam_egz else 0
        c3.metric("Genel İlerleme", f"%{yuzde}")

        st.markdown("#### Günlük Zincir")
        serit = " ".join(f"{'✅' if t else ('🟡' if k else '⚪')} G{g}" for g, t, k in gun_durumlari)
        st.markdown(f"**{serit}**")

        st.markdown("#### Kategori Bazlı İlerleme")
        for kat, (yap, top) in kategori_ozet.items():
            oran = yap / top if top else 0.0
            st.markdown(f"**{kat}** — {yap}/{top} egzersiz")
            st.progress(oran)

# -----------------------------
# GELİŞTİRİCİ & SIFIRLAMA ALANI
# -----------------------------
st.divider()
with st.expander("⚙️ Geliştirici & Sıfırlama (Temiz Başlangıç)"):
    st.warning("Bu işlem Drive'daki **tüm test videolarını, raporlarını, profil.json ve gecmis.csv dosyalarını** çöp kutusuna taşır ve uygulamayı **1. Güne** döndürür.")
    onay = st.checkbox("Tüm test verilerimin ve Drive dosyalarımın temizlenmesini onaylıyorum.")
    if st.button("🗑️ Tüm Verileri ve Drive Test Dosyalarını Sıfırla", disabled=not onay, use_container_width=True):
        try:
            with st.spinner("Drive temizleniyor ve sistem sıfırlanıyor..."):
                res = drive_reset_all()
            st.session_state["profile"] = {}
            st.success(f"Tertemiz sıfırlandı! ({res.get('deleted', 0)} dosya çöp kutusuna taşındı.)")
            time.sleep(1)
            st.rerun()
        except Exception as e:
            st.error(f"Sıfırlama hatası: {e}")