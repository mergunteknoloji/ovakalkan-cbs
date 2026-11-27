import folium
from streamlit_folium import st_folium
import os
import json
import urllib.request
from datetime import datetime
import numpy as np
from PIL import Image
import streamlit as st

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_YOLU = os.path.join(BASE_DIR, "yaprak_modeli_seed43.tflite")
BILGI_YOLU = os.path.join(BASE_DIR, "model_bilgisi.json")
VERITABANI_YOLU = os.path.join(BASE_DIR, "bafra_ortak_veritabani.json")
HARITA_HTML_YOLU = os.path.join(BASE_DIR, "bafra_hastalik_haritasi.html")
LOGO_YOLU = os.path.join(BASE_DIR, "logo.png")

MAHALLELER = {
    "Doğanca (Delta Sulak Kuşak)": (41.662, 35.918, 23.5, 88.0, 2.4),
    "Koşu (Delta Kıyı Kuşağı)": (41.685, 35.845, 22.8, 86.0, 1.8),
    "Sarıköy (Batı Delta Kuşağı)": (41.615, 35.782, 24.0, 82.0, 1.2),
    "Altınay (Doğu Delta Kuşağı)": (41.641, 36.012, 21.5, 74.0, 1.5),
    "Karpuzlu (Ova İçi Alüvyal Kuşak)": (41.589, 35.894, 25.2, 79.0, 0.8),
    "İkizpınar (Ova İçi Kuşak)": (41.564, 35.952, 26.0, 76.0, 0.6),
    "Çetinkaya (Kızılırmak Koridoru)": (41.538, 35.861, 24.8, 71.0, 0.5),
    "Kuşçular (Ova İçi Kuşak)": (41.572, 35.831, 23.0, 62.0, 0.4),
    "Kolay (Güney Yamaç Tütün Kuşağı)": (41.442, 35.805, 27.5, 68.0, 0.2),
    "Yörgüç (İç Yamaç Kuşağı)": (41.502, 35.948, 26.8, 64.0, 0.3),
    "Dededağı (Güney Yamaç Kuşağı)": (41.488, 35.882, 25.0, 55.0, 0.2),
}

CIFTCI_REHBERI = {
    "01_Misir_Adi_Pas": {
        "urun": "Mısır", "ad": "Mısır - Adi Pas Hastalığı", "etmen": "Puccinia sorghi",
        "tanimi": "Yaprakta pas renginde, kabarık püstüller oluşur.",
        "iklim_etkisi": "16-25 °C ve çiy/nem koşullarında hızla yayılır.",
        "yapilacaklar": ["Bayrak yaprağına ulaşmadan tarlayı kontrol edin.", "Yağmurlama sulamadan kaçının.", "Potasyum dengesini koruyun."]
    },
    "02_Misir_Gri_Yaprak_Lekesi": {
        "urun": "Mısır", "ad": "Mısır - Gri Yaprak Lekesi", "etmen": "Cercospora zeae-maydis",
        "tanimi": "Damarlara paralel dikdörtgen gri-kahverengi lekeler oluşturur.",
        "iklim_etkisi": "Uzun süreli sis ve %70 üzeri nemde artar.",
        "yapilacaklar": ["Hasat sonrası bulaşık anızları toprağa gömün.", "Ekim nöbeti uygulayın.", "Sıra arası havalanmayı artırın."]
    },
    "03_Misir_Saglikli": {
        "urun": "Mısır", "ad": "Mısır - Sağlıklı Yaprak", "etmen": "Hastalık Yok",
        "tanimi": "Yaprak ayası canlı yeşil ve lekesizdir.",
        "iklim_etkisi": "Mevcut koşullar uygundur; nem %80'i aşarsa gözlemi artırın.",
        "yapilacaklar": ["Mevcut sulama ve gübrelemeye devam edin.", "Yabancı ot temizliği yapın."]
    },
    "04_Misir_Yaprak_Yanikligi": {
        "urun": "Mısır", "ad": "Mısır - Yaprak Yanıklığı", "etmen": "Exserohilum turcicum",
        "tanimi": "Mekik/puro şeklinde büyük yanıklık lekeleri oluşturur.",
        "iklim_etkisi": "Yaprak ıslaklığının 6 saati aştığı nemli koşullarda gelişir.",
        "yapilacaklar": ["Akşam sulamasından kaçının.", "Dayanıklı çeşit tercih edin.", "Püskül döneminde fungisit planlayın."]
    },
    "05_Pirinc_Boyun_Yanikligi": {
        "urun": "Çeltik", "ad": "Çeltik - Boyun Yanıklığı", "etmen": "Pyricularia oryzae",
        "tanimi": "Salkım boynunda kararma/kırılma yaparak başakları boş bırakır.",
        "iklim_etkisi": "Delta kuşağında %85 üzeri nem ve çiyli sabahlarda salgın yapar.",
        "yapilacaklar": ["Aşırı azotlu gübrelemeyi derhal kesin.", "Tava su yönetimini dengeleyin.", "Başaklanma döneminde sistemik fungisit kullanın."]
    },
    "06_Pirinc_Kahverengi_Leke": {
        "urun": "Çeltik", "ad": "Çeltik - Kahverengi Leke", "etmen": "Bipolaris oryzae",
        "tanimi": "Susam tanesi büyüklüğünde, ortası gri, çevresi sarı haleli lekeler oluşturur.",
        "iklim_etkisi": "Yüksek nem ve besince/potasyumca fakir topraklarda görülür.",
        "yapilacaklar": ["Potasyum ve silisyum takviyesi yapın.", "Tavalarda su tazelemesi yapın.", "Sertifikalı tohum kullanın."]
    },
    "07_Pirinc_Saglikli": {
        "urun": "Çeltik", "ad": "Çeltik - Sağlıklı Yaprak", "etmen": "Hastalık Yok",
        "tanimi": "Çeltik yaprağı dik, yeşil ve lekesizdir.",
        "iklim_etkisi": "Nem koşulları şu an risk oluşturmamaktadır.",
        "yapilacaklar": ["Su seviyesini dengeli tutun.", "Aşırı azottan kaçının."]
    },
    "08_Pirinc_Yaprak_Yanikligi": {
        "urun": "Çeltik", "ad": "Çeltik - Bakteriyel Yaprak Yanıklığı", "etmen": "Xanthomonas oryzae",
        "tanimi": "Yaprak uçlarından aşağı sarımsı-beyaz şeritler halinde kuruma yapar.",
        "iklim_etkisi": "Rüzgâr, yağış ve sulama suyu ile %80 üzeri nemde yayılır.",
        "yapilacaklar": ["Bulaşık tavalardan temiz tavalara su geçişini engelleyin.", "Azotlu gübrelemeyi durdurun.", "Bakırlı preparat için uzmana danışın."]
    },
    "09_Tutun_Kahverengi_Leke": {
        "urun": "Tütün", "ad": "Tütün - Kahverengi Leke", "etmen": "Alternaria alternata",
        "tanimi": "Hedef tahtası şeklinde iç içe kahverengi lekeler oluşturur.",
        "iklim_etkisi": "Güney/iç yamaçta çiy ve olgun yapraklarda artar.",
        "yapilacaklar": ["Dip elleri bekletmeden kırın.", "Olgun yaprakların hasadını geciktirmeyin.", "Sıra arası havalanmayı sağlayın."]
    },
    "10_Tutun_Kurbaga_Gozu": {
        "urun": "Tütün", "ad": "Tütün - Kurbağa Gözü Lekesi", "etmen": "Cercospora nicotianae",
        "tanimi": "Kenarı koyu, ortası beyaz/kül rengi kurbağa gözü lekeleri oluşturur.",
        "iklim_etkisi": "26-29 °C ve %65 üzeri nemde alt yapraklardan üstlere tırmanır.",
        "yapilacaklar": ["Lekeli alt yaprakları tarladan çıkarın.", "Kurutma aşamasında yüksek nemden kaçının.", "Fidelikleri temiz toprakla kurun."]
    },
    "11_Tutun_Saglikli": {
        "urun": "Tütün", "ad": "Tütün - Sağlıklı Yaprak", "etmen": "Hastalık Yok",
        "tanimi": "Yaprak ayası temiz ve lekesizdir.",
        "iklim_etkisi": "Güney yamaç mikro-iklimi sağlıklı olgunlaşmayı destekler.",
        "yapilacaklar": ["El kırımlarını zamanında yapın.", "Temiz ekipman kullanın."]
    }
}

st.set_page_config(
    page_title="OvaKalkan CBS — Akıllı Tarım & Risk",
    page_icon=LOGO_YOLU if os.path.exists(LOGO_YOLU) else "🛡️",
    layout="wide",
)

@st.cache_resource
def modeli_yukle():
    with open(BILGI_YOLU, "r", encoding="utf-8") as f:
        bilgi = json.load(f)
    interpreter = Interpreter(model_path=MODEL_YOLU)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details(), interpreter.get_output_details(), bilgi

@st.cache_data(ttl=600)
def meteoroloji_verisi_cek(enlem, boylam, yedek_sic, yedek_nem, yedek_yagis):
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={enlem}&longitude={boylam}"
        f"&current=temperature_2m,relative_humidity_2m,precipitation"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max"
        f"&timezone=Europe%2FIstanbul&forecast_days=7"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "OvaKalkan-Web/1.0"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            veri = json.loads(resp.read().decode("utf-8"))
            anlik = veri.get("current", {})
            sic = round(float(anlik.get("temperature_2m", yedek_sic)), 1)
            nem = round(float(anlik.get("relative_humidity_2m", yedek_nem)), 1)
            yagis = round(float(anlik.get("precipitation", yedek_yagis)), 1)
            daily = veri.get("daily", {})
            tarihler = daily.get("time", [])
            tmax = daily.get("temperature_2m_max", [])
            tmin = daily.get("temperature_2m_min", [])
            rain = daily.get("precipitation_sum", [])
            prob = daily.get("precipitation_probability_max", [])
            tahmin_7g = [{
                "Tarih": tarihler[i],
                "Min (°C)": round(float(tmin[i]), 1) if i < len(tmin) else yedek_sic,
                "Max (°C)": round(float(tmax[i]), 1) if i < len(tmax) else yedek_sic,
                "Yağış (mm)": round(float(rain[i]), 1) if i < len(rain) else yedek_yagis,
                "Yağış İhtimali (%)": int(prob[i]) if i < len(prob) and prob[i] is not None else 0,
            } for i in range(min(7, len(tarihler)))]
            return sic, nem, yagis, tahmin_7g, "Canlı Meteoroloji"
    except Exception:
        tahmin_7g = [{
            "Tarih": f"+{g}. Gün", "Min (°C)": round(yedek_sic - 3.5, 1),
            "Max (°C)": round(yedek_sic + 3.0, 1), "Yağış (mm)": yedek_yagis,
            "Yağış İhtimali (%)": 40 if yedek_yagis > 0.5 else 15
        } for g in range(1, 8)]
        return yedek_sic, yedek_nem, yedek_yagis, tahmin_7g, "Kuşak Ortalaması"

def goruntu_on_isle(pil_img):
    resample = getattr(Image, "Resampling", Image).BILINEAR
    img_rgb = pil_img.convert("RGB").resize((224, 224), resample)
    arr_hwc = np.asarray(img_rgb, dtype=np.float32) / 255.0
    arr_chw = np.transpose(arr_hwc, (2, 0, 1))
    return np.expand_dims(arr_chw, axis=0).astype(np.float32)

def tarimsal_risk_hesapla(sinif_kodu, yz_guven_yuzde, sicaklik_c, nem_yuzde, yagis_mm):
    yagis_katkisi = min(12.0, max(0.0, yagis_mm) * 2.5)
    nem_katkisi = max(0.0, nem_yuzde - 50.0) * 0.35
    if "Saglikli" in sinif_kodu:
        baz = round(max(5.0, (100.0 - yz_guven_yuzde) * 1.5 + nem_katkisi + yagis_katkisi * 0.6), 1)
        return min(65.0, baz), "Sağlıklı / Düşük Risk"
    sic_opt = 1.03 if 20.0 <= sicaklik_c <= 29.5 else 0.93
    risk = round(((0.55 * yz_guven_yuzde + 0.35 * nem_yuzde) * sic_opt) + (yagis_katkisi * 0.8), 1)
    risk = min(99.9, max(1.0, risk))
    if risk >= 85.0:
        return risk, "Yüksek Risk"
    if risk >= 70.0:
        return risk, "Orta-Yüksek Risk"
    return risk, "Orta / Düşük Risk"    

def harita_renk_sec(risk_sev):
    if risk_sev == "Yüksek Risk":
        return "red"
    elif risk_sev == "Orta-Yüksek Risk":
        return "orange"
    elif risk_sev == "Orta / Düşük Risk":
        return "blue"
    else:
        return "green" # Sağlıklı / Düşük Risk

def html_haritayi_guncelle(veriler):
    if not os.path.exists(HARITA_HTML_YOLU):
        return
    with open(HARITA_HTML_YOLU, "r", encoding="utf-8") as f:
        icerik = f.read()
    satirlar = icerik.splitlines()
    for i, satir in enumerate(satirlar):
        if "var veriler =" in satir:
            satirlar[i] = f"  var veriler = {json.dumps(veriler, ensure_ascii=False)};"
            break
    guncel = "\n".join(satirlar)
    eski = '"<b>İklim:</b> " + k.sicaklik_c + " °C | %" + k.nem_yuzde + " Nem<br/>"'
    yeni = '"<b>İklim:</b> " + k.sicaklik_c + " °C | %" + k.nem_yuzde + " Nem | " + (k.yagis_mm || 0) + " mm Yağış<br/>"'
    if eski in guncel:
        guncel = guncel.replace(eski, yeni)
    with open(HARITA_HTML_YOLU, "w", encoding="utf-8") as f:
        f.write(guncel)

if "kayitlar" not in st.session_state:
    if os.path.exists(VERITABANI_YOLU):
        with open(VERITABANI_YOLU, "r", encoding="utf-8") as f:
            st.session_state.kayitlar = json.load(f)
    else:
        st.session_state.kayitlar = []

baslik_sol, baslik_sag = st.columns([0.1, 0.9], vertical_alignment="center")
with baslik_sol:
    if os.path.exists(LOGO_YOLU):
        st.image(LOGO_YOLU, width=70)
    else:
        st.markdown("## 🛡️")
with baslik_sag:
    st.markdown("## OvaKalkan CBS — Akıllı Yaprak Tanı & Risk Haritası")
    st.caption("Bafra Ovası mısır, çeltik ve tütün üretimi için erken uyarı ve karar destek sistemi")

interpreter, girdi_detay, cikti_detay, model_bilgisi = modeli_yukle()
sinif_listesi = model_bilgisi["siniflar"]
guven_esigi = float(model_bilgisi.get("guven_esigi_gecici", 0.70))

sekme1, sekme2 = st.tabs(["📸 Yaprak Tanı & Çiftçi Rehberi", "🗺️ Bafra CBS Haritası & Kayıt Tablosu"])

with sekme1:
    sol, sag = st.columns([1, 1.3], gap="large")
    with sol:
        with st.container(border=True):
            kaynak = st.radio("Görüntü Kaynağı:", ["Galeri / Dosya Seç", "Kamera ile Çek"], horizontal=True)
            dosya = (
                st.file_uploader("Yaprak fotoğrafı seçin", type=["jpg", "jpeg", "png"])
                if kaynak == "Galeri / Dosya Seç"
                else st.camera_input("Yaprağı yakından çekin")
            )
            if dosya is not None:
                pil_img = Image.open(dosya)
                st.image(pil_img, caption="Taranan Yaprak", use_container_width=True)

        with st.container(border=True):
            mahalle = st.selectbox("Mahalle / Kuşak:", list(MAHALLELER.keys()))
            enlem, boylam, y_sic, y_nem, y_yagis = MAHALLELER[mahalle]
            o_sic, o_nem, o_yagis, tahmin_7g, kaynak_adi = meteoroloji_verisi_cek(enlem, boylam, y_sic, y_nem, y_yagis)

            if st.checkbox("🔧 Sıcaklık, nem ve yağışı elle ayarla", value=False):
                c1, c2, c3 = st.columns(3)
                sicaklik_c = c1.slider("Sıcaklık (°C)", 5.0, 40.0, float(y_sic), 0.5)
                nem_yuzde = c2.slider("Nem (%)", 20.0, 100.0, float(y_nem), 1.0)
                yagis_mm = c3.slider("Yağış (mm)", 0.0, 50.0, float(y_yagis), 0.5)
            else:
                sicaklik_c, nem_yuzde, yagis_mm = o_sic, o_nem, o_yagis
                st.caption(f"📡 {kaynak_adi} | 🌡️ {sicaklik_c} °C | 💧 %{nem_yuzde} | 🌧️ {yagis_mm} mm")

            with st.expander("📅 7 Günlük Meteoroloji Tahmini"):
                st.dataframe(tahmin_7g, use_container_width=True, hide_index=True)

    with sag:
        if dosya is None:
            st.info("Sol panelden bir yaprak fotoğrafı yükleyin veya kamerayla çekin.")
        else:
            girdi = goruntu_on_isle(pil_img)
            interpreter.set_tensor(girdi_detay[0]["index"], girdi)
            interpreter.invoke()
            olasiliklar = interpreter.get_tensor(cikti_detay[0]["index"])[0]
            max_idx = int(np.argmax(olasiliklar))
            max_prob = float(olasiliklar[max_idx])
            sinif_kodu = sinif_listesi[max_idx]
            rehber = CIFTCI_REHBERI[sinif_kodu]

            with st.container(border=True):
                if max_prob < guven_esigi:
                    st.warning(f"⚠️ Belirsiz Görüntü - Lütfen yaprağı daha yakından çekin! (Güven: %{max_prob*100:.1f})")
                else:
                    yz_guven = round(max_prob * 100.0, 1)
                    risk_puan, risk_sev = tarimsal_risk_hesapla(sinif_kodu, yz_guven, sicaklik_c, nem_yuzde, yagis_mm)
                    saglikli_mi = "Saglikli" in sinif_kodu

                    st.markdown(f"### {'✅' if saglikli_mi else '🚨'} {rehber['ad']}")
                    m1, m2, m3 = st.columns([1, 1, 1.3])
                    m1.metric("YZ Güveni", f"%{yz_guven}")
                    m2.metric("Risk Puanı", f"%{risk_puan}")
                    m3.metric("Durum", "Sağlıklı" if saglikli_mi else risk_sev)

                    st.markdown(f"**Etmen:** `{rehber['etmen']}`")
                    st.markdown(f"**Belirtiler:** {rehber['tanimi']}")
                    st.markdown(f"**İklim Etkisi:** {rehber['iklim_etkisi']}")
                    st.markdown("**Öneriler / Mücadele Adımları:**")
                    for idx, adim in enumerate(rehber["yapilacaklar"], 1):
                        st.markdown(f"{idx}. {adim}")

                    if not saglikli_mi and (nem_yuzde >= 80.0 or yagis_mm >= 1.0):
                        st.warning(f"💧 Nem (%{nem_yuzde}) ve yağış ({yagis_mm} mm) yayılım riskini artırıyor; bugün yağmurlama sulama yapmayın.")

                    buton_yazi = "✅ Sağlıklı Gözlem Olarak Haritaya Kaydet" if saglikli_mi else "🚨 Uyarı Olarak Ortak Haritaya İşaretle"
                    if st.button(buton_yazi, type="primary", use_container_width=True):
                        yeni_id = f"BFR-{len(st.session_state.kayitlar) + 1:03d}"
                        st.session_state.kayitlar.append({
                            "id": yeni_id,
                            "tarih": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "mahalle": mahalle,
                            "enlem": round(enlem + float(np.random.uniform(-0.003, 0.003)), 4),
                            "boylam": round(boylam + float(np.random.uniform(-0.003, 0.003)), 4),
                            "urun": rehber["urun"],
                            "sinif_kodu": sinif_kodu,
                            "hastalik_adi": rehber["ad"],
                            "yz_guven": yz_guven,
                            "sicaklik_c": sicaklik_c,
                            "nem_yuzde": nem_yuzde,
                            "yagis_mm": yagis_mm,
                            "birlesik_risk": risk_puan,
                            "risk_seviyesi": risk_sev,
                        })
                        try:
                            with open(VERITABANI_YOLU, "w", encoding="utf-8") as f:
                                json.dump(st.session_state.kayitlar, f, ensure_ascii=False, indent=2)
                            html_haritayi_guncelle(st.session_state.kayitlar)
                        except OSError:
                            pass
                        st.success(f"✅ {yeni_id} kaydı meteorolojik verilerle CBS haritasına eklendi!")

with sekme2:
    kayitlar = st.session_state.kayitlar
    st.caption("Harita üzerinde yakınlaştırma yaparken sayfa kaydırması takılırsa harita dışındaki boşluktan veya aşağıdaki kayıt bölümünden aşağı kaydırabilirsiniz.")

    if kayitlar:
        # Haritayı oluştur (Başlangıç noktasını Bafra'ya ortala)
        m = folium.Map(location=[41.5678, 35.9069], zoom_start=11)

        # Kayıtları haritaya ekle
        for k in kayitlar:
            renk = harita_renk_sec(k.get("risk_seviyesi", ""))

            # Bilgi Kutucuğu (Popup) İçeriği
            popup_html = f"""
            <div style="font-family: Arial, sans-serif; width: 250px;">
                <h4 style="margin-top: 0; margin-bottom: 5px;">{k.get('mahalle', '')}</h4>
                <p style="margin: 0; font-size: 13px;"><b>Ürün:</b> {k.get('urun', '')} | <b>Teşhis:</b> {k.get('hastalik_adi', '')} (%{k.get('yz_guven', '')})</p>
                <p style="margin: 0; font-size: 13px;"><b>Meteoroloji:</b> {k.get('sicaklik_c', '')} °C | %{k.get('nem_yuzde', '')} Nem | {k.get('yagis_mm', 0)} mm Yağış</p>
                <p style="margin: 0; font-size: 13px;"><b>Birleşik Risk:</b> %{k.get('birlesik_risk', '')} ({k.get('risk_seviyesi', '')})</p>
                <p style="margin: 0; font-size: 11px; color: gray;">Kayıt ID: {k.get('id', '')}</p>
            </div>
            """

            folium.Marker(
                location=[k.get("enlem", 41.575), k.get("boylam", 35.895)],
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=f"{k.get('urun', '')} - {k.get('hastalik_adi', '')}",
                icon=folium.Icon(color=renk, icon="leaf")
            ).add_to(m)

        # Haritayı Streamlit'te göster
        st_data = st_folium(m, width="100%", height=420)
        st.caption("🟢 Sağlıklı / Düşük Risk  |  🔵 Hastalık - Düşük Yayılım Riski (<%70)  |  🟠 Orta-Yüksek Risk (%70–%84,9)  |  🔴 Yüksek Risk (≥%85)")
    else:
        st.info("Haritada gösterilecek kayıt bulunamadı.")

    st.divider()
    st.subheader(f"📋 Sahadaki Gözlem & Uyarı Kayıtları ({len(kayitlar)} Kayıt)")
    st.dataframe(kayitlar, use_container_width=True, hide_index=True, height=320)