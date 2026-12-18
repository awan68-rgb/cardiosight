"""CardioSight - skrining risiko untuk pasien gagal jantung (Streamlit).

Tanpa akun, tanpa database. Riwayat hanya disimpan di browser pengguna (localStorage).
Model: Random Forest (skenario B, tanpa fitur 'time') dari heart_failure_models.joblib.
"""
import io
import json
import math
import time
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from hf_features import add_fe  # HARUS diimpor sebelum joblib.load (pickle merujuk hf_features.add_fe)

BASE = Path(__file__).parent
st.set_page_config(page_title="CardioSight", page_icon="🫀", layout="wide",
                   initial_sidebar_state="collapsed")

# ----------------------------------------------------------------------------
# Model & konstanta
# ----------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def load_bundle():
    return joblib.load(BASE / "heart_failure_models.joblib")


BUNDLE = load_bundle()
MODEL = BUNDLE["model_B"]
META = BUNDLE["meta"]
FEATS = list(META["features_B"])
THR = float(META["threshold_B"])  # 0.30

# sebaran data latih (desil) untuk menghitung faktor berpengaruh: tiap fitur diganti dengan nilai-nilai
# umum pasien latih, lalu skor pasien dibandingkan dengan rata-rata skor tersebut
GRID = {"age": [45.0, 50.0, 50.0, 55.0, 60.0, 62.0, 65.0, 68.0, 72.0, 81.6],
        "creatinine_phosphokinase": [59.4, 80.2, 121.0, 157.0, 228.2, 321.2, 582.0, 582.0, 897.8, 2192.6],
        "ejection_fraction": [20.0, 25.0, 30.0, 35.0, 35.0, 38.0, 40.0, 45.0, 50.0, 60.0],
        "platelets": [133600.0, 181600.0, 212000.0, 227600.0, 253600.0, 263358.03, 277400.0, 304000.0, 334000.0, 423400.0],
        "serum_creatinine": [0.7, 0.8, 0.9, 1.0, 1.0, 1.1, 1.2, 1.3, 1.83, 2.7],
        "serum_sodium": [130.0, 133.0, 134.0, 136.0, 136.0, 137.0, 138.0, 139.0, 140.0, 144.0],
        "anaemia": [1] * 5 + [0] * 5, "diabetes": [1] * 4 + [0] * 6, "high_blood_pressure": [1] * 4 + [0] * 6,
        "smoking": [1] * 3 + [0] * 7, "sex": [1] * 6 + [0] * 4}

# rentang data latih (untuk peringatan "di luar rentang")
TRAIN_RANGE = {"age": (40, 95), "ejection_fraction": (14, 80), "serum_creatinine": (0.5, 9.4),
               "serum_sodium": (113, 148), "creatinine_phosphokinase": (23, 7861),
               "platelets": (25100, 850000)}

# kolom: key widget, nama fitur, label, satuan, placeholder, bantuan, min, max, bulat?, pesan galat, nama di banner
NUM = [
    dict(k="f_age", f="age", label="Usia", unit="tahun", ph="Contoh: 55", lo=18, hi=110, intg=True,
         help="Usia pasien saat ini, dalam tahun.", err="Isi usia 18 sampai 110 tahun.", name="usia"),
    dict(k="f_ef", f="ejection_fraction", label="Daya pompa (EF)", unit="%", ph="Contoh: 38", lo=1, hi=100,
         intg=False, help="Ejection fraction: persentase darah yang dipompa jantung tiap denyut. "
                          "Biasanya ada di hasil ekokardiografi.", err="Isi angka 1 sampai 100.",
         name="angka daya pompa jantung"),
    dict(k="f_creat", f="serum_creatinine", label="Kreatinin darah", unit="mg/dL", ph="Contoh: 1,2", lo=0.1,
         hi=15, intg=False, help="Penanda fungsi ginjal dari tes darah.", err="Isi angka 0,1 sampai 15.",
         name="angka kreatinin darah"),
    dict(k="f_na", f="serum_sodium", label="Natrium darah", unit="mEq/L", ph="Contoh: 138", lo=100, hi=160,
         intg=False, help="Kadar natrium (sodium) dalam darah.", err="Isi angka 100 sampai 160.",
         name="angka natrium darah"),
    dict(k="f_cpk", f="creatinine_phosphokinase", label="Enzim otot (CPK)", unit="U/L", ph="Contoh: 180", lo=1,
         hi=10000, intg=True, help="Creatinine phosphokinase: enzim yang naik saat otot (termasuk otot jantung) "
                                   "terganggu.", err="Isi angka 1 sampai 10.000.", name="angka enzim otot (CPK)"),
    dict(k="f_plt", f="platelets", label="Trombosit", unit="/µL", ph="Contoh: 250.000", lo=10000, hi=1000000,
         intg=True, help="Jumlah keping darah per mikroliter. Contoh penulisan: 250.000.",
         err="Isi angka 10.000 sampai 1.000.000.", name="angka trombosit"),
]
BIN = [("f_anemia", "anaemia", "Anemia (kurang darah)"),
       ("f_diab", "diabetes", "Diabetes (gula darah tinggi)"),
       ("f_htn", "high_blood_pressure", "Hipertensi (tekanan darah tinggi)"),
       ("f_smoke", "smoking", "Merokok (masih merokok)")]
NICE = {"age": "Usia", "ejection_fraction": "Daya pompa (EF)", "serum_creatinine": "Kreatinin darah",
        "serum_sodium": "Natrium darah", "creatinine_phosphokinase": "Enzim otot (CPK)",
        "platelets": "Trombosit", "anaemia": "Anemia", "diabetes": "Diabetes",
        "high_blood_pressure": "Hipertensi", "smoking": "Merokok", "sex": "Jenis kelamin"}

DEMO = {
    "low": dict(f_age="49", f_sex="Perempuan", f_ef="58", f_creat="0,9", f_na="140", f_cpk="125",
                f_plt="268.000", f_anemia="Tidak", f_diab="Tidak", f_htn="Tidak", f_smoke="Tidak"),
    "high": dict(f_age="77", f_sex="Laki-laki", f_ef="26", f_creat="2,1", f_na="132", f_cpk="340",
                 f_plt="210.000", f_anemia="Ya", f_diab="Ya", f_htn="Ya", f_smoke="Tidak"),
}

STEPS = {
    "low": ("TINDAK LANJUT · RISIKO RENDAH", "Jaga kesehatan jantung", [
        ("Pertahankan kebiasaan sehat", "Makan seimbang, tetap aktif bergerak, dan tidur cukup sesuai anjuran dokter."),
        ("Lanjutkan pemeriksaan rutin", "Ulangi cek EF, kreatinin, dan tekanan darah sesuai jadwal kontrol."),
        ("Perhatikan gejala baru", "Sesak, kaki bengkak, atau cepat lelah sebaiknya disampaikan ke dokter."),
    ]),
    "high": ("TINDAK LANJUT · RISIKO TINGGI", "Bicarakan hasil dengan dokter", [
        ("Hubungi dokter dalam waktu dekat", "Bawa hasil ini dan catatan pemeriksaan terbaru saat konsultasi."),
        ("Jangan ubah obat sendiri", "Jenis dan dosis obat hanya diubah atas arahan dokter."),
        ("Kenali tanda darurat", "Nyeri dada, sesak berat, atau pingsan: segera ke IGD atau hubungi 112."),
    ]),
}

# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("nav", "Beranda")
ss.setdefault("res", None)
ss.setdefault("errors", {})
ss.setdefault("banner", "")
ss.setdefault("pending", False)
ss.setdefault("is_demo", False)
ss.setdefault("to_save", None)
ss.setdefault("saved", set())
ss.setdefault("form_ver", 0)


def parse_num(s, intg):
    """Parse angka gaya Indonesia: titik = ribuan, koma = desimal."""
    s = (s or "").strip().replace(" ", "")
    if not s:
        return "empty"
    if intg:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(".", "").replace(",", ".")
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def validate():
    """Kembalikan (nilai, galat) dari isi form di session_state."""
    vals, errs = {}, {}
    for c in NUM:
        v = parse_num(ss.get(c["k"], ""), c["intg"])
        if v == "empty":
            errs[c["k"]] = "Wajib diisi."
        elif v is None or not (c["lo"] <= v <= c["hi"]):
            errs[c["k"]] = c["err"]
        else:
            vals[c["f"]] = v
    sex = ss.get("f_sex")
    if sex is None:
        errs["f_sex"] = "Pilih salah satu."
    else:
        vals["sex"] = 1 if sex == "Laki-laki" else 0
    for k, f, _ in BIN:
        v = ss.get(k)
        if v is None:
            errs[k] = "Pilih Ya atau Tidak."
        else:
            vals[f] = 1 if v == "Ya" else 0
    return vals, errs


def progress():
    ok = 0
    for c in NUM:
        v = parse_num(ss.get(c["k"], ""), c["intg"])
        ok += int(v not in ("empty", None) and c["lo"] <= v <= c["hi"])
    ok += int(ss.get("f_sex") is not None)
    ok += sum(int(ss.get(k) is not None) for k, _, _ in BIN)
    return ok, len(NUM) + 1 + len(BIN)


def refresh_errors():
    """Tandai galat hanya untuk isian yang masih salah (hilang otomatis saat sudah diperbaiki)."""
    if not ss.errors:
        return
    _, errs = validate()
    ss.errors = {k: v for k, v in errs.items() if k in ss.errors}
    if not ss.errors:
        ss.banner = ""


def banner_text(errs):
    first = None
    for k in ["f_age", "f_sex", "f_ef", "f_creat", "f_na", "f_cpk", "f_plt",
              "f_anemia", "f_diab", "f_htn", "f_smoke"]:
        if k in errs:
            first = k
            break
    names = {c["k"]: c["name"] for c in NUM}
    if first in names:
        t = f"Cek lagi {names[first]}, ya."
    elif first == "f_sex":
        t = "Pilih jenis kelamin, ya."
    else:
        t = "Lengkapi riwayat kesehatan, ya."
    if len(errs) > 1:
        t = t[:-1] + f" ({len(errs) - 1} isian lain juga perlu dicek)."
    return t


def start_calc(demo=False):
    vals, errs = validate()
    ss.errors = errs
    ss.is_demo = demo
    if errs:
        ss.banner = banner_text(errs)
        ss.res = None
        ss.pending = False
    else:
        ss.banner = ""
        ss.vals = vals
        ss.pending = True


def on_submit():
    start_calc(demo=False)


def load_demo(which, goto=True):
    for k, v in DEMO[which].items():
        ss[k] = v
    ss.nav = "Skrining"
    start_calc(demo=True)


def reset_all():
    """Kosongkan seluruh isian dan hasil."""
    for c in NUM:
        ss[c["k"]] = ""
    ss["f_name"] = ""
    ss["f_sex"] = None
    for k, _, _ in BIN:
        ss[k] = None
    ss.res = None
    ss.errors = {}
    ss.banner = ""
    ss.pending = False
    ss.is_demo = False


def go(page):
    ss.nav = page


def predict(vals):
    row = pd.DataFrame([{f: vals[f] for f in FEATS}])[FEATS]
    return float(MODEL.predict_proba(row)[0, 1])


def compute(vals):
    p = predict(vals)
    deltas = []
    for f in FEATS:
        rows = pd.DataFrame([{**vals, f: g} for g in GRID[f]])[FEATS]
        d = p - float(MODEL.predict_proba(rows)[:, 1].mean())
        if abs(d) > 0.004:
            deltas.append((f, d))
    deltas.sort(key=lambda x: -abs(x[1]))
    warn = [NICE[f] for f, (lo, hi) in TRAIN_RANGE.items() if not (lo <= vals[f] <= hi)]
    return dict(rid=uuid.uuid4().hex, p=p, high=p >= THR, top=deltas[:3], warn=warn, vals=vals,
                ts=datetime.now().isoformat(timespec="seconds"), demo=ss.is_demo,
                name=(ss.get("f_name") or "").strip()[:60])


def fmt_val(f, v):
    def n(x, d=0):
        s = f"{x:,.{d}f}"
        return s.replace(",", "X").replace(".", ",").replace("X", ".")
    if f == "age":
        return f"{int(v)} tahun"
    if f == "ejection_fraction":
        return f"{n(v, 0 if float(v).is_integer() else 1)}%"
    if f == "serum_creatinine":
        return f"{n(v, 1)} mg/dL"
    if f == "serum_sodium":
        return f"{n(v, 0)} mEq/L"
    if f == "creatinine_phosphokinase":
        return f"{n(v)} U/L"
    if f == "platelets":
        return f"{n(v)} /µL"
    if f == "sex":
        return "Laki-laki" if v == 1 else "Perempuan"
    return "Ya" if v == 1 else "Tidak"


# ----------------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------------
def make_pdf(res):
    from fpdf import FPDF

    def s(t):
        t = (t.replace("µ", "u").replace("→", "->").replace("–", "-").replace("—", "-").replace("’", "'")
             .replace("“", '"').replace("”", '"'))
        return t.encode("latin-1", "replace").decode("latin-1")

    TEAL, INK, MUTE, LINE, HEAD = (15, 92, 99), (30, 35, 40), (100, 108, 115), (170, 178, 184), (238, 242, 243)
    high = res["high"]
    ACC = (155, 43, 62) if high else (34, 107, 69)
    dt = datetime.fromisoformat(res["ts"])
    rno = "CS-" + dt.strftime("%y%m%d") + "-" + res["rid"][:4].upper()
    L, W = 20, 170
    CL = {"age": "Usia", "sex": "Jenis kelamin", "ejection_fraction": "Fraksi ejeksi (LVEF)", "serum_creatinine": "Kreatinin serum",
          "serum_sodium": "Natrium serum", "creatinine_phosphokinase": "CPK", "platelets": "Trombosit",
          "anaemia": "Anemia", "diabetes": "Diabetes melitus", "high_blood_pressure": "Hipertensi",
          "smoking": "Merokok (saat ini)"}
    v = res["vals"]

    class P(FPDF):
        def footer(self):
            self.set_y(-15)
            self.set_draw_color(*LINE)
            self.line(L, self.get_y(), L + W, self.get_y())
            self.set_y(self.get_y() + 1.5)
            self.set_font("Helvetica", "", 7.5)
            self.set_text_color(*MUTE)
            self.set_x(L)
            self.cell(W - 20, 4, s("Alat bantu skrining, bukan diagnosis. Tidak menggantikan pemeriksaan dan keputusan "
                                   "dokter."))
            self.cell(20, 4, f"Hal {self.page_no()}/{{nb}}", align="R")

    pdf = P(format="A4")
    pdf.alias_nb_pages()
    pdf.set_margins(L, 14, L)
    pdf.set_auto_page_break(True, 20)
    pdf.add_page()

    # ---- kop
    pdf.set_fill_color(*TEAL)
    pdf.rect(L, 14, 12, 12, "F", round_corners=True, corner_radius=2.5)
    cx, cy = L + 6, 19.2
    pdf.set_fill_color(255, 255, 255)
    pdf.ellipse(cx - 3.8, cy - 2.4, 3.8, 3.8, "F")
    pdf.ellipse(cx, cy - 2.4, 3.8, 3.8, "F")
    pdf.polygon([(cx - 3.7, cy - 0.2), (cx + 3.7, cy - 0.2), (cx, cy + 4.6)], style="F")
    pdf.set_draw_color(*TEAL)
    pdf.set_line_width(0.4)
    pts = [(cx - 4.2, cy + 1.6), (cx - 1.8, cy + 1.6), (cx - 0.9, cy - 0.5), (cx + 0.3, cy + 3.3), (cx + 1.4, cy + 0.6),
           (cx + 2, cy + 1.6), (cx + 4.2, cy + 1.6)]
    for p1, p2 in zip(pts, pts[1:]):
        pdf.line(*p1, *p2)
    pdf.set_line_width(0.2)
    pdf.set_xy(L + 15, 13.5)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(*TEAL)
    pdf.cell(90, 7, "CardioSight")
    pdf.set_xy(L + 15, 20.5)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(*MUTE)
    pdf.cell(90, 4.5, "Laporan Skrining Risiko Pasien Gagal Jantung")
    pdf.set_xy(L + W - 60, 14)
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(60, 4.5, "Nomor: " + rno, align="R")
    pdf.set_xy(L + W - 60, 19)
    pdf.cell(60, 4.5, dt.strftime("%d-%m-%Y  %H:%M WIB"), align="R")
    pdf.set_draw_color(*TEAL)
    pdf.set_line_width(0.7)
    pdf.line(L, 29.5, L + W, 29.5)
    pdf.set_line_width(0.2)
    pdf.set_draw_color(*LINE)
    pdf.line(L, 30.7, L + W, 30.7)
    pdf.set_y(35)

    if res["demo"]:
        pdf.set_text_color(238, 240, 242)
        pdf.set_font("Helvetica", "B", 54)
        with pdf.rotation(angle=35, x=105, y=170):
            pdf.text(38, 175, "CONTOH HASIL")

    def title(t):
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(*TEAL)
        pdf.cell(0, 5.5, s(t.upper()), new_x="LMARGIN", new_y="NEXT")

    def row(cells, widths, bold=(), head=False, h=6.0, colors=None, aligns=None):
        for i, (t, w) in enumerate(zip(cells, widths)):
            pdf.set_font("Helvetica", "B" if (head or i in bold) else "", 8 if head else 9)
            pdf.set_text_color(*((colors or {}).get(i, INK)))
            if head:
                pdf.set_draw_color(*INK)
                pdf.set_text_color(*MUTE)
            else:
                pdf.set_draw_color(*LINE)
            pdf.cell(w, h, s(str(t).upper() if head else str(t)), border="TB" if head else "B",
                     align=(aligns or {}).get(i, "L"))
        pdf.ln(h)

    # ---- identitas + hasil (grid 4 kolom: 38/47/38/47)
    cw = [38, 47, 38, 47]
    title("Identitas")
    row(["Nama pasien", res.get("name") or ("Contoh (bukan pasien)" if res["demo"] else "-"), "Tanggal / jam",
         dt.strftime("%d-%m-%Y  %H:%M")], cw, bold=(1, 3))

    title("Hasil skrining")
    pct = round(res["p"] * 100)
    row(["Skor model", f"{pct}%", "Kategori", "RISIKO TINGGI" if high else "RISIKO RENDAH"], cw, bold=(1, 3),
        colors={1: ACC, 3: ACC}, h=7.2)
    row(["Ambang risiko tinggi", f"{round(THR * 100)}%", "Target model", "Kematian selama pemantauan"], cw)
    yb = pdf.get_y() + 3
    pdf.set_fill_color(*HEAD)
    pdf.rect(L, yb, W, 1.8, "F")
    pdf.set_fill_color(*ACC)
    pdf.rect(L, yb, max(W * res["p"], 1.5), 1.8, "F")
    pdf.set_draw_color(*INK)
    pdf.set_line_width(0.35)
    pdf.line(L + W * THR, yb - 1.2, L + W * THR, yb + 3)
    pdf.set_line_width(0.2)
    pdf.set_y(yb + 3.5)
    pdf.set_font("Helvetica", "I", 7.8)
    pdf.set_text_color(*MUTE)
    pdf.multi_cell(W, 3.8, s("Garis vertikal = ambang 30%. Skor keluaran model pada pasien gagal jantung terdiagnosis; "
                             "belum dikalibrasi, bukan probabilitas individual dan bukan diagnosis."),
                   new_x="LMARGIN", new_y="NEXT")

    # ---- data pemeriksaan + faktor (kolom sejajar dengan grid di atas: 85/38/47)
    title("Data pemeriksaan dan pengaruh pada skor")
    row(["Parameter", "Hasil", "Pengaruh pada skor"], [85, 38, 47], head=True, h=6)
    inf = dict(res["top"])
    for f in ["age", "sex", "ejection_fraction", "serum_creatinine", "serum_sodium", "creatinine_phosphokinase",
              "platelets", "anaemia", "diabetes", "high_blood_pressure", "smoking"]:
        if f in inf:
            lab, c = ("Menaikkan skor", (155, 43, 62)) if inf[f] > 0 else ("Menurunkan skor", (34, 107, 69))
        else:
            lab, c = "-", MUTE
        row([CL[f], fmt_val(f, v[f]), lab], [85, 38, 47], bold=(1,) + ((2,) if f in inf else ()), colors={2: c}, h=5.6)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(*MUTE)
    pdf.cell(0, 5, "Pengaruh: tiga faktor teratas dibandingkan dengan sebaran pasien pada data latih model.",
             new_x="LMARGIN", new_y="NEXT")
    if res["warn"]:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(122, 74, 18)
        pdf.multi_cell(W, 4.4, s("Perhatian: di luar rentang data pelatihan model, hasil kurang dapat diandalkan: "
                                 + ", ".join(res["warn"]) + "."), new_x="LMARGIN", new_y="NEXT")

    # ---- tindak lanjut
    key = "high" if high else "low"
    title("Catatan untuk pasien: " + STEPS[key][1])
    ys = pdf.get_y()
    for i, (t, d) in enumerate(STEPS[key][2], 1):
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*INK)
        pdf.set_x(L)
        pdf.cell(6, 5, f"{i}.")
        pdf.cell(0, 5, s(t), new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(L + 6)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(*MUTE)
        pdf.multi_cell(W - 76, 4.2, s(d), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(0.3)

    # ---- tanda tangan (di kanan langkah)
    ye = pdf.get_y()
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(*MUTE)
    pdf.set_xy(L + W - 60, ys + 1)
    pdf.cell(60, 4.5, "Ditinjau oleh dokter:", align="C")
    pdf.set_draw_color(*INK)
    pdf.line(L + W - 60, ys + 19, L + W, ys + 19)
    pdf.set_xy(L + W - 60, ys + 20)
    pdf.cell(60, 4.5, "Nama dan tanda tangan", align="C")
    pdf.set_y(max(ye, ys + 26))
    return bytes(pdf.output())


# ----------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------
_SV = 'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
LOCK = f'<svg width="14" height="14" {_SV} style="vertical-align:-2px;margin-right:6px"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>'
ICON_ALERT = f'<svg width="30" height="30" {_SV}><circle cx="12" cy="12" r="10"/><path d="M12 7v6M12 16.5v.01"/></svg>'
ICON_PULSE = f'<svg width="30" height="30" {_SV}><path d="M3 12h4l2-5 4 10 2-5h6"/></svg>'

LOGO = ('<svg width="34" height="34" viewBox="0 0 34 34" fill="none"><rect width="34" height="34" rx="10" '
        'fill="#0F5C63"/><path d="M17 26.5s-8.5-5.2-8.5-11.3C8.5 12 10.8 10 13.4 10c1.7 0 3 .9 3.6 2.2.6-1.3 '
        '1.9-2.2 3.6-2.2 2.6 0 4.9 2 4.9 5.2 0 6.1-8.5 11.3-8.5 11.3z" fill="#2BA3A0"/><path d="M9.5 17.5h4l1.6-3.2 '
        '2.4 6 1.8-4.3 1.3 1.5h4" stroke="#fff" stroke-width="1.7" stroke-linecap="round" '
        'stroke-linejoin="round"/></svg>')

ECG = """<svg viewBox="0 0 420 300" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:440px;display:block;margin:auto">
<defs><pattern id="g" width="30" height="30" patternUnits="userSpaceOnUse"><path d="M30 0H0V30" fill="none" stroke="#fff" stroke-opacity=".08"/></pattern></defs>
<rect width="420" height="300" rx="22" fill="url(#g)"/>
<circle class="orbit" cx="210" cy="150" r="112" fill="none" stroke="#9FE3DC" stroke-opacity=".45" stroke-dasharray="5 7" stroke-width="1.5"/>
<circle cx="210" cy="150" r="78" fill="#fff" fill-opacity=".05"/>
<polyline class="ecg-line" pathLength="100" points="20,152 110,152 134,152 150,110 172,206 196,70 222,226 244,152 270,152 400,152" fill="none" stroke="#BDF2EC" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="400" cy="152" r="7" fill="#fff"/><circle class="ring" cx="400" cy="152" r="14" fill="#fff" fill-opacity=".18"/>
<g class="plus" stroke="#9FE3DC" stroke-opacity=".7" stroke-width="2" stroke-linecap="round"><path d="M60 50v14M53 57h14"/><path d="M356 232v14M349 239h14"/><path d="M342 52v10M337 57h10"/></g></svg>"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--teal:#0F5C63;--teal2:#2BA3A0;--tint:#E3F2F0;--bg:#F6F8FA;--ink:#1C2B33;--mute:#5E7078;--line:#E1E8EC;
--okbg:#E7F4EC;--ok:#226B45;--okbar:#3D8F5E;--hibg:#FBECEC;--hi:#9B2B3E;--hibar:#D04A5C}
html,body,[class*="st-"],.stApp,button,input,textarea{font-family:'Plus Jakarta Sans',system-ui,sans-serif!important}
.stApp{background:var(--bg);color:var(--ink)}
#MainMenu,header[data-testid="stHeader"],footer,[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"]{display:none!important}
[data-testid="stMainBlockContainer"]{max-width:1140px;padding:0 22px 48px!important}
[data-testid="stVerticalBlock"]{gap:.9rem}
html{scroll-behavior:smooth}
h1,h2,h3{letter-spacing:-.02em}
a,a:hover,a:visited{text-decoration:none!important}

/* topbar */
.st-key-topbar{background:#fff;border:1px solid var(--line);border-radius:0 0 18px 18px;margin:0 0 22px;padding:12px 20px}
.st-key-topbar [data-testid="stHorizontalBlock"]{align-items:center;gap:8px}
.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:19px;color:var(--teal)}
.privpill{display:inline-flex;gap:6px;align-items:center;border:1px solid var(--line);background:#fff;color:var(--teal);
 border-radius:999px;padding:7px 14px;font-size:13px;font-weight:600;white-space:nowrap;float:right}
.st-key-nav{display:flex;justify-content:center}
.st-key-nav [role="radiogroup"]{gap:6px;flex-wrap:nowrap}
.st-key-nav [data-testid="stRadioOption"]{margin:0!important;padding:8px 18px;border-radius:999px;cursor:pointer;color:var(--mute);font-weight:600}
.st-key-nav [data-testid="stRadioOption"]>div:first-of-type>div:first-child{display:none!important}
.st-key-nav [data-testid="stRadioOption"][data-selected="true"]{background:var(--tint);color:var(--teal)}
.st-key-nav [data-testid="stRadioOption"] p{font-size:15px!important;font-weight:600!important}

/* tombol */
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button{border-radius:12px;font-weight:700;
 padding:.65rem 1.3rem;min-height:46px;border:1px solid var(--line);background:#fff;color:var(--teal);transition:.15s}
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--teal)!important;color:#fff!important;border-color:var(--teal)!important}
button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:#0C4A50!important}
.stButton button:hover,.stDownloadButton button:hover{border-color:var(--teal2);color:var(--teal)}
.stButton button p,.stDownloadButton button p{font-weight:700}
a.abtn,a.chip{text-decoration:none!important}
a.abtn{display:inline-flex;align-items:center;justify-content:center;gap:6px;border-radius:12px;font-weight:700;padding:.7rem 1.3rem;
 border:1px solid var(--line);background:#fff;color:var(--teal)!important;font-size:15px}
a.abtn.fill{background:var(--teal);color:#fff!important;border-color:var(--teal)}
a.abtn.wide{width:100%}
a.chip{display:inline-block;padding:7px 18px;border-radius:999px;background:#fff;border:1px solid var(--line);color:var(--teal)!important;font-weight:700;font-size:14px;margin-right:8px}

/* hero */
.st-key-hero{background:#115F66;border-radius:24px;padding:46px 44px;color:#fff;overflow:hidden;
 background-image:radial-gradient(circle at 85% 20%,rgba(43,163,160,.35),transparent 55%)}
.st-key-hero [data-testid="stHorizontalBlock"]{align-items:center}
.eyebrow{font-size:12.5px;font-weight:700;letter-spacing:.14em;color:#8FD9D3}
.hero-t{font-size:clamp(34px,5vw,54px);line-height:1.08;font-weight:800;margin:.4rem 0 1rem;color:#fff}
.hero-t span{color:#B8EDE6}
.hero-s{font-size:17px;line-height:1.55;color:#D4ECEA;max-width:520px;margin-bottom:.4rem}
.st-key-hero button[data-testid="stBaseButton-primary"]{background:#fff!important;color:var(--teal)!important;border-color:#fff!important}
.st-key-hero button[data-testid="stBaseButton-secondary"]{background:transparent!important;color:#fff!important;border:1.5px solid rgba(255,255,255,.65)!important}
.st-key-herobtns{gap:12px!important;flex-wrap:wrap;margin-top:18px}

/* kartu */
.sec-eyebrow{font-size:12.5px;font-weight:700;letter-spacing:.14em;color:var(--teal2);margin-top:14px}
.sec-t{font-size:30px;font-weight:800;margin:.15rem 0 .6rem;color:var(--ink)}
.card3{background:#fff;border:1px solid var(--line);border-radius:18px;padding:24px;height:100%;min-height:190px}
.card3 .num{width:38px;height:38px;border-radius:11px;background:var(--tint);color:var(--teal);font-weight:800;display:flex;align-items:center;justify-content:center;margin-bottom:14px}
.card3 h4{margin:0 0 6px;font-size:18px;font-weight:700}
.card3 p{margin:0;color:var(--mute);font-size:15px;line-height:1.55}
.band{background:var(--tint);border-radius:20px;padding:28px 32px}
.band h3{margin:0 0 4px;font-size:22px;font-weight:800;color:var(--teal)}
.band p{margin:0;color:var(--mute)}
.footband{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 20px;text-align:center;color:var(--mute);font-size:14px;font-weight:500;margin-top:8px}

/* panduan */
.center{text-align:center}
.guide{background:#fff;border:1px solid var(--line);border-radius:22px;padding:22px;max-width:820px;margin:0 auto}
.gstep{display:flex;gap:16px;background:var(--tint);border-radius:16px;padding:20px;margin-bottom:12px}
.gstep .n{flex:0 0 40px;height:40px;border-radius:12px;background:#fff;color:var(--teal);font-weight:800;display:flex;align-items:center;justify-content:center}
.gstep h4{margin:0 0 4px;font-size:17px;font-weight:700}
.gstep p{margin:0;color:#46606a;font-size:15px;line-height:1.55}

/* skrining */
.demo{background:var(--tint);border-radius:16px;padding:16px 20px;margin-bottom:4px}
.demo .eyebrow{color:var(--teal)}
.demo p{margin:2px 0 0;color:#3E5961;font-size:14.5px}
.st-key-demobtns{gap:10px!important;flex-wrap:wrap}
.pillnum{font-size:12.5px;font-weight:700;letter-spacing:.14em;color:var(--teal2)}
.h2{font-size:26px;font-weight:800;margin:.1rem 0 .3rem}
.hint{color:var(--mute);font-size:14px}
.st-key-formcard{background:#fff;border:1px solid var(--line);border-radius:20px;padding:24px}
.st-key-formcard [data-testid="stForm"]{border:0;padding:0}
.fsec{font-size:12.5px;font-weight:700;letter-spacing:.12em;color:var(--teal2);text-transform:uppercase;margin:12px 0 2px;padding-top:10px;border-top:1px solid var(--line)}
.fsec.first{border-top:0;margin-top:0;padding-top:0}
[data-testid="stTextInput"] label p,[data-testid="stSelectbox"] label p,[data-testid="stWidgetLabel"] p{font-weight:600;font-size:14.5px;color:var(--ink)}
[data-testid="stTextInput"] input{border-radius:12px;padding:.7rem 4.4rem .7rem .9rem;background:#fff;font-size:15.5px}
[data-testid="stTextInputRootElement"],[data-testid="stSelectbox"] [data-baseweb="select"]>div{border-radius:12px;border:1px solid #CBD6DC!important;background:#fff}
[data-testid="stTextInputRootElement"]:focus-within{border-color:var(--teal2)!important;box-shadow:0 0 0 3px rgba(43,163,160,.18)}
.ferr{color:var(--hi);font-size:13px;font-weight:600;margin:-6px 0 4px}
.errbanner{background:var(--hibg);border:1px solid #F0C4CA;color:var(--hi);border-radius:12px;padding:12px 16px;font-weight:700;margin-bottom:8px;display:flex;gap:10px;align-items:center}
.errbanner b{display:inline-flex;width:22px;height:22px;border-radius:50%;background:var(--hi);color:#fff;align-items:center;justify-content:center;font-size:13px}
.formnote{color:var(--mute);font-size:13px;text-align:center;margin-top:6px}
.scope{background:#FFF7E6;border:1px solid #F1DDA8;color:#6B5316;border-radius:12px;padding:10px 14px;font-size:13.5px;margin:6px 0 10px}

/* kartu hasil */
.emptycard{background:#fff;border:1.5px dashed #C9D6DB;border-radius:20px;padding:42px 24px;text-align:center}
.emptycard h4{margin:10px 0 4px;font-size:18px;font-weight:700}
.emptycard p{margin:0;color:var(--mute);font-size:14.5px}
.spin{width:38px;height:38px;border-radius:50%;border:4px solid var(--tint);border-top-color:var(--teal);margin:0 auto 6px;animation:sp .8s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
.st-key-rescard{background:#fff;border:1px solid var(--line);border-radius:22px;overflow:hidden;padding:0}
.st-key-rescard [data-testid="stVerticalBlock"]{gap:.5rem}
.rtop{padding:24px 26px 22px}
.rtop.low{background:var(--okbg);color:var(--ok)}
.rtop.high{background:var(--hibg);color:var(--hi)}
.rbadge{display:inline-flex;gap:6px;align-items:center;font-weight:700;font-size:14px;background:rgba(255,255,255,.65);padding:5px 12px;border-radius:999px}
.rtag{float:right;font-size:11px;font-weight:700;letter-spacing:.1em;padding:5px 10px;border-radius:999px;border:1px dashed currentColor;opacity:.85}
.rpct{font-size:64px;font-weight:800;line-height:1;margin:16px 0 2px;letter-spacing:-.03em}
.rlab{font-size:14px;font-weight:600;opacity:.85}
.rbar{height:10px;background:rgba(255,255,255,.7);border-radius:99px;margin:16px 0 4px;overflow:hidden}
.rbar i{display:block;height:100%;border-radius:99px}
.low .rbar i{background:var(--okbar)}.high .rbar i{background:var(--hibar)}
.rscale{display:flex;justify-content:space-between;font-size:12px;opacity:.75;font-weight:600}
.rdesc{margin-top:12px;font-size:15px;line-height:1.5;color:var(--ink)}
.rbody{padding:20px 26px 6px}
.rbody h5{margin:0 0 10px;font-size:15.5px;font-weight:700}
.fac{display:flex;align-items:center;gap:12px;padding:11px 0;border-top:1px solid var(--line)}
.fac .ar{width:30px;height:30px;border-radius:9px;display:flex;align-items:center;justify-content:center;font-weight:800;flex:0 0 30px}
.fac .ar.up{background:var(--hibg);color:var(--hi)}.fac .ar.dn{background:var(--okbg);color:var(--ok)}
.fac .nm{font-weight:600;font-size:15px}.fac .vl{color:var(--mute);font-size:13.5px}
.fac .dir{margin-left:auto;font-size:13.5px;font-weight:700}
.fac .dir.up{color:var(--hi)}.fac .dir.dn{color:var(--ok)}
.fcap{color:var(--mute);font-size:12.5px;margin:6px 0 12px}
.rnote{background:#FBF4E4;border:1px solid #F0E2B8;color:#6B5316;border-radius:12px;padding:12px 14px;font-size:14px;margin:6px 0 8px}
.rwarn{background:#FFF1E6;border:1px solid #F5CFA8;color:#7A4A12;border-radius:12px;padding:10px 14px;font-size:13.5px;margin:6px 0}
.rpad{padding:0 26px}
.st-key-rescard .stButton,.st-key-rescard .stDownloadButton{padding:0}
.st-key-resbtns{padding:6px 26px 22px;gap:10px!important;flex-wrap:wrap}
.st-key-resbtns>*{flex:1 1 150px}
.st-key-resbtns button{width:100%}
.fup{background:#fff;border:1px solid var(--line);border-radius:22px;padding:24px 26px}
.fup .eyebrow{color:var(--teal2)}
.fup h3{margin:.2rem 0 .8rem;font-size:22px;font-weight:800}
.fstep{display:flex;gap:14px;padding:12px 0;border-top:1px solid var(--line)}
.fstep .n{flex:0 0 32px;height:32px;border-radius:10px;background:var(--tint);color:var(--teal);font-weight:800;display:flex;align-items:center;justify-content:center;font-size:14px}
.fstep b{display:block;font-size:15.5px}.fstep span{color:var(--mute);font-size:14.5px;line-height:1.5}
.pulse{height:22px;margin:6px 0 0;opacity:.9}
.hist-h{display:flex;align-items:center;justify-content:space-between;margin-top:6px}
.hist-h .t{font-size:20px;font-weight:800}
.hist-h .l{color:var(--mute);font-size:13px;font-weight:600}
.st-key-hist iframe{border:0;width:100%}


/* ===== animasi & interaksi ===== */
@property --n{syntax:'<integer>';initial-value:0;inherits:false}
@keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes popIn{from{opacity:0;transform:scale(.95) translateY(8px)}to{opacity:1;transform:none}}
@keyframes barfill{from{width:0}}
@keyframes drawl{0%{stroke-dashoffset:100}55%,100%{stroke-dashoffset:0}}
@keyframes floaty{0%,100%{transform:translateY(0)}50%{transform:translateY(-7px)}}
@keyframes ringp{0%{transform:scale(.6);opacity:.9}100%{transform:scale(1.9);opacity:0}}
@keyframes spin360{to{transform:rotate(360deg)}}
@keyframes cnt{from{--n:0}}
@keyframes slideR{from{opacity:0;transform:translateX(-12px)}to{opacity:1;transform:none}}
.ecg-line{stroke-dasharray:100;stroke-dashoffset:100;animation:drawl 3.6s ease-in-out infinite}
.ring{transform-box:fill-box;transform-origin:center;animation:ringp 1.8s ease-out infinite}
.plus{animation:floaty 4s ease-in-out infinite}
.orbit{transform-box:fill-box;transform-origin:center;animation:spin360 40s linear infinite}
.st-key-hero,.demo,.st-key-formcard,.guide,.band,.footband,.fup{animation:fadeUp .55s cubic-bezier(.2,.7,.2,1) both}
.st-key-formcard{animation-delay:.05s}
.emptycard{animation:popIn .4s ease both}
.st-key-rescard{animation:popIn .5s cubic-bezier(.2,.7,.2,1) both}
[data-testid="stColumn"]:nth-child(1) .card3{animation:fadeUp .55s .05s both}
[data-testid="stColumn"]:nth-child(2) .card3{animation:fadeUp .55s .15s both}
[data-testid="stColumn"]:nth-child(3) .card3{animation:fadeUp .55s .25s both}
.gstep{animation:slideR .5s ease both}.gstep:nth-child(2){animation-delay:.08s}.gstep:nth-child(3){animation-delay:.16s}.gstep:nth-child(4){animation-delay:.24s}
.fac{animation:slideR .45s ease both}.fac:nth-of-type(1){animation-delay:.35s}.fac:nth-of-type(2){animation-delay:.45s}.fac:nth-of-type(3){animation-delay:.55s}
.rbar i{animation:barfill 1s .15s cubic-bezier(.2,.8,.2,1) both}
.rpct{counter-reset:n var(--n);animation:cnt 1s .1s cubic-bezier(.2,.8,.2,1) both}
.rpct::after{content:counter(n) "%"}
.rbadge{animation:popIn .4s .1s both}
.spin{animation:spin360 .8s linear infinite}
.card3,.gstep,.fac,.it{transition:transform .2s ease,box-shadow .2s ease,background .2s ease,border-color .2s ease}
.card3:hover{transform:translateY(-5px);box-shadow:0 14px 30px rgba(15,92,99,.12);border-color:#BFE0DC}
.card3:hover .num{background:var(--teal);color:#fff}
.card3 .num{transition:.2s}
.gstep:hover{transform:translateX(4px);background:#D9EEEB}
.fac:hover{background:#F6FAFA}
.stButton button,.stDownloadButton button,a.abtn,a.chip{transition:transform .15s ease,box-shadow .15s ease,background .15s ease,border-color .15s ease,color .15s ease}
.stButton button:hover,.stDownloadButton button:hover,a.abtn:hover,a.chip:hover{transform:translateY(-2px);box-shadow:0 8px 18px rgba(15,92,99,.16)}
.stButton button:active,.stDownloadButton button:active,a.abtn:active,a.chip:active{transform:translateY(0) scale(.97);box-shadow:none}
a.chip:hover{background:var(--tint);border-color:var(--teal2)}
a.abtn.fill:hover{background:#0C4A50}
a.abtn:not(.fill):hover{border-color:var(--teal2);background:#F3FAF9}
.st-key-nav [data-testid="stRadioOption"]{transition:background .2s,color .2s,transform .15s}
.st-key-nav [data-testid="stRadioOption"]:hover{background:#EEF6F5;color:var(--teal)}
.st-key-nav [data-testid="stRadioOption"]:active{transform:scale(.95)}
[data-testid="stTextInputRootElement"],[data-testid="stSelectbox"] [data-baseweb="select"]>div{transition:border-color .2s,box-shadow .2s,background .2s}
[data-testid="stTextInputRootElement"]:hover{border-color:var(--teal2)!important}
button[data-testid^="stBaseButton-segmented"]{transition:.15s}
.privpill{transition:.2s}.privpill:hover{background:var(--tint)}
.prog{margin:0 0 12px}
.prog .pl{display:flex;justify-content:space-between;font-size:13px;font-weight:600;color:var(--mute);margin-bottom:6px}
.prog .pl b{color:var(--teal)}
.prog .pb{height:8px;background:var(--tint);border-radius:99px;overflow:hidden}
.prog .pb i{display:block;height:100%;background:linear-gradient(90deg,var(--teal2),var(--teal));border-radius:99px;animation:barfill .6s ease both;transition:width .4s}
.prog.done .pl b{color:var(--ok)}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important;scroll-behavior:auto!important}.ecg-line{stroke-dashoffset:0}}

@media (max-width:768px){
 [data-testid="stMainBlockContainer"]{padding:0 16px 40px!important}
 .st-key-topbar{margin:0 0 16px;padding:10px 14px}
 .st-key-topbar [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important}
 .st-key-topbar [data-testid="stColumn"]{flex:0 0 auto!important;width:auto!important;min-width:0!important}
 .st-key-topbar [data-testid="stColumn"]:nth-child(1){order:1;flex:1 1 50%!important}
 .st-key-topbar [data-testid="stColumn"]:nth-child(3){order:2}
 .st-key-topbar [data-testid="stColumn"]:nth-child(2){order:3;flex:1 1 100%!important;width:100%!important}
 .privpill{font-size:12px;padding:6px 10px}
 .st-key-nav [data-testid="stRadioOption"]{padding:7px 14px}
 .st-key-hero{padding:30px 22px;border-radius:20px}
 .rpct{font-size:54px}
 .st-key-formcard{padding:18px}
 .sec-t{font-size:25px}
}
</style>
"""

OVERRIDE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html,body,[class*="st-"],.stApp,button,input,textarea{font-family:'IBM Plex Sans',system-ui,sans-serif!important}
body,.stApp{font-variant-numeric:tabular-nums}
@keyframes fadeUp{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@keyframes popIn{from{opacity:0;transform:scale(.985)}to{opacity:1;transform:none}}
h1,h2,h3{letter-spacing:-.01em}
/* topbar */
.st-key-topbar{border-radius:10px;margin:12px 0 18px;padding:8px 18px}
.brand{font-weight:700;font-size:18px;letter-spacing:-.01em}
.privpill{border-radius:6px;background:var(--tint);border-color:transparent;font-weight:600;font-size:12.5px;padding:6px 11px}
.st-key-nav [data-testid="stRadioOption"]{border-radius:0;padding:12px 16px;background:transparent!important;border-bottom:2px solid transparent;margin:0 4px!important}
.st-key-nav [data-testid="stRadioOption"][data-selected="true"]{border-bottom-color:var(--teal);color:var(--teal)}
.st-key-nav [data-testid="stRadioOption"]:hover{background:transparent!important;color:var(--teal)}
.st-key-nav [role="radiogroup"]{gap:2px}
/* tombol */
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button,a.abtn{border-radius:8px;min-height:42px;padding:.5rem 1.1rem;font-weight:600;font-size:14.5px}
.stButton button p,.stDownloadButton button p{font-weight:600}
.stButton button:hover,.stDownloadButton button:hover,a.abtn:hover,a.chip:hover{transform:none;box-shadow:none;border-color:var(--teal)}
.stButton button:active,.stDownloadButton button:active,a.abtn:active{transform:scale(.985)}
a.chip{border-radius:6px;padding:6px 14px;font-size:13px}
.chips{display:none;margin:2px 0 6px}
/* hero */
.st-key-hero{border-radius:12px;padding:38px 40px;background:#0F5C63;background-image:none}
.hero-t{font-size:clamp(30px,4vw,44px);font-weight:700;line-height:1.12;letter-spacing:-.02em}
.hero-s{font-size:16px;max-width:500px}
.eyebrow,.pillnum,.sec-eyebrow,.fsec{letter-spacing:.1em;font-weight:600;font-size:12px}
.sec-t{font-size:24px;font-weight:700}
.h2{font-size:22px;font-weight:700}
/* kartu */
.card3{border-radius:10px;padding:20px;border:1px solid var(--line);border-top:3px solid var(--teal2);min-height:0}
.card3 .num{background:none;width:auto;height:auto;color:var(--teal2);font-size:13px;letter-spacing:.08em;margin-bottom:8px;justify-content:flex-start;font-weight:600}
.card3:hover{transform:none;box-shadow:none;border-color:var(--teal2)}
.card3:hover .num{background:none;color:var(--teal)}
.card3 h4{font-size:17px;font-weight:600}
.band{border-radius:10px;background:#fff;border:1px solid var(--line);border-left:4px solid var(--teal2);padding:20px 24px}
.band h3{font-size:19px;font-weight:700}
.footband{background:none;border:0;border-top:1px solid var(--line);border-radius:0;padding:14px 0 0;margin-top:14px}
.guide{border-radius:10px;padding:16px}
.gstep{border-radius:8px;background:#F3F8F8;border-left:3px solid var(--teal2);padding:16px 18px}
.gstep:hover{transform:none;background:#EBF4F3}
.gstep .n{border-radius:6px;background:#fff;border:1px solid var(--line);height:34px;flex-basis:34px;font-weight:600}
/* demo toolbar */
.st-key-demo{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.demolab{display:block;font-weight:600;font-size:14px;color:var(--teal);margin-right:8px;white-space:nowrap;line-height:36px}
.st-key-demobtns [data-testid="stMarkdownContainer"]{margin:0!important;padding:0!important}
.st-key-demo .stButton button{min-height:36px;padding:.25rem .9rem;font-size:13.5px}
.st-key-demo [data-testid="stMarkdownContainer"] p{margin:0}
/* form */
.st-key-formcard{border-radius:10px;padding:20px}
.scope{border-radius:8px;font-size:13px}
.prog .pb,.prog .pb i{border-radius:2px;height:6px}
[data-testid="stTextInputRootElement"],[data-testid="stSelectbox"] [data-baseweb="select"]>div{border-radius:8px!important}
[data-testid="stTextInput"] input{padding-top:.6rem;padding-bottom:.6rem}
.errbanner{border-radius:8px}
.errbanner b{border-radius:50%}
/* hasil */
.emptycard{border-radius:10px;border:1px dashed #C4D2D8;padding:34px 20px}
.eico{width:52px;height:52px;border-radius:10px;background:var(--tint);color:var(--teal);display:flex;align-items:center;justify-content:center;margin:0 auto 6px}
.eico.bad{background:var(--hibg);color:var(--hi)}
.st-key-rescard{border-radius:10px}
.rtop{padding:20px 22px 18px;border-left:5px solid var(--okbar)}
.rtop.high{border-left-color:var(--hibar)}
.rpct{font-size:54px;font-weight:600;letter-spacing:-.03em;margin:12px 0 0}
.rbadge,.rtag{border-radius:4px}
.rbar,.rbar i{border-radius:2px}.rbar{height:8px}
.fac .ar{border-radius:6px}
.rnote,.rwarn{border-radius:8px}
.fup{border-radius:10px;padding:20px 22px}
.fup h3{font-size:20px;font-weight:700}
.fstep .n{border-radius:6px;background:#fff;border:1px solid var(--line)}
.pulse{display:none}
.hist-h .t{font-size:18px;font-weight:700}
.card3{min-height:200px}
.st-key-exband{background:#fff;border:1px solid var(--line);border-left:4px solid var(--teal2);border-radius:10px;padding:16px 22px}
.st-key-exband .band{background:none;border:0;padding:0}
@media (min-width:769px){.brand,.privpill{position:relative;top:-8px}}
.privpill{float:none;display:inline-flex}
.st-key-topbar [data-testid="stColumn"]:nth-child(3) [data-testid="stElementContainer"],.st-key-topbar [data-testid="stColumn"]:nth-child(3) [data-testid="stMarkdownContainer"]{width:100%;display:flex;justify-content:flex-end}
.st-key-exband{padding:18px 22px 22px}
.st-key-exband .band p{margin:0 0 2px}
@media (max-width:768px){.st-key-topbar [data-testid="stColumn"]:nth-child(1){flex:1 1 auto!important}.privpill{font-size:11.5px;padding:5px 9px}.brand{font-size:17px}}
@media (max-width:900px){.chips{display:block}}
@media (max-width:768px){.st-key-hero{padding:26px 20px}.st-key-topbar{margin:8px 0 14px}.st-key-nav [data-testid="stRadioOption"]{padding:9px 12px}}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(OVERRIDE, unsafe_allow_html=True)

# CSS dinamis: satuan di dalam kolom input + tanda galat
dyn = []
for c in NUM:
    unit = c["unit"].replace("µ", "\\00B5")
    dyn.append(f'.st-key-{c["k"]} [data-testid="stTextInputRootElement"]{{position:relative}}'
               f'.st-key-{c["k"]} [data-testid="stTextInputRootElement"]::after{{content:"{unit}";position:absolute;right:14px;top:50%;'
               f'transform:translateY(-50%);color:#6B7C85;font-size:13px;font-weight:600;pointer-events:none}}')
for k in ss.errors:
    dyn.append(f'.st-key-{k} [data-testid="stTextInputRootElement"],.st-key-{k} [data-baseweb="select"]>div{{border-color:#D04A5C!important;'
               f'background:#FFF6F6!important}}')
st.markdown("<style>" + "".join(dyn) + "</style>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Topbar
# ----------------------------------------------------------------------------
with st.container(key="topbar"):
    c1, c2, c3 = st.columns([1.3, 2.2, 1.3], vertical_alignment="center")
    c1.markdown(f'<div class="brand">{LOGO}<span>CardioSight</span></div>', unsafe_allow_html=True)
    with c2:
        st.radio("Menu", ["Beranda", "Skrining", "Panduan"], key="nav", horizontal=True,
                 label_visibility="collapsed")
    c3.markdown('<span class="privpill">' + LOCK + 'Privat, tanpa akun</span>', unsafe_allow_html=True)

page = ss.nav


# ----------------------------------------------------------------------------
# Halaman
# ----------------------------------------------------------------------------
def page_home():
    with st.container(key="hero"):
        a, b = st.columns([1.15, 1], vertical_alignment="center", gap="large")
        with a:
            st.markdown('<div class="eyebrow">SKRINING KESEHATAN JANTUNG</div>'
                        '<div class="hero-t">Pantau risiko<br><span>pasien gagal jantung.</span></div>'
                        '<div class="hero-s">Untuk pasien yang sudah terdiagnosis gagal jantung. Gunakan hasil '
                        'pemeriksaan rutin untuk memperkirakan risiko kematian selama pemantauan.</div>',
                        unsafe_allow_html=True)
            with st.container(horizontal=True, key="herobtns"):
                st.button("Mulai skrining", type="primary", on_click=go, args=("Skrining",), key="h1")
                st.button("Baca panduan", on_click=go, args=("Panduan",), key="h2")
        b.markdown(ECG, unsafe_allow_html=True)

    st.markdown('<div class="sec-eyebrow">SEBELUM MULAI</div><div class="sec-t">Kenali cara kerja skrining</div>',
                unsafe_allow_html=True)
    cards = [("01", "Data yang dibutuhkan", "Usia, jenis kelamin, hasil lab (EF, kreatinin, natrium, CPK, trombosit), "
                                              "dan riwayat kesehatan. Ada di catatan pemeriksaan rutin."),
             ("02", "Arti hasil skrining", "Hasil berupa skor risiko rendah atau tinggi beserta faktor yang paling "
                                            "berpengaruh. Ini bukan diagnosis."),
             ("03", "Privasi data", "Tanpa akun dan tanpa nama. Data tidak disimpan di server; riwayat hanya ada di "
                                    "perangkat Anda.")]
    cols = st.columns(3, gap="medium")
    for col, (n, t, d) in zip(cols, cards):
        col.markdown(f'<div class="card3"><div class="num">{n}</div><h4>{t}</h4><p>{d}</p></div>',
                     unsafe_allow_html=True)
    st.write("")
    with st.container(key="exband"):
        a, b = st.columns([2, 1], vertical_alignment="center")
        a.markdown('<div class="band"><h3>Ingin lihat contohnya dulu?</h3><p>Lihat tampilan hasil dengan data '
                   'contoh, tanpa mengisi apa pun.</p></div>', unsafe_allow_html=True)
        b.button("Lihat contoh hasil", type="primary", on_click=load_demo, args=("low",), key="h3")
    st.markdown('<div class="footband">' + LOCK + 'Alat bantu skrining, bukan diagnosis. Data tidak disimpan di server.</div>',
                unsafe_allow_html=True)


def page_guide():
    st.markdown('<div class="center"><div class="sec-eyebrow">PANDUAN SKRINING</div>'
                '<div class="sec-t">Cara pakai skrining</div>'
                '<div class="hint" style="margin-bottom:18px">Siapkan data, coba skenario, dan pahami arti hasil '
                'skrining.</div></div>', unsafe_allow_html=True)
    items = [("01", "Siapkan catatan pemeriksaan",
              "Ambil hasil lab terbaru (kreatinin, natrium, CPK, trombosit), hasil ekokardiografi (EF), serta "
              "riwayat anemia, diabetes, hipertensi, dan kebiasaan merokok."),
             ("02", "Coba skenario contoh",
              "Di halaman Skrining, pilih “Risiko rendah” atau “Risiko tinggi” untuk melihat bentuk hasil dengan "
              "data contoh sebelum mengisi data sendiri."),
             ("03", "Apa arti persentase risiko?",
              "Angka adalah skor dari model yang dipelajari dari 299 pasien gagal jantung. Skor 30% ke atas "
              "ditandai risiko tinggi. Angka ini bukan peluang pasti pada satu orang dan tidak menunjukkan risiko "
              "pada jangka waktu tertentu."),
             ("04", "Baca hasil dengan bijak",
              "Skrining ini hanya untuk pasien yang sudah terdiagnosis gagal jantung dan bukan pengganti "
              "dokter. Bawa hasilnya ke konsultasi, jangan mengubah obat sendiri.")]
    html = "".join(f'<div class="gstep"><div class="n">{n}</div><div><h4>{t}</h4><p>{d}</p></div></div>'
                   for n, t, d in items)
    st.markdown(f'<div class="guide">{html}</div>', unsafe_allow_html=True)
    st.write("")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        with st.container(horizontal=True, horizontal_alignment="center", key="gbtns"):
            st.button("Mulai skrining", type="primary", on_click=go, args=("Skrining",), key="g1")
            st.button("Lihat contoh hasil", on_click=load_demo, args=("low",), key="g2")


def hist_html(item, scroll=False):
    return """<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;font-family:'IBM Plex Sans',system-ui,sans-serif;color:#1C2B33;background:transparent}
.empty{background:#fff;border:1.5px dashed #C9D6DB;border-radius:10px;padding:26px 18px;text-align:center}
.empty b{display:block;font-size:16px;margin-bottom:4px}.empty span{color:#5E7078;font-size:14px}
.it{display:flex;align-items:center;gap:12px;background:#fff;border:1px solid #E1E8EC;border-radius:8px;padding:12px 14px;margin-bottom:8px}
.dot{width:12px;height:12px;border-radius:50%;flex:0 0 12px}.lo{background:#3D8F5E}.hi{background:#D04A5C}
.t{font-weight:700;font-size:15px}.s{color:#5E7078;font-size:12.5px;margin-top:2px}
.tag{font-size:10.5px;font-weight:700;letter-spacing:.08em;border:1px dashed #9AB;border-radius:99px;padding:1px 7px;margin-left:6px;color:#5E7078}
.del{margin-left:auto;border:0;background:#F3F6F8;border-radius:6px;width:36px;height:36px;cursor:pointer;color:#5E7078;display:flex;align-items:center;justify-content:center}
.del:hover{background:#FBECEC;color:#9B2B3E}
.cf{background:#fff;border:1px solid #E1E8EC;border-radius:10px;padding:20px}
.cf .k{font-size:11.5px;letter-spacing:.14em;font-weight:700;color:#2BA3A0}.cf h4{margin:4px 0;font-size:18px}.cf p{margin:0 0 14px;color:#5E7078;font-size:14px;line-height:1.5}
.row{display:flex;gap:10px}.row button{flex:1;border-radius:8px;padding:11px;font-weight:700;font-size:14px;cursor:pointer;font-family:inherit}
.b1{background:#fff;border:1px solid #CBD6DC;color:#0F5C63}.b2{background:#B3263F;border:1px solid #B3263F;color:#fff}
</style></head><body><div id="app"></div><script>
var KEY='cardiosight_history', INC=__ITEM__, ok=true, askId=null;
function load(){try{return JSON.parse(localStorage.getItem(KEY)||'[]')}catch(e){ok=false;return []}}
function store(a){try{localStorage.setItem(KEY,JSON.stringify(a))}catch(e){ok=false}}
if(INC){var a=load();if(!a.some(function(x){return x.id===INC.id})){a.unshift(INC);store(a.slice(0,50));}}
function fit(){try{window.frameElement.style.height=(document.body.scrollHeight+4)+'px'}catch(e){}}
function fmt(ts){try{return new Date(ts).toLocaleString('id-ID',{day:'numeric',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit'})}catch(e){return ts}}
function render(){
  var a=load(),el=document.getElementById('app');
  if(!ok){el.innerHTML='<div class="empty"><b>Riwayat tidak tersedia</b><span>Browser ini memblokir penyimpanan lokal.</span></div>';fit();return;}
  if(askId){var it=a.filter(function(x){return x.id===askId})[0];
    if(it){el.innerHTML='<div class="cf"><div class="k">RIWAYAT LOKAL</div><h4>Hapus hasil ini?</h4><p>'+(it.demo?'Contoh ':'')+(it.high?'risiko tinggi':'risiko rendah')+' ('+it.pct+'%) akan dihapus dari riwayat. Tindakan ini tidak bisa dibatalkan.</p><div class="row"><button class="b1" onclick="askId=null;render()">Batal</button><button class="b2" onclick="doDel()">Hapus hasil</button></div></div>';fit();return;}
    askId=null;}
  if(!a.length){el.innerHTML='<div class="empty"><b>Belum ada hasil tersimpan</b><span>Hasil yang Anda simpan akan muncul di sini.</span></div>';fit();return;}
  el.innerHTML=a.map(function(x){return '<div class="it"><span class="dot '+(x.high?'hi':'lo')+'"></span><div><div class="t">'+(x.high?'Risiko tinggi':'Risiko rendah')+' · '+x.pct+'%'+(x.demo?'<span class="tag">CONTOH</span>':'')+'</div><div class="s">'+fmt(x.ts)+'</div></div><button class="del" title="Hapus" onclick="askId=\\''+x.id+'\\';render()"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14M10 11v6M14 11v6"/></svg></button></div>'}).join('');
  fit();}
function doDel(){var a=load().filter(function(x){return x.id!==askId});store(a);askId=null;render();}
window.addEventListener('storage',function(){render()});
render();try{new ResizeObserver(fit).observe(document.body)}catch(e){}
if(__SCROLL__){setTimeout(function(){try{var p=window.parent;if(p.innerWidth<=900){p.document.getElementById('hasil').scrollIntoView({behavior:'smooth',block:'start'})}}catch(e){}},300)}
</script></body></html>""".replace("__ITEM__", json.dumps(item).replace("</", "<\\/") if item else "null").replace(
        "__SCROLL__", "true" if scroll else "false")


def queue_save():
    r = ss.res
    ss.to_save = dict(id=r["rid"], ts=r["ts"], high=bool(r["high"]), pct=round(r["p"] * 100), demo=bool(r["demo"]))
    ss.saved.add(r["rid"])
    st.toast("Tersimpan di perangkat ini", icon="✅")


def result_card(r):
    high = r["high"]
    cls = "high" if high else "low"
    pct = round(r["p"] * 100)
    desc = ("Skor model berada di atas batas risiko tinggi. Hasil ini perlu ditinjau bersama dokter."
            if high else "Skor model berada di bawah batas risiko tinggi. Tetap pantau kondisi dan kontrol rutin.")
    fac = ""
    for f, d in r["top"]:
        up = d > 0
        fac += (f'<div class="fac"><div class="ar {"up" if up else "dn"}">{"↑" if up else "↓"}</div>'
                f'<div><div class="nm">{NICE[f]}</div><div class="vl">{fmt_val(f, r["vals"][f])}</div></div>'
                f'<div class="dir {"up" if up else "dn"}">{"Menaikkan" if up else "Menurunkan"}</div></div>')
    if not fac:
        fac = '<div class="fac"><div class="vl">Tidak ada faktor yang menonjol dibanding pasien umum pada data latih.</div></div>'
    warn = ""
    if r["warn"]:
        warn = (f'<div class="rpad"><div class="rwarn">Angka berikut di luar rentang data pelatihan model: '
                f'{", ".join(r["warn"])}. Hasil kurang dapat diandalkan.</div></div>')
    note = ("Jadwalkan konsultasi dengan dokter untuk meninjau hasil ini." if high
            else "Bicarakan hasil ini dengan dokter saat pemeriksaan rutin.")
    tag = '<span class="rtag">CONTOH HASIL</span>' if r["demo"] else ""
    st.markdown(
        f'<div class="rtop {cls}">{tag}<span class="rbadge">● Risiko {"tinggi" if high else "rendah"}</span>'
        f'<div class="rpct" style="--n:{pct}" aria-label="{pct}%"></div><div class="rlab">perkiraan risiko</div>'
        f'<div class="rbar"><i style="width:{max(pct, 2)}%"></i></div>'
        f'<div class="rscale"><span>0%</span><span>100%</span></div><div class="rdesc">{desc}</div></div>'
        f'<div class="rbody"><h5>3 faktor yang paling berpengaruh</h5>{fac}'
        f'<div class="fcap">Dibandingkan dengan sebaran pasien pada data latih. Skor model, bukan peluang pasti '
        f'pada satu orang.</div></div>{warn}'
        f'<div class="rpad"><div class="rnote">{note}</div></div>', unsafe_allow_html=True)


def page_screen():
    # ---- bagian atas: demo
    st.markdown('<div id="demo"></div>', unsafe_allow_html=True)
    with st.container(key="demo"):
        with st.container(horizontal=True, vertical_alignment="center", key="demobtns"):
            st.markdown('<span class="demolab">Coba dengan data contoh</span>', unsafe_allow_html=True)
            st.button("Risiko rendah", on_click=load_demo, args=("low",), key="d1")
            st.button("Risiko tinggi", on_click=load_demo, args=("high",), key="d2")
    st.markdown('<div class="chips"><a class="chip" href="#hasil">Hasil</a><a class="chip" href="#riwayat">Riwayat</a></div>',
                unsafe_allow_html=True)

    refresh_errors()
    left, right = st.columns([1.08, 1], gap="large")

    # ---- kiri: form
    with left:
        st.markdown('<div id="form"></div><div class="pillnum">01 / DATA PEMERIKSAAN</div>'
                    '<div class="h2">Isi data pemeriksaan</div>', unsafe_allow_html=True)
        if ss.banner:
            st.markdown(f'<div class="errbanner"><b>!</b>{ss.banner}</div>'
                        f'<a class="abtn" href="#demo">Kembali ke pilihan contoh ↑</a>', unsafe_allow_html=True)
        with st.container(key="formcard"):
            n_ok, n_all = progress()
            st.markdown(f'<div class="prog{" done" if n_ok == n_all else ""}"><div class="pl"><span>Kelengkapan data</span>'
                        f'<b>{n_ok} dari {n_all} terisi</b></div><div class="pb"><i style="width:{n_ok / n_all * 100:.0f}%"></i>'
                        f'</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="scope">Khusus pasien yang <b>sudah terdiagnosis gagal jantung</b>. '
                        'Nama tidak wajib.</div>', unsafe_allow_html=True)
            with st.container(key="formbody"):
                def err(k):
                    if k in ss.errors:
                        st.markdown(f'<div class="ferr">{ss.errors[k]}</div>', unsafe_allow_html=True)

                def num(c):
                    st.text_input(c["label"], key=c["k"], placeholder=c["ph"], help=c["help"])
                    err(c["k"])

                st.markdown('<div class="fsec first">Data diri</div>', unsafe_allow_html=True)
                st.text_input("Nama (opsional)", key="f_name", placeholder="Boleh dikosongkan", max_chars=60,
                              help="Hanya dicetak di file PDF agar jelas hasil ini milik siapa. Tidak disimpan di "
                                   "server maupun di riwayat perangkat.")
                a, b = st.columns(2)
                with a:
                    num(NUM[0])
                with b:
                    st.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan"], index=None, key="f_sex",
                                 placeholder="Pilih",
                                 help="Jenis kelamin saat lahir, sesuai data model.")
                    err("f_sex")
                st.markdown('<div class="fsec">Hasil lab</div>', unsafe_allow_html=True)
                for i in range(1, 6, 2):
                    a, b = st.columns(2)
                    with a:
                        num(NUM[i])
                    with b:
                        if i + 1 < len(NUM):
                            num(NUM[i + 1])
                st.markdown('<div class="fsec">Riwayat</div>', unsafe_allow_html=True)
                for i in range(0, 4, 2):
                    a, b = st.columns(2)
                    for col, (k, f, lab) in zip((a, b), BIN[i:i + 2]):
                        with col:
                            st.markdown(f'<div style="font-weight:600;font-size:14.5px;margin-bottom:4px">{lab}</div>',
                                        unsafe_allow_html=True)
                            st.segmented_control(lab, ["Ya", "Tidak"], key=k, label_visibility="collapsed")
                            err(k)
                st.button("Hitung Risiko →", type="primary", use_container_width=True, on_click=on_submit,
                          key="calc")
                st.button("Kosongkan semua isian", on_click=reset_all, key="reset", use_container_width=True)
                st.markdown('<div class="formnote">Hasil adalah perkiraan, bukan diagnosis.</div>',
                            unsafe_allow_html=True)

    # ---- kanan: hasil
    with right:
        st.markdown('<div id="hasil"></div><div class="pillnum">02 / HASIL SKRINING</div>'
                    '<div class="h2">Hasil skrining</div>', unsafe_allow_html=True)
        slot = st.empty()
        if ss.pending:
            slot.markdown('<div class="emptycard"><div class="spin"></div><h4>Menghitung risiko…</h4>'
                          '<p>Hasil skrining akan segera ditampilkan.</p></div>', unsafe_allow_html=True)
            time.sleep(0.6)
            ss.res = compute(ss.vals)
            ss.pending = False
            ss.scroll = True
            st.rerun()
        r = ss.res
        if ss.errors:
            slot.markdown('<div class="emptycard"><div class="eico bad">' + ICON_ALERT + '</div><h4>Belum ada hasil</h4>'
                          '<p>Perbaiki data yang ditandai, lalu pilih Hitung Risiko.</p></div>',
                          unsafe_allow_html=True)
        elif r is None:
            slot.markdown('<div class="emptycard"><div class="eico">' + ICON_PULSE + '</div><h4>Belum ada hasil</h4>'
                          '<p>Lengkapi formulir, lalu pilih Hitung Risiko. Perkiraan Anda akan muncul di sini.</p>'
                          '</div>', unsafe_allow_html=True)
        else:
            slot.empty()
            st.markdown('<a class="abtn wide fill" href="#tindak">Langkah berikutnya ↓</a>', unsafe_allow_html=True)
            with st.container(key="rescard"):
                result_card(r)
                with st.container(horizontal=True, key="resbtns"):
                    st.download_button("Unduh hasil", data=make_pdf(r), file_name="hasil-skrining-cardiosight.pdf",
                                       mime="application/pdf", key="dl")
                    done = r["rid"] in ss.saved
                    st.button("Tersimpan ✓" if done else "Simpan di perangkat ini", on_click=queue_save,
                              disabled=done, key="sv", type="primary")
            st.markdown('<a class="abtn wide" href="#form">Ubah data</a>', unsafe_allow_html=True)
            eb, title, steps = STEPS["high" if r["high"] else "low"]
            body = "".join(f'<div class="fstep"><div class="n">{i + 1:02d}</div><div><b>{t}</b><span>{d}</span></div></div>'
                           for i, (t, d) in enumerate(steps))
            st.markdown(f'<div id="tindak"></div><div class="fup"><div class="eyebrow">{eb}</div><h3>{title}</h3>{body}</div>',
                        unsafe_allow_html=True)
            st.markdown('<a class="abtn wide" href="#demo">Coba skenario lain</a>', unsafe_allow_html=True)

        st.markdown(
            '<div class="pulse"><svg width="100%" height="22" viewBox="0 0 400 22" preserveAspectRatio="none">'
            '<polyline points="0,11 150,11 162,4 174,18 186,2 198,11 400,11" fill="none" stroke="#B9D9D6" '
            'stroke-width="1.6" stroke-linejoin="round"/></svg></div>'
            '<div id="riwayat"></div><div class="hist-h"><span class="t">Riwayat lokal</span>'
            '<span class="l">' + LOCK + 'Hanya tersimpan di perangkat Anda</span></div>', unsafe_allow_html=True)
        item = ss.to_save
        ss.to_save = None
        scroll = bool(ss.pop("scroll", False))
        with st.container(key="hist"):
            st.iframe(hist_html(item, scroll), height="content")

    st.markdown('<div style="text-align:center;margin-top:14px"><a class="abtn" href="#demo">Kembali ke menu ↑</a></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="footband">' + LOCK + 'Alat bantu skrining, bukan diagnosis. Data tidak disimpan di server.</div>',
                unsafe_allow_html=True)


if page == "Beranda":
    page_home()
elif page == "Panduan":
    page_guide()
else:
    page_screen()