import math
import re
from secrets import token_hex
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from preprocess_tokopedia import preprocess_text


RAW_DATA_PATH = APP_DIR / "produk_tokopedia_labeled_all.xlsx"
PREPROCESSED_DATA_PATH = APP_DIR / "produk_tokopedia_labeled_all_preprocessed.xlsx"

TOP_K_CANDIDATES = 35
TOP_K_DISPLAY = 10
MAX_SESSIONS_PER_RESPONDENT = 5
FIXED_WEIGHTS = {"similarity": 0.7, "sold": 0.1, "rating": 0.2}

RESPONSE_HEADERS = [
    "submitted_at_utc",
    "session_id",
    "respondent_id",
    "session_number",
    "query",
    "system_rank",
    "display_order",
    "product_id",
    "product_name",
    "category_name",
    "price",
    "sold_count",
    "product_rating",
    "cosine_similarity",
    "final_score",
    "relevance_rating",
    "relevance_grade",
    "ndcg_at_10",
    "average_relevance_top10_percent",
    "candidate_k",
    "weight_similarity",
    "weight_sold",
    "weight_rating",
]
RESPONDENT_HEADERS = ["respondent_id", "respondent_name", "registered_at_utc"]


@st.cache_data(show_spinner="Memuat database produk...")
def load_products():
    if PREPROCESSED_DATA_PATH.exists():
        products = pd.read_excel(PREPROCESSED_DATA_PATH)
    elif RAW_DATA_PATH.exists():
        products = pd.read_excel(RAW_DATA_PATH)
    else:
        raise FileNotFoundError(
            "File produk tidak ditemukan. Pastikan workbook data berada di folder aplikasi."
        )

    if "product_name" not in products.columns and "name" in products.columns:
        products = products.rename(columns={"name": "product_name"})
    if "id" not in products.columns:
        products.insert(0, "id", range(1, len(products) + 1))

    required = {
        "id",
        "product_name",
        "price",
        "category_name",
        "sold_count",
        "rating",
    }
    missing = sorted(required - set(products.columns))
    if missing:
        raise ValueError("Kolom database tidak ditemukan: " + ", ".join(missing))

    if "clean_text" not in products.columns:
        products["clean_text"] = products["product_name"].fillna("").map(preprocess_text)
    else:
        missing_text = products["clean_text"].isna() | products["clean_text"].eq("")
        if missing_text.any():
            products.loc[missing_text, "clean_text"] = (
                products.loc[missing_text, "product_name"].fillna("").map(preprocess_text)
            )

    for column in ("price", "sold_count", "rating"):
        products[column] = pd.to_numeric(products[column], errors="coerce").fillna(0)
    products["id"] = pd.to_numeric(products["id"], errors="coerce").fillna(0).astype(int)
    products["product_name"] = products["product_name"].fillna("").astype(str)
    products["category_name"] = products["category_name"].fillna("").astype(str)
    products["clean_text"] = products["clean_text"].fillna("").astype(str)

    return products[
        [
            "id",
            "product_name",
            "price",
            "category_name",
            "sold_count",
            "rating",
            "clean_text",
        ]
    ].copy()


@st.cache_resource(show_spinner="Menyiapkan model rekomendasi...")
def build_model(products):
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(products["clean_text"])
    return vectorizer, tfidf_matrix


def recommend_for_query(query, products, vectorizer, tfidf_matrix):
    clean_query = preprocess_text(query)
    if not clean_query.strip():
        return pd.DataFrame(), True

    query_vector = vectorizer.transform([clean_query])
    if query_vector.nnz == 0:
        return pd.DataFrame(), True

    similarities = cosine_similarity(query_vector, tfidf_matrix).ravel()
    candidate_count = min(TOP_K_CANDIDATES, len(products))
    candidate_indexes = similarities.argsort()[-candidate_count:][::-1]
    candidates = products.iloc[candidate_indexes].copy()
    candidates["similarity"] = similarities[candidate_indexes]

    scaler = MinMaxScaler()
    candidates[["rating_norm", "sold_norm"]] = scaler.fit_transform(
        candidates[["rating", "sold_count"]]
    )
    candidates["final_score"] = (
        FIXED_WEIGHTS["similarity"] * candidates["similarity"]
        + FIXED_WEIGHTS["sold"] * candidates["sold_norm"]
        + FIXED_WEIGHTS["rating"] * candidates["rating_norm"]
    )

    candidates = candidates.sort_values(
        "final_score", ascending=False, kind="mergesort"
    ).reset_index(drop=True)
    return candidates.head(TOP_K_DISPLAY).copy(), False


def calculate_ndcg_at_10(ratings):
    """ratings must be in original system-rank order, on the 1-5 scale."""
    grades = [int(value) - 1 for value in ratings]
    if not grades:
        return None

    def dcg(values):
        return sum(
            (2**grade - 1) / math.log2(position + 1)
            for position, grade in enumerate(values, start=1)
        )

    actual_dcg = dcg(grades[:TOP_K_DISPLAY])
    ideal_dcg = dcg(sorted(grades, reverse=True)[:TOP_K_DISPLAY])
    if ideal_dcg == 0:
        return None
    return actual_dcg / ideal_dcg


def calculate_average_relevance_percent(ratings):
    if not ratings:
        return None
    return sum((int(value) - 1) / 4 for value in ratings) / len(ratings) * 100


def has_google_sheets_secrets():
    try:
        return bool(
            st.secrets["google_sheets"]["spreadsheet_id"]
            and st.secrets["gcp_service_account"]["client_email"]
        )
    except Exception:
        return False


def _get_or_create_worksheet(spreadsheet, title, headers, rows):
    import gspread

    try:
        worksheet = spreadsheet.worksheet(title)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=title,
            rows=str(rows),
            cols=str(len(headers)),
        )

    current_headers = worksheet.row_values(1)
    if not current_headers:
        worksheet.append_row(headers, value_input_option="RAW")
    elif current_headers != headers:
        raise RuntimeError(
            f"Header tab {title!r} tidak sesuai. Buat tab kosong bernama {title!r} "
            "atau samakan kolomnya dengan README_DEPLOY.md."
        )
    elif worksheet.row_count < rows:
        worksheet.add_rows(rows - worksheet.row_count)
    return worksheet


@st.cache_resource(show_spinner=False)
def get_survey_worksheets():
    import gspread
    from google.oauth2.service_account import Credentials

    service_account_info = dict(st.secrets["gcp_service_account"])
    credentials = Credentials.from_service_account_info(
        service_account_info,
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    client = gspread.authorize(credentials)
    spreadsheet_id = st.secrets["google_sheets"]["spreadsheet_id"]
    spreadsheet = client.open_by_key(spreadsheet_id)
    google_sheets_config = st.secrets["google_sheets"]
    responses_name = google_sheets_config.get("worksheet_name", "Responses")
    respondents_name = google_sheets_config.get(
        "respondents_worksheet_name", "Respondents"
    )
    responses = _get_or_create_worksheet(
        spreadsheet, responses_name, RESPONSE_HEADERS, rows=100_000
    )
    respondents = _get_or_create_worksheet(
        spreadsheet, respondents_name, RESPONDENT_HEADERS, rows=10_000
    )
    return responses, respondents


def count_completed_sessions(worksheet, respondent_id):
    records = worksheet.get_all_records()
    session_ids = {
        str(row.get("session_id", ""))
        for row in records
        if str(row.get("respondent_id", "")).strip().upper() == respondent_id
        and str(row.get("session_id", "")).strip()
    }
    return len(session_ids)


def create_respondent_id(worksheet):
    existing_ids = set(worksheet.col_values(1)[1:])
    for _ in range(20):
        respondent_id = f"R-{token_hex(3).upper()}"
        if respondent_id not in existing_ids:
            return respondent_id
    raise RuntimeError("ID responden unik gagal dibuat; coba mulai kembali.")


def register_respondent(worksheet, respondent_id, respondent_name):
    existing_ids = set(worksheet.col_values(1)[1:])
    if respondent_id not in existing_ids:
        worksheet.append_row(
            [
                respondent_id,
                respondent_name,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ],
            value_input_option="RAW",
        )


def format_rupiah(value):
    return f"Rp {float(value):,.0f}".replace(",", ".")


def make_response_rows(pending, ratings_by_product):
    ranked_items = sorted(pending["items"], key=lambda item: item["system_rank"])
    ratings = [ratings_by_product[str(int(item["id"]))] for item in ranked_items]
    ndcg = calculate_ndcg_at_10(ratings)
    mean_relevance = calculate_average_relevance_percent(ratings)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []

    for item, relevance in zip(ranked_items, ratings):
        rows.append(
            [
                timestamp,
                pending["session_id"],
                pending["respondent_id"],
                pending["session_number"],
                pending["query"],
                int(item["system_rank"]),
                int(item["display_order"]),
                int(item["id"]),
                item["product_name"],
                item["category_name"],
                float(item["price"]),
                float(item["sold_count"]),
                float(item["rating"]),
                float(item["similarity"]),
                float(item["final_score"]),
                int(relevance),
                int(relevance) - 1,
                "" if ndcg is None else float(ndcg),
                "" if mean_relevance is None else float(mean_relevance),
                TOP_K_CANDIDATES,
                FIXED_WEIGHTS["similarity"],
                FIXED_WEIGHTS["sold"],
                FIXED_WEIGHTS["rating"],
            ]
        )
    return rows, ndcg, mean_relevance


def render_product_for_rating(item, respondent_id, session_id):
    product_id = str(int(item["id"]))
    rating_key = f"likert_{session_id}_{product_id}"
    with st.container(border=True):
        detail_col, rating_col = st.columns([3, 2])
        with detail_col:
            st.markdown(f"**{item['product_name']}**")
            st.caption(
                f"{item['category_name']} | {format_rupiah(item['price'])} | "
                f"Terjual {int(item['sold_count']):,}".replace(",", ".")
                + f" | Rating {float(item['rating']):.1f}"
            )
        with rating_col:
            st.radio(
                f"Relevansi produk ({product_id})",
                options=[1, 2, 3, 4, 5],
                index=None,
                horizontal=True,
                key=rating_key,
                label_visibility="collapsed",
            )
    return rating_key


def main():
    st.set_page_config(
        page_title="Penilaian Rekomendasi Produk",
        page_icon="📝",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.title("Penilaian Relevansi Rekomendasi Produk")
    st.write(
        "Masukkan query produk yang ingin Anda cari, lalu beri nilai relevansi apakah produk yang ditampilkan relevan dengan apa yang anda butuhkan"
        ".Seberapa relevan produk tersebut? Selesaikan lima sesi pencarian berikut."
    )

    with st.expander("Panduan skala penilaian", expanded=False):
        st.markdown(
            "1 = Tidak relevan  |  2 = Kurang relevan  |  3 = Cukup relevan  |  "
            "4 = Relevan  |  5 = Sangat relevan"
        )

    if not has_google_sheets_secrets():
        st.error(
            "Form belum siap menerima jawaban. Administrator perlu mengatur "
            "Google Sheets dan service account pada Streamlit Secrets."
        )
        st.info("Lihat README_DEPLOY.md untuk langkah konfigurasi.")
        st.stop()

    try:
        response_worksheet, respondent_worksheet = get_survey_worksheets()
    except Exception as exc:
        st.error("Koneksi ke spreadsheet gagal. Administrator perlu memeriksa konfigurasi.")
        st.caption(str(exc))
        st.stop()

    if "respondent_id" not in st.session_state:
        st.session_state.respondent_id = ""
    if "respondent_name" not in st.session_state:
        st.session_state.respondent_name = ""
    if "respondent_registered" not in st.session_state:
        st.session_state.respondent_registered = False
    if "completed_sessions" not in st.session_state:
        st.session_state.completed_sessions = 0
    if "pending_survey" not in st.session_state:
        st.session_state.pending_survey = None
    if "survey_notice" not in st.session_state:
        st.session_state.survey_notice = ""

    pending_state = st.session_state.pending_survey
    active_session_id = (
        pending_state.get("session_id") if pending_state is not None else None
    )
    for state_key in list(st.session_state.keys()):
        if state_key.startswith("likert_") and (
            active_session_id is None or active_session_id not in state_key
        ):
            del st.session_state[state_key]

    if st.session_state.survey_notice:
        st.success(st.session_state.survey_notice)
        st.session_state.survey_notice = ""

    if not st.session_state.respondent_id:
        with st.form("respondent_name_form"):
            name = st.text_input(
                "Nama responden",
                placeholder="Masukkan nama Anda",
                help="Nama disimpan pada spreadsheet untuk mengidentifikasi partisipasi Anda.",
            )
            start_survey = st.form_submit_button("Mulai penilaian", type="primary")

        if start_survey:
            respondent_name = name.strip()
            if not respondent_name:
                st.error("Masukkan nama responden terlebih dahulu.")
            else:
                try:
                    respondent_id = create_respondent_id(respondent_worksheet)
                except Exception as exc:
                    st.error("Tidak dapat membuat ID responden. Periksa koneksi spreadsheet.")
                    st.caption(str(exc))
                else:
                    st.session_state.respondent_id = respondent_id
                    st.session_state.respondent_name = respondent_name
                    st.session_state.respondent_registered = False
                    st.session_state.completed_sessions = 0
                    st.rerun()
        st.stop()

    respondent_id = st.session_state.respondent_id
    respondent_name = st.session_state.respondent_name
    completed = int(st.session_state.completed_sessions)
    st.caption(
        f"Responden: {respondent_name} | Sesi selesai: "
        f"{completed}/{MAX_SESSIONS_PER_RESPONDENT}"
    )
    st.progress(min(completed / MAX_SESSIONS_PER_RESPONDENT, 1.0))

    if completed >= MAX_SESSIONS_PER_RESPONDENT and st.session_state.pending_survey is None:
        st.success("Terima kasih. Lima sesi pencarian Anda sudah selesai.")
        st.stop()

    try:
        products = load_products()
        vectorizer, tfidf_matrix = build_model(products)
    except Exception as exc:
        st.error("Database produk atau model tidak dapat dimuat.")
        st.caption(str(exc))
        st.stop()

    pending = st.session_state.pending_survey
    if pending is None:
        with st.form("free_query_form", clear_on_submit=True):
            query = st.text_input(
                "Query bebas",
                placeholder="Contoh: indomie goreng, sepatu hiking, kopi arabika...",
            )
            search_submitted = st.form_submit_button("Cari produk", type="primary")

        if search_submitted:
            query = query.strip()
            if not query:
                st.warning("Masukkan kata kunci atau nama produk terlebih dahulu.")
            elif completed >= MAX_SESSIONS_PER_RESPONDENT:
                st.error("Batas lima sesi pencarian sudah tercapai.")
            else:
                try:
                    results, query_not_found = recommend_for_query(
                        query, products, vectorizer, tfidf_matrix
                    )
                except Exception as exc:
                    st.error("Rekomendasi gagal dibuat untuk query ini.")
                    st.caption(str(exc))
                else:
                    if query_not_found:
                        st.warning(
                            "Kata query tidak ditemukan dalam kosakata produk. "
                            "Coba kata kunci lain yang lebih sesuai."
                        )
                    elif results.empty:
                        st.warning("Tidak ada produk yang dapat dinilai untuk query tersebut.")
                    else:
                        session_id = uuid.uuid4().hex
                        ranked = results.head(TOP_K_DISPLAY).copy().reset_index(drop=True)
                        ranked["system_rank"] = range(1, len(ranked) + 1)
                        seed = int(session_id[:8], 16)
                        presented = ranked.sample(frac=1, random_state=seed).reset_index(drop=True)
                        presented["display_order"] = range(1, len(presented) + 1)
                        st.session_state.pending_survey = {
                            "session_id": session_id,
                            "respondent_id": respondent_id,
                            "session_number": completed + 1,
                            "query": query,
                            "items": presented.to_dict("records"),
                        }
                        st.rerun()

    pending = st.session_state.pending_survey
    if pending is not None:
        st.subheader(f"Sesi {pending['session_number']} dari 5")
        st.markdown(f"**Query Anda:** {pending['query']}")
        st.caption(
            "Nilai seberapa sesuai setiap produk dengan query. Produk ditampilkan tanpa "
            "nomor peringkat dan tanpa skor algoritma."
        )
        st.caption(
            "Jika query salah atau ingin menggantinya, batalkan sesi ini sebelum mengirim penilaian. "
            "Query yang dibatalkan tidak dihitung."
        )

        rating_keys = {}
        with st.form(f"rating_form_{pending['session_id']}"):
            for item in pending["items"]:
                product_id = str(int(item["id"]))
                rating_keys[product_id] = render_product_for_rating(
                    item, respondent_id, pending["session_id"]
                )
            submit_ratings = st.form_submit_button(
                "Kirim penilaian untuk query ini", type="primary"
            )

        if submit_ratings:
            ratings_by_product = {
                product_id: st.session_state.get(widget_key)
                for product_id, widget_key in rating_keys.items()
            }
            if any(value is None for value in ratings_by_product.values()):
                st.warning("Beri nilai 1-5 untuk semua produk sebelum mengirim.")
            else:
                rows, ndcg, mean_relevance = make_response_rows(
                    pending, ratings_by_product
                )
                try:
                    if not st.session_state.respondent_registered:
                        register_respondent(
                            respondent_worksheet,
                            respondent_id,
                            respondent_name,
                        )
                        st.session_state.respondent_registered = True
                    response_worksheet.append_rows(
                        rows,
                        value_input_option="RAW",
                        insert_data_option="INSERT_ROWS",
                    )
                except Exception as exc:
                    st.error(
                        "Data belum tersimpan. Periksa koneksi, lalu kirim ulang penilaian ini."
                    )
                    st.caption(str(exc))
                else:
                    st.session_state.completed_sessions += 1
                    st.session_state.pending_survey = None
                    st.session_state.survey_notice = (
                        f"Penilaian sesi {pending['session_number']} berhasil disimpan. "
                        "Anda dapat melanjutkan ke query berikutnya."
                    )
                    st.rerun()

        if st.button(
            "Batalkan / ganti query",
            key=f"cancel_query_{pending['session_id']}",
            type="secondary",
        ):
            st.session_state.pending_survey = None
            st.session_state.survey_notice = (
                "Query dibatalkan dan tidak dihitung. Silakan masukkan query pengganti."
            )
            st.rerun()


if __name__ == "__main__":
    main()
