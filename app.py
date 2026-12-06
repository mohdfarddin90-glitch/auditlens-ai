import io
import json
import os
import re
from datetime import datetime
from typing import List, Optional

import pandas as pd
import qrcode
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Page Configuration & Mobile-Friendly Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AuditLens AI — Receipt & Expense Auditor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="auto",
)

CUSTOM_CSS = """
<style>
    /* Improve mobile spacing and touch targets */
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 1180px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        flex-wrap: wrap;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 0.95rem;
        border-radius: 0.5rem;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 0.75rem;
        padding: 0.75rem 0.9rem;
    }
    .audit-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0ea5e9 100%);
        color: #ffffff;
        padding: 1.1rem 1.3rem;
        border-radius: 0.9rem;
        margin-bottom: 1rem;
    }
    .audit-banner h1 {
        margin: 0;
        font-size: 1.65rem;
        line-height: 1.25;
        color: #ffffff;
    }
    .audit-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #e2e8f0;
    }
    @media (max-width: 640px) {
        .audit-banner h1 {
            font-size: 1.35rem;
        }
        .stButton > button {
            width: 100%;
            min-height: 2.75rem;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DEFAULT_MODEL = "gemini-4-hydrogen"
MODEL_OPTIONS = [
    "gemini-4-hydrogen",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]
SAMPLE_CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_expenses.csv")


# ---------------------------------------------------------------------------
# Structured Output Schemas for Google GenAI SDK
# ---------------------------------------------------------------------------
class ReceiptAuditResult(BaseModel):
    vendor_name: str = Field(description="Extracted merchant or vendor name, or 'Unknown'.")
    date: str = Field(description="Receipt date in YYYY-MM-DD if legible, else raw text or 'Missing'.")
    total_amount_inr: Optional[float] = Field(
        default=None,
        description="Final total payable amount in INR (₹) as a number, or null if unreadable.",
    )
    currency_detected: str = Field(default="INR", description="Currency symbol or code detected on receipt.")
    category: str = Field(
        description="Expense category such as Food & Beverages, Travel, Hospitality, Office Supplies, Utilities, Event Printing, or Other."
    )
    tax_or_gstin: str = Field(default="Not found", description="GSTIN or tax summary if present.")
    is_suspicious: bool = Field(
        description="True if anything looks suspicious, altered, duplicated, illegible, or missing key audit fields."
    )
    risk_level: str = Field(description="One of: Low, Medium, High.")
    flags: List[str] = Field(
        default_factory=list,
        description="Specific missing fields, math mismatches, suspicious signs, or policy warnings.",
    )
    audit_summary: str = Field(description="Concise 1-3 sentence auditor verdict.")


class DuplicateFinding(BaseModel):
    expense_ids: List[str] = Field(description="IDs or row numbers involved in the duplicate.")
    vendor: str
    amount_inr: float
    reason: str


class AnomalyFinding(BaseModel):
    expense_id: str = Field(description="ID or row number of the anomalous expense.")
    vendor: str
    amount_inr: float
    severity: str = Field(description="High, Medium, or Low")
    reason: str


class SheetAuditResult(BaseModel):
    executive_summary: str
    duplicates: List[DuplicateFinding] = Field(default_factory=list)
    anomalies: List[AnomalyFinding] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def format_inr(amount: Optional[float]) -> str:
    """Format a numeric amount in Indian Rupee notation."""
    if amount is None or pd.isna(amount):
        return "N/A"
    try:
        val = float(amount)
    except (TypeError, ValueError):
        return str(amount)

    sign = "-" if val < 0 else ""
    val = abs(val)
    whole, dec = f"{val:.2f}".split(".")
    if len(whole) > 3:
        last3 = whole[-3:]
        rest = whole[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted_whole = ",".join(reversed(groups)) + "," + last3
    else:
        formatted_whole = whole

    if dec == "00":
        return f"{sign}₹{formatted_whole}"
    return f"{sign}₹{formatted_whole}.{dec}"


def get_secret_api_key() -> str:
    """Safely read GEMINI_API_KEY from st.secrets or environment variables."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def detect_public_url() -> str:
    """Best-effort detection of public URL from forwarded request headers."""
    try:
        headers = st.context.headers
        host = headers.get("X-Forwarded-Host") or headers.get("Host") or ""
        proto = headers.get("X-Forwarded-Proto") or "https"
        if not host:
            return ""
        lower_host = host.lower().split(":")[0]
        if lower_host in {"localhost", "127.0.0.1", "0.0.0.0"}:
            return ""
        # Skip private LAN IPs so user knows to paste their public tunnel URL
        if lower_host.startswith(("192.168.", "10.", "172.")):
            return ""
        return f"{proto}://{host}"
    except Exception:
        return ""


def parse_json_fallback(raw_text: str) -> dict:
    """Extract JSON object from model text even if wrapped in markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def get_genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def explain_genai_error(exc: Exception, model_name: str) -> str:
    msg = str(exc)
    if "404" in msg or "not found" in msg.lower() or "not supported" in msg.lower():
        return (
            f"Model `{model_name}` was not found or is unavailable for your API key ({msg}). "
            "Try selecting `gemini-2.5-flash` or `gemini-2.5-pro` in the sidebar."
        )
    if "401" in msg or "403" in msg or "api key" in msg.lower():
        return f"Authentication failed. Please verify your Gemini API key in the sidebar or `st.secrets`. ({msg})"
    return f"Gemini API error: {msg}"


def analyze_receipt_with_gemini(
    api_key: str, model_name: str, image_bytes: bytes, mime_type: str
) -> ReceiptAuditResult:
    """Send receipt image bytes to Gemini using google-genai SDK."""
    client = get_genai_client(api_key)
    prompt = (
        "You are AuditLens AI, a forensic expense auditor specializing in Indian bills and receipts. "
        "Inspect this receipt/bill image carefully and extract:\n"
        "1. Vendor Name\n"
        "2. Date (prefer YYYY-MM-DD if clear)\n"
        "3. Total Amount in INR (₹) as a numeric value\n"
        "4. Expense Category\n"
        "5. GSTIN or tax details if visible\n"
        "6. Audit check: Flag anything suspicious, handwritten alterations, missing date/vendor/total, "
        "blurred critical numbers, line-item math mismatches, or missing GST/invoice number on high-value bills.\n"
        "Return strict JSON matching the schema."
    )

    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ReceiptAuditResult,
            temperature=0.1,
        ),
    )

    if getattr(response, "parsed", None) is not None and isinstance(response.parsed, ReceiptAuditResult):
        return response.parsed
    data = parse_json_fallback(response.text)
    return ReceiptAuditResult(**data)


def infer_columns(df: pd.DataFrame) -> dict:
    """Infer standard expense columns regardless of exact header naming."""
    cols_lower = {c.lower().strip(): c for c in df.columns}

    def pick(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            for low, orig in cols_lower.items():
                if cand in low:
                    return orig
        return None

    amount_col = pick(["amount", "total", "cost", "price", "spend", "inr", "value"])
    if amount_col is None:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        amount_col = numeric_cols[0] if numeric_cols else None

    return {
        "id": pick(["expense_id", "id", "ref", "invoice"]),
        "date": pick(["date", "time", "day"]),
        "vendor": pick(["vendor", "merchant", "payee", "supplier", "store"]),
        "category": pick(["category", "type", "department", "head"]),
        "amount": amount_col,
        "description": pick(["description", "desc", "notes", "memo", "item"]),
    }


def deterministic_pre_audit(df: pd.DataFrame, col_map: dict) -> dict:
    """Run fast local checks for exact/near duplicates and statistical spending spikes."""
    findings = {"duplicate_rows": pd.DataFrame(), "spike_rows": pd.DataFrame()}
    work = df.copy()

    amt_col = col_map.get("amount")
    if amt_col and amt_col in work.columns:
        work[amt_col] = pd.to_numeric(work[amt_col], errors="coerce")

    # Duplicate detection across key business columns (ignoring unique ID column)
    subset_cols = [
        c
        for k, c in col_map.items()
        if k in {"date", "vendor", "category", "amount", "description"} and c and c in work.columns
    ]
    if subset_cols:
        dup_mask = work.duplicated(subset=subset_cols, keep=False)
        findings["duplicate_rows"] = work[dup_mask]

    # Statistical anomaly / spike detection using median + MAD / IQR
    if amt_col and amt_col in work.columns:
        valid_amt = work[amt_col].dropna()
        if len(valid_amt) >= 4:
            q1 = valid_amt.quantile(0.25)
            q3 = valid_amt.quantile(0.75)
            iqr = q3 - q1
            median = valid_amt.median()
            upper_fence = max(q3 + 2.0 * iqr, median * 3.0)
            findings["spike_rows"] = work[work[amt_col] > upper_fence]

    return findings


def audit_csv_with_gemini(
    api_key: str, model_name: str, df: pd.DataFrame
) -> SheetAuditResult:
    """Send expense sheet records to Gemini for duplicate, spike, and policy auditing."""
    client = get_genai_client(api_key)
    # Cap payload safely while keeping full context for typical hackathon/SME sheets
    preview_df = df.head(150)
    csv_text = preview_df.to_csv(index=False)

    prompt = (
        "You are AuditLens AI, a forensic financial auditor. Analyze the following Indian expense dataset "
        "(amounts are in INR / ₹). Identify:\n"
        "1. Any duplicate or near-duplicate entries (same vendor/date/amount/description, even with different IDs).\n"
        "2. Any unusual spending spikes or statistical outliers compared to the rest of the expenses.\n"
        "3. Practical audit recommendations and a crisp executive summary.\n"
        f"Total rows in dataset: {len(df)} (showing first {len(preview_df)} rows).\n\n"
        f"CSV DATA:\n{csv_text}"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SheetAuditResult,
            temperature=0.1,
        ),
    )

    if getattr(response, "parsed", None) is not None and isinstance(response.parsed, SheetAuditResult):
        return response.parsed
    data = parse_json_fallback(response.text)
    return SheetAuditResult(**data)


def generate_qr_png_bytes(url: str, box_size: int = 10) -> bytes:
    """Create a crisp high-contrast PNG QR code using qrcode and Pillow."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=box_size,
        border=3,
    )
    qr.add_data(url.strip())
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff").convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "public_url" not in st.session_state:
    st.session_state["public_url"] = detect_public_url()
if "sidebar_public_url" not in st.session_state:
    st.session_state["sidebar_public_url"] = st.session_state["public_url"]
if "tab_public_url" not in st.session_state:
    st.session_state["tab_public_url"] = st.session_state["public_url"]
if "scanned_history" not in st.session_state:
    st.session_state["scanned_history"] = []
if "use_sample_csv" not in st.session_state:
    st.session_state["use_sample_csv"] = False
if "csv_audit_result" not in st.session_state:
    st.session_state["csv_audit_result"] = None


def sync_from_sidebar() -> None:
    val = st.session_state.get("sidebar_public_url", "")
    st.session_state["public_url"] = val
    st.session_state["tab_public_url"] = val


def sync_from_tab() -> None:
    val = st.session_state.get("tab_public_url", "")
    st.session_state["public_url"] = val
    st.session_state["sidebar_public_url"] = val


# ---------------------------------------------------------------------------
# Sidebar: Credentials, Model Selection & Quick QR URL
# ---------------------------------------------------------------------------
secret_key = get_secret_api_key()

with st.sidebar:
    st.markdown("## 🔍 AuditLens AI")
    st.caption("Real-time Receipt & Expense Fraud Auditor")

    st.divider()
    st.markdown("### 🔐 Gemini API Configuration")
    manual_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Paste AIza... (or set in st.secrets)",
        help="Stored only in your active browser session. Falls back to st.secrets['GEMINI_API_KEY'] or env.",
    )
    active_api_key = manual_api_key.strip() or secret_key

    if active_api_key:
        source_label = "sidebar input" if manual_api_key.strip() else "st.secrets / env"
        st.success(f"API Key loaded ({source_label})", icon="✅")
    else:
        st.warning("Enter your Gemini API Key to enable AI receipt & CSV auditing.", icon="⚠️")

    selected_model = st.selectbox(
        "Gemini Model",
        options=MODEL_OPTIONS,
        index=0,
        help="Defaults to gemini-4-hydrogen. Switch to gemini-2.5-flash if your key uses standard public endpoints.",
    )

    st.divider()
    st.markdown("### 🌐 Live Public URL")
    st.text_input(
        "Public Tunnel / App URL",
        key="sidebar_public_url",
        on_change=sync_from_sidebar,
        placeholder="https://your-url.trycloudflare.com",
        help="Paste your Cloudflare Tunnel or Streamlit Cloud URL to generate a scannable QR code.",
    )
    if st.session_state["public_url"]:
        st.caption("QR ready in **3. Live QR Share** tab.")


# ---------------------------------------------------------------------------
# Main Header & Navigation Tabs
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="audit-banner">
        <h1>🔍 AuditLens AI</h1>
        <p>Snap receipts on mobile, detect duplicate &amp; anomalous expenses in seconds, and share live via QR.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_scan, tab_csv, tab_qr = st.tabs(
    ["📸 1. Scan Receipt", "📊 2. Audit CSV Data", "📱 3. Live QR Share"]
)


# ===========================================================================
# TAB 1: RECEIPT SCANNER (Mobile Camera + File Upload)
# ===========================================================================
with tab_scan:
    st.subheader("Scan or Upload a Receipt / Bill")
    st.caption("Use your phone camera at a live demo or upload a receipt image (PNG, JPG, WEBP).")

    col_cam, col_up = st.columns(2)
    with col_cam:
        camera_file = st.camera_input("📷 Snap Live Photo", key="receipt_camera")
    with col_up:
        uploaded_img = st.file_uploader(
            "📁 Upload Receipt Image",
            type=["png", "jpg", "jpeg", "webp"],
            key="receipt_uploader",
        )

    active_file = camera_file if camera_file is not None else uploaded_img
    if camera_file is not None and uploaded_img is not None:
        source_choice = st.radio(
            "Both camera and file provided — choose which to audit:",
            ["Live Camera Photo", "Uploaded Image"],
            horizontal=True,
        )
        active_file = camera_file if source_choice == "Live Camera Photo" else uploaded_img

    if active_file is not None:
        image_bytes = active_file.getvalue()
        mime_type = getattr(active_file, "type", None) or "image/jpeg"
        pil_img = Image.open(io.BytesIO(image_bytes))

        preview_col, result_col = st.columns([1, 1.35])
        with preview_col:
            st.image(pil_img, caption="Receipt Preview", use_container_width=True)

        with result_col:
            analyze_clicked = st.button(
                "⚡ Audit Receipt with Gemini",
                type="primary",
                use_container_width=True,
            )

            if analyze_clicked:
                if not active_api_key:
                    st.error("Please add your Gemini API Key in the sidebar first.")
                else:
                    with st.spinner(f"Analyzing receipt with `{selected_model}`..."):
                        try:
                            audit_res = analyze_receipt_with_gemini(
                                api_key=active_api_key,
                                model_name=selected_model,
                                image_bytes=image_bytes,
                                mime_type=mime_type,
                            )
                            st.session_state["last_receipt_audit"] = audit_res.model_dump()
                            st.session_state["scanned_history"].insert(
                                0,
                                {
                                    "Scanned_At": datetime.now().strftime("%H:%M:%S"),
                                    "Vendor": audit_res.vendor_name,
                                    "Date": audit_res.date,
                                    "Amount_INR": audit_res.total_amount_inr,
                                    "Category": audit_res.category,
                                    "Risk": audit_res.risk_level,
                                    "Suspicious": "Yes" if audit_res.is_suspicious else "No",
                                },
                            )
                        except Exception as exc:
                            st.error(explain_genai_error(exc, selected_model))

            if "last_receipt_audit" in st.session_state:
                res = st.session_state["last_receipt_audit"]
                m1, m2 = st.columns(2)
                m1.metric("Vendor", res.get("vendor_name", "Unknown"))
                m2.metric("Total Amount", format_inr(res.get("total_amount_inr")))

                m3, m4 = st.columns(2)
                m3.metric("Date", res.get("date", "Missing"))
                m4.metric("Category", res.get("category", "Other"))

                st.caption(f"**Tax / GSTIN:** {res.get('tax_or_gstin', 'Not found')}")

                if res.get("is_suspicious") or res.get("risk_level") in {"Medium", "High"}:
                    st.warning(
                        f"**Audit Alert — Risk Level: {res.get('risk_level', 'Medium')}**\n\n"
                        f"{res.get('audit_summary', '')}",
                        icon="🚨",
                    )
                else:
                    st.success(
                        f"**Looks Clean — Risk Level: {res.get('risk_level', 'Low')}**\n\n"
                        f"{res.get('audit_summary', '')}",
                        icon="✅",
                    )

                flags = res.get("flags") or []
                if flags:
                    st.markdown("**Flagged Observations:**")
                    for flag in flags:
                        st.markdown(f"- ⚠️ {flag}")

                st.download_button(
                    "⬇️ Download Receipt Audit (JSON)",
                    data=json.dumps(res, indent=2),
                    file_name="receipt_audit.json",
                    mime="application/json",
                )
    else:
        st.info("Snap a live photo or upload a bill image above to extract details and run a fraud check.")

    if st.session_state["scanned_history"]:
        st.divider()
        st.markdown("#### 🧾 Session Scan Log")
        hist_df = pd.DataFrame(st.session_state["scanned_history"])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2: CSV / EXCEL EXPENSE AUDITOR
# ===========================================================================
with tab_csv:
    st.subheader("Audit CSV / Excel Expense Sheets")
    st.caption("Automatically spot duplicate claims, unusual spending spikes, and category totals.")

    up_col, demo_col = st.columns([2.2, 1])
    with up_col:
        uploaded_sheet = st.file_uploader(
            "Upload Expense File (.csv or .xlsx)",
            type=["csv", "xlsx"],
            key="expense_sheet_uploader",
        )
    with demo_col:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🎯 Load sample_expenses.csv", use_container_width=True):
            st.session_state["use_sample_csv"] = True
            st.session_state["csv_audit_result"] = None

    df: Optional[pd.DataFrame] = None
    active_filename = ""

    if uploaded_sheet is not None:
        st.session_state["use_sample_csv"] = False
        active_filename = uploaded_sheet.name
        try:
            if uploaded_sheet.name.lower().endswith(".xlsx"):
                df = pd.read_excel(uploaded_sheet, engine="openpyxl")
            else:
                df = pd.read_csv(uploaded_sheet)
        except Exception as exc:
            st.error(f"Could not parse `{uploaded_sheet.name}`: {exc}")
    elif st.session_state["use_sample_csv"]:
        if os.path.exists(SAMPLE_CSV_PATH):
            active_filename = "sample_expenses.csv"
            df = pd.read_csv(SAMPLE_CSV_PATH)
        else:
            st.error("`sample_expenses.csv` was not found in the app directory.")

    if df is not None and not df.empty:
        col_map = infer_columns(df)
        amt_col = col_map.get("amount")
        cat_col = col_map.get("category")

        if amt_col:
            df[amt_col] = pd.to_numeric(df[amt_col], errors="coerce")

        st.success(f"Loaded **{active_filename}** ({len(df)} rows × {len(df.columns)} columns)")

        # Top KPI Metrics
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Entries", f"{len(df)}")
        if amt_col and df[amt_col].notna().any():
            k2.metric("Total Spend", format_inr(df[amt_col].sum()))
            k3.metric("Average Expense", format_inr(df[amt_col].mean()))
            k4.metric("Highest Single Expense", format_inr(df[amt_col].max()))
        else:
            k2.metric("Total Spend", "N/A")
            k3.metric("Average Expense", "N/A")
            k4.metric("Highest Single Expense", "N/A")

        with st.expander("📄 Raw Expense Data", expanded=False):
            st.dataframe(df, use_container_width=True, hide_index=True)

        # Clean Summary Table + Chart
        if amt_col and cat_col:
            st.markdown("#### 📈 Category Spend Summary & Chart")
            summary_df = (
                df.groupby(cat_col, dropna=False)[amt_col]
                .agg(Transactions="count", Total_INR="sum", Avg_INR="mean", Max_INR="max")
                .reset_index()
                .sort_values("Total_INR", ascending=False)
            )
            display_summary = summary_df.copy()
            for c in ["Total_INR", "Avg_INR", "Max_INR"]:
                display_summary[c] = display_summary[c].apply(format_inr)

            tbl_col, chart_col = st.columns([1.1, 1.2])
            with tbl_col:
                st.dataframe(display_summary, use_container_width=True, hide_index=True)
            with chart_col:
                chart_data = summary_df.set_index(cat_col)[["Total_INR"]]
                st.bar_chart(chart_data, use_container_width=True)
        elif amt_col:
            st.markdown("#### 📈 Expense Amounts by Row")
            st.bar_chart(df[[amt_col]], use_container_width=True)

        # Local Deterministic Quick-Scan
        local_flags = deterministic_pre_audit(df, col_map)
        if not local_flags["duplicate_rows"].empty or not local_flags["spike_rows"].empty:
            st.markdown("#### 🔎 Instant Rule-Based Pre-Scan")
            if not local_flags["duplicate_rows"].empty:
                st.warning(
                    f"Detected **{len(local_flags['duplicate_rows'])}** potential duplicate row(s):",
                    icon="♻️",
                )
                st.dataframe(local_flags["duplicate_rows"], use_container_width=True, hide_index=True)
            if not local_flags["spike_rows"].empty:
                st.error(
                    f"Detected **{len(local_flags['spike_rows'])}** statistical spending spike(s):",
                    icon="📈",
                )
                st.dataframe(local_flags["spike_rows"], use_container_width=True, hide_index=True)

        # Gemini AI Deep Audit
        st.divider()
        if st.button("🤖 Run Gemini AI Expense Audit", type="primary", use_container_width=True):
            if not active_api_key:
                st.error("Please enter your Gemini API Key in the sidebar to run the AI audit.")
            else:
                with st.spinner(f"Auditing `{active_filename}` with `{selected_model}`..."):
                    try:
                        ai_sheet_res = audit_csv_with_gemini(
                            api_key=active_api_key,
                            model_name=selected_model,
                            df=df,
                        )
                        st.session_state["csv_audit_result"] = ai_sheet_res.model_dump()
                    except Exception as exc:
                        st.error(explain_genai_error(exc, selected_model))

        if st.session_state.get("csv_audit_result"):
            ai_res = st.session_state["csv_audit_result"]
            st.markdown("#### 🧠 Gemini AI Audit Report")
            st.info(ai_res.get("executive_summary", ""), icon="📋")

            c_dup, c_anom = st.columns(2)
            with c_dup:
                st.markdown("##### ♻️ Duplicate Entries")
                dups = ai_res.get("duplicates") or []
                if dups:
                    dup_table = pd.DataFrame(
                        [
                            {
                                "IDs": ", ".join(d.get("expense_ids", [])),
                                "Vendor": d.get("vendor", ""),
                                "Amount": format_inr(d.get("amount_inr")),
                                "Reason": d.get("reason", ""),
                            }
                            for d in dups
                        ]
                    )
                    st.dataframe(dup_table, use_container_width=True, hide_index=True)
                else:
                    st.success("No duplicates flagged by AI.")

            with c_anom:
                st.markdown("##### 🚨 Spending Spikes & Anomalies")
                anoms = ai_res.get("anomalies") or []
                if anoms:
                    anom_table = pd.DataFrame(
                        [
                            {
                                "ID": a.get("expense_id", ""),
                                "Vendor": a.get("vendor", ""),
                                "Amount": format_inr(a.get("amount_inr")),
                                "Severity": a.get("severity", ""),
                                "Reason": a.get("reason", ""),
                            }
                            for a in anoms
                        ]
                    )
                    st.dataframe(anom_table, use_container_width=True, hide_index=True)
                else:
                    st.success("No unusual spikes flagged by AI.")

            recs = ai_res.get("recommendations") or []
            if recs:
                st.markdown("##### ✅ Auditor Recommendations")
                for rec in recs:
                    st.markdown(f"- {rec}")

            st.download_button(
                "⬇️ Download Full AI Audit Report (JSON)",
                data=json.dumps(ai_res, indent=2),
                file_name="expense_audit_report.json",
                mime="application/json",
            )
    else:
        st.info(
            "Upload a `.csv` or `.xlsx` expense sheet above, or click **Load sample_expenses.csv** to test immediately."
        )


# ===========================================================================
# TAB 3: LIVE QR SHARE
# ===========================================================================
with tab_qr:
    st.subheader("Live QR Share for Phone & Judges")
    st.caption(
        "Paste your public tunnel or Streamlit Cloud URL below (or in the sidebar) to generate a crisp QR code."
    )

    url_col, btn_col = st.columns([3, 1])
    with url_col:
        st.text_input(
            "Public App URL",
            key="tab_public_url",
            on_change=sync_from_tab,
            placeholder="https://example.trycloudflare.com or https://auditlens-ai.streamlit.app",
        )
    with btn_col:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Auto-Detect URL", use_container_width=True):
            detected = detect_public_url()
            if detected:
                st.session_state["public_url"] = detected
                st.session_state["sidebar_public_url"] = detected
                st.session_state["tab_public_url"] = detected
                st.rerun()
            else:
                st.warning("Running locally — paste your `trycloudflare.com` or `.streamlit.app` URL.")

    current_url = st.session_state.get("public_url", "").strip()

    if current_url:
        normalized_url = (
            current_url
            if current_url.startswith(("http://", "https://"))
            else f"https://{current_url}"
        )
        qr_bytes = generate_qr_png_bytes(normalized_url, box_size=10)

        qr_left, qr_right = st.columns([1, 1.3])
        with qr_left:
            st.image(qr_bytes, caption=f"Scan to open: {normalized_url}", width=280)
        with qr_right:
            st.markdown("#### Ready to Scan!")
            st.markdown(f"**Live URL:** [{normalized_url}]({normalized_url})")
            st.markdown(
                "1. Open your phone camera and point it at the QR code.\n"
                "2. Tap the link to open **AuditLens AI** on your phone.\n"
                "3. Switch to **1. Scan Receipt** to snap a real bill live!"
            )
            st.download_button(
                "⬇️ Download QR Code (PNG)",
                data=qr_bytes,
                file_name="auditlens_qr.png",
                mime="image/png",
                use_container_width=True,
            )
    else:
        st.info("No public URL set yet. Start a public tunnel or deploy to Streamlit Cloud, then paste the URL above.")
        with st.expander("🚀 Quick Guide: Expose Localhost to Your Phone"):
            st.code(
                "streamlit run app.py --server.port 8501 --server.address 0.0.0.0\n"
                "# In a second terminal:\n"
                "cloudflared tunnel --url http://localhost:8501",
                language="bash",
            )
