import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
import json
import html
import hmac
import time
from datetime import datetime
import math
import re
import sqlite3
from sklearn.feature_extraction.text import TfidfVectorizer

from complaint_database import (
    DATABASE,
    add_complaint_support,
    create_database,
    get_all_complaints,
    save_complaint,
    update_complaint_status,
)

from email_utils import send_complaint_notification

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="CampusPulse",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)
create_database()

# =====================================================
# THEME AND CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --navy: #203B78;
    --blue: #4164AD;
    --yellow: #E8C96B;
    --cream: #F5F3E9;
    --text: #26334D;
    --muted: #8290A5;
}

.stApp {
    background: var(--cream);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: var(--navy);
    border-right: none;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #D6DEF0;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.16);
}

[data-testid="stSidebar"] .stRadio label {
    padding: 8px 12px;
    border-radius: 8px;
    border-left: 3px solid transparent;
    transition: all 0.15s ease-in-out;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,0.10);
}

/* Hide radio circle marker in sidebar */
[data-testid="stSidebar"] .stRadio [data-testid="stWidgetLabel"] + div label > div:first-child,
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* Highlight selected radio item */
[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background: rgba(255, 255, 255, 0.14) !important;
    border-left: 3px solid #E8C96B !important;
}

[data-testid="stSidebar"] .stButton button,
[data-testid="stSidebar"] .stButton button *,
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #26334D;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--navy) !important;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1px;
    color: white;
}

.brand-dot {
    color: var(--yellow);
}

.sidebar-caption {
    font-size: 12px;
    color: #C7D2E8;
    margin-top: 3px;
    letter-spacing: 0.5px;
}

.sidebar-section {
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.7px;
    color: #AFC0E2;
    margin: 25px 0 10px 5px;
}

.page-heading {
    font-family: 'Manrope', sans-serif;
    font-size: 34px;
    font-weight: 800;
    color: var(--navy);
    letter-spacing: -1.2px;
    margin-bottom: 2px;
}

.page-subtitle {
    color: #8290A5;
    font-size: 14px;
    margin-bottom: 25px;
}

.top-tag {
    display: inline-block;
    background: #E8EDF8;
    color: #4164AD;
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E7EAF0;
    border-radius: 16px;
    padding: 16px 18px;
    min-height: 130px;
    height: auto;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 5px 18px rgba(32,59,120,0.035);
    box-sizing: border-box;
    overflow: hidden;
}

.metric-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.metric-label {
    color: #8290A5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

.metric-icon {
    width: 32px;
    height: 32px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 9px;
    font-size: 15px;
}

.metric-value {
    font-family: 'Manrope', sans-serif;
    font-size: 22px;
    font-weight: 800;
    color: #203B78;
    line-height: 1.1;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 100%;
    display: block;
}

.metric-note {
    font-size: 11px;
    color: #9AA5B5;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.section-heading {
    font-family: 'Manrope', sans-serif;
    color: #203B78;
    font-size: 19px;
    font-weight: 800;
    margin-bottom: 3px;
}

.section-description {
    color: #8995A7;
    font-size: 12px;
    margin-bottom: 15px;
}

.panel {
    background: white;
    border: 1px solid #E7EAF0;
    border-radius: 16px;
    padding: 21px;
    box-shadow: 0 5px 18px rgba(32,59,120,0.035);
}

.activity-row {
    background: white;
    border: 1px solid #E7EAF0;
    border-radius: 12px;
    padding: 14px 17px;
    margin-bottom: 9px;
}

.activity-id {
    color: #4164AD;
    font-weight: 800;
    font-size: 12px;
}

.activity-text {
    color: #26334D;
    font-size: 13px;
    font-weight: 600;
    margin-top: 5px;
}

.activity-meta {
    color: #929DAE;
    font-size: 11px;
    margin-top: 5px;
}

.status-pill {
    display: inline-block;
    border-radius: 20px;
    padding: 5px 10px;
    font-size: 10px;
    font-weight: 800;
    white-space: nowrap;
}

.status-pending {
    background: #FFF4D6;
    color: #966A13;
}

.status-progress {
    background: #E6EEFF;
    color: #4164AD;
}

.status-resolved {
    background: #E2F4E9;
    color: #28734A;
}

.priority-high {
    background: #FCE8E7;
    color: #B43F39;
}

.priority-medium {
    background: #FFF3D8;
    color: #966A13;
}

.priority-low {
    background: #E7F1EA;
    color: #39744F;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E7EAF0;
    border-radius: 12px;
    overflow: hidden;
}

.stSelectbox > div > div,
.stTextInput > div > div {
    border-radius: 9px;
    background: white;
}

div.stButton > button {
    background: #4164AD;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 9px 17px;
}

div.stButton > button:hover {
    background: #203B78;
    color: white;
    border: none;
}

.empty-state {
    background: white;
    border: 1px dashed #CCD5E4;
    border-radius: 16px;
    padding: 45px 20px;
    text-align: center;
    color: #8290A5;
}

.empty-icon {
    font-size: 35px;
    margin-bottom: 12px;
}

.footer {
    text-align: center;
    color: #A0A9B7;
    font-size: 11px;
    padding-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def safe_json(value, default=None):

    if default is None:
        default = []

    if isinstance(value, (list, dict)):
        return value

    if value is None:
        return default

    try:
        if pd.isna(value) or value == "":
            return default
    except (TypeError, ValueError):
        pass

    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default

def get_department(value):
    predictions = safe_json(value)

    if predictions and isinstance(predictions, list):
        return predictions[0].get("department", "Unassigned")

    return "Unassigned"


def finalize_submission(pending_submission):
    # Record timestamp to slow repeat submissions within one browser session (not real rate limiting)
    st.session_state["last_submit_time"] = time.time()
    complaint_id = save_complaint(
        pending_submission["text"],
        pending_submission["result"],
    )
    email_sent = send_complaint_notification(
        complaint_id,
        pending_submission["text"],
        pending_submission["result"],
    )
    st.session_state["last_submission"] = {
        "id": complaint_id,
        "email_sent": email_sent,
        **pending_submission,
    }
    del st.session_state["pending_submission"]


def metric_card(label, value, icon, icon_bg, note):
    val_str = str(value)
    if len(val_str) > 10:
        font_size = "15px"
    elif len(val_str) > 7:
        font_size = "18px"
    elif len(val_str) > 4:
        font_size = "22px"
    else:
        font_size = "26px"

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-top">
            <div class="metric-label">{label}</div>
            <div class="metric-icon" style="background:{icon_bg}">
                {icon}
            </div>
        </div>
        <div class="metric-value" style="font-size: {font_size};" title="{val_str}">{value}</div>
        <div class="metric-note" title="{note}">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# LOAD DATABASE
# =====================================================

try:
    complaints = get_all_complaints()
    df = pd.DataFrame(complaints)
except Exception as error:
    st.error(f"Could not load the complaint database: {error}")
    st.stop()


if not df.empty:
    df["department"] = df["department_predictions"].apply(get_department)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">Campus<span class="brand-dot">Pulse.</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">STUDENT FEEDBACK INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="sidebar-section">WORKSPACE</div>',
                unsafe_allow_html=True)

    is_admin = st.session_state.get("is_admin", False)
    if is_admin:
        nav_options = [
            "Dashboard",
            "Complaint Management",
            "Reports",
            "N-gram Analysis",
            "NLP Pipeline",
            "Submit Complaint",
        ]
    else:
        nav_options = [
            "Submit Complaint",
            "NLP Pipeline",
            "Admin Login",
        ]

    # Target page requested via session_state (e.g. after login or logout)
    target_page = st.session_state.pop("nav_target", None)
    if target_page and target_page in nav_options:
        default_index = nav_options.index(target_page)
    else:
        default_index = 0

    page = st.radio(
        "Navigation",
        nav_options,
        index=default_index,
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown('<div class="sidebar-section">SYSTEM</div>',
                unsafe_allow_html=True)

    try:
        with sqlite3.connect(DATABASE) as conn:
            conn.execute("SELECT 1")
        db_status_label = "DATABASE CONNECTED"
    except Exception:
        db_status_label = "DATABASE UNAVAILABLE"

    st.markdown(
        f'<div class="sidebar-caption">{db_status_label}</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-caption">CampusPulse • Version 1.0</div>',
        unsafe_allow_html=True
    )

    if is_admin:
        if st.button("Log out", key="admin_logout_button", use_container_width=True):
            st.session_state["is_admin"] = False
            st.session_state["nav_target"] = "Submit Complaint"
            st.rerun()


# Admin Login standalone page
if page == "Admin Login":
    st.markdown(
        '<div class="page-heading">Admin Login</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="page-subtitle">Sign in to access admin workspace and reports.</div>',
        unsafe_allow_html=True
    )
    with st.container(border=True):
        try:
            configured_password = st.secrets["admin"]["password"]
        except Exception:
            configured_password = None

        if not configured_password:
            st.error("Admin password is not configured in secrets. Admin pages are locked.")
        else:
            entered_password = st.text_input(
                "Password",
                type="password",
                key="admin_page_password_input",
            )
            if st.button("Log in", type="primary", key="admin_page_login_button"):
                if hmac.compare_digest(entered_password, str(configured_password)):
                    st.session_state["is_admin"] = True
                    st.session_state["nav_target"] = "Dashboard"
                    st.rerun()
                else:
                    st.error("Incorrect password.")
    st.stop()

# Safety gate for direct URL/state access
public_pages = {"Submit & Analyze", "Submit Complaint", "NLP Pipeline", "Admin Login"}
if page not in public_pages and not st.session_state.get("is_admin", False):
    with st.container(border=True):
        st.subheader("Admin login")
        try:
            configured_password = st.secrets["admin"]["password"]
        except Exception:
            configured_password = None

        if not configured_password:
            st.error("Admin password is not configured in secrets. Admin pages are locked.")
        else:
            entered_password = st.text_input(
                "Password",
                type="password",
                key="admin_password_input",
            )
            if st.button("Log in", type="primary", key="admin_login_button"):
                if hmac.compare_digest(entered_password, str(configured_password)):
                    st.session_state["is_admin"] = True
                    st.session_state["nav_target"] = "Dashboard"
                    st.rerun()
                else:
                    st.error("Incorrect password.")
    st.stop()


# =====================================================
# DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="page-heading">Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-subtitle">'
        'A quick status overview and the latest student complaints.'
        '</div>',
        unsafe_allow_html=True
    )

    # METRICS

    report_counts = (
        1 + df["support_count"].fillna(0).astype(int)
        if not df.empty
        else pd.Series(dtype="int64")
    )
    total = int(report_counts.sum())

    if not df.empty:
        pending = int(report_counts[df["status"] == "Pending"].sum())
        progress = int(report_counts[df["status"] == "In Progress"].sum())
        resolved = int(report_counts[df["status"] == "Resolved"].sum())
    else:
        pending = progress = resolved = 0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL COMPLAINTS",
            total,
            "📋",
            "#E8EDF8",
            "All recorded submissions"
        )

    with c2:
        metric_card(
            "PENDING",
            pending,
            "🕒",
            "#FFF4D6",
            "Awaiting attention"
        )

    with c3:
        metric_card(
            "IN PROGRESS",
            progress,
            "⚡",
            "#E6EEFF",
            "Currently being addressed"
        )

    with c4:
        metric_card(
            "RESOLVED",
            resolved,
            "✓",
            "#E2F4E9",
            "Successfully completed"
        )

    st.write("")
    st.write("")

    if not df.empty:

        # RECENT COMPLAINTS

        st.markdown(
            '<div class="section-heading">Recent Complaints</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">'
            'The latest complaints submitted to CampusPulse.'
            '</div>',
            unsafe_allow_html=True
        )

        recent = df.head(10)

        for _, row in recent.iterrows():

            complaint_text = html.escape(
                str(row["complaint_text"])
            )

            department = html.escape(str(row["department"]))
            status = str(row["status"])
            priority = str(row["priority"])
            support_count = int(row.get("support_count", 0) or 0)
            support_note = (
                f" · {support_count} additional +1 report(s)"
                if support_count else ""
            )

            status_class = {
                "Pending": "status-pending",
                "In Progress": "status-progress",
                "Resolved": "status-resolved"
            }.get(status, "status-pending")

            priority_class = {
                "Critical": "priority-high",
                "High": "priority-high",
                "Medium": "priority-medium",
                "Low": "priority-low"
            }.get(priority, "priority-low")

            st.markdown(f"""
            <div class="activity-row">
                <div style="display:flex;justify-content:space-between;
                            align-items:center;gap:10px;flex-wrap:wrap">
                    <span class="activity-id">COMPLAINT #{row['id']}</span>
                    <div>
                        <span class="status-pill {priority_class}">
                            {html.escape(priority)} PRIORITY
                        </span>
                        <span class="status-pill {status_class}">
                            {html.escape(status)}
                        </span>
                    </div>
                </div>
                <div class="activity-text">{complaint_text}</div>
                <div class="activity-meta">{department}{support_note}</div>
            </div>
            """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">📋</div>
            <h3>No complaints yet</h3>
            <p>New student submissions will appear here.</p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# PLACEHOLDER PAGES
# =====================================================

# =====================================================
# =====================================================
# SUBMIT & ANALYZE COMPLAINT
# =====================================================

elif page in ["Submit & Analyze", "Submit Complaint"]:

    st.markdown(
        '<div class="page-heading">Submit & Analyze Complaint</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-subtitle">Report a campus issue, check for recurring duplicates (+1), and view instant AI intelligence classification.</div>',
        unsafe_allow_html=True
    )

    just_supported_id = st.session_state.pop("just_supported_id", None)
    if just_supported_id:
        st.success(
            f"✅ Endorsement recorded! Added your +1 to Complaint CP-{just_supported_id:04d}."
        )

    with st.container(border=True):

        st.markdown("### Complaint Submission")

        with st.form("complaint_form", border=False):

            complaint_text = st.text_area(
                "Describe your complaint",
                placeholder="Describe your campus issue in detail (e.g., Wi-Fi keeps disconnecting in Block C, or water leakage in Hostel 2nd floor)...",
                height=140,
                max_chars=2000
            )

            submitted = st.form_submit_button(
                "Check & Submit Complaint",
                type="primary",
                use_container_width=True
            )

    if submitted:

        # Session-level cooldown only: slows repeated clicks within one browser session, not real rate limiting.
        last_submit_time = st.session_state.get("last_submit_time", 0)
        time_since_submit = time.time() - last_submit_time
        if time_since_submit < 30:
            remaining = int(30 - time_since_submit) + 1
            st.warning(f"Please wait {remaining} seconds before submitting another complaint.")
        elif len(complaint_text.strip()) < 10:

            st.warning("Please enter a more detailed complaint (at least 10 characters).")

        else:

            try:

                with st.spinner("Running AI analysis & checking for existing duplicates..."):

                    from nlp_pipeline import (
                        find_similar_submitted_complaints,
                        process_complaint,
                    )

                    result = process_complaint(complaint_text.strip())
                    result["submitted_complaint_matches"] = (
                        find_similar_submitted_complaints(
                            complaint_text.strip(),
                            [c for c in complaints if c.get("status") != "Resolved"],
                        )
                    )

                    st.session_state["pending_submission"] = {
                        "text": complaint_text.strip(),
                        "result": result
                    }

            except Exception as error:

                st.error("Unable to process your complaint.")
                st.exception(error)

    pending_submission = st.session_state.get("pending_submission")

    if pending_submission:
        pending_matches = pending_submission["result"].get(
            "submitted_complaint_matches", []
        )

        if pending_matches:
            st.warning(
                "🔍 **Similar complaints already exist in the system!**\n\n"
                "If one of the issues below matches yours, you can click **'+1 This Issue'** to endorse it instead of filing a duplicate. "
                "Your endorsement is included in the recurring issue and report totals."
            )

            for match in pending_matches:
                with st.container(border=True):
                    col_info, col_btn = st.columns([0.72, 0.28])
                    with col_info:
                        st.markdown(
                            f"**Complaint CP-{match['id']:04d} — "
                            f"{match['similarity']:.1f}% similar**"
                        )
                        st.write(match["complaint"])
                        st.caption(f"Current Status: **{match['status']}**")
                    with col_btn:
                        st.write("")
                        # Session-level guard only: stops repeat clicks within one browser session, not real abuse protection.
                        supported_ids = st.session_state.setdefault("supported_ids", set())
                        already_supported = int(match["id"]) in supported_ids
                        if st.button(
                            "Already endorsed" if already_supported else "👍 +1 This Issue",
                            key=f"support_match_{match['id']}",
                            type="primary",
                            use_container_width=True,
                            disabled=already_supported,
                            help="Endorse this existing complaint instead of filing a duplicate ticket."
                        ):
                            try:
                                add_complaint_support(int(match["id"]))
                                supported_ids.add(int(match["id"]))
                                st.session_state["just_supported_id"] = match["id"]
                                del st.session_state["pending_submission"]
                                st.rerun()
                            except Exception as e:
                                st.error(f"Could not add support: {e}")

            st.write("")
            st.markdown("##### Is your issue different or newly occurring?")
            submit_col, cancel_col = st.columns(2)
            if submit_col.button(
                "Submit as a new complaint anyway",
                type="secondary",
                key="submit_after_duplicate_check",
                use_container_width=True
            ):
                finalize_submission(pending_submission)
                st.rerun()

            if cancel_col.button(
                "Cancel submission",
                key="cancel_after_duplicate_check",
                use_container_width=True
            ):
                del st.session_state["pending_submission"]
                st.rerun()
        else:
            finalize_submission(pending_submission)
            st.rerun()

    submission = (
        None
        if pending_submission
        else st.session_state.get("last_submission")
    )

    if submission:

        result = submission["result"]

        st.divider()

        st.success(f"Complaint CP-{submission['id']:04d} submitted successfully!")
        if not submission.get("email_sent"):
            st.warning(
                "Complaint saved, but the notification email to the department could not be sent."
            )

        col_title, col_reset = st.columns([0.75, 0.25])
        with col_title:
            st.markdown(f"### AI Intelligence Analysis — Ticket CP-{submission['id']:04d}")
        with col_reset:
            st.write("")
            if st.button("🔄 Submit Another", key="reset_submission", use_container_width=True):
                del st.session_state["last_submission"]
                st.rerun()

        with st.container(border=True):
            st.markdown("**Submitted Complaint Text:**")
            st.write(submission["text"])

        departments = result["department_predictions"]
        urgency = result["urgency"]
        sentiment = result["sentiment"]
        emotion = result.get("emotion", {"emotion": "Neutral", "cues": []})
        priority = result["priority"]

        # 4 CORE AI METRIC CARDS
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            dept_name = departments[0]["department"] if departments else "Unknown"
            dept_conf = departments[0]["confidence"] if departments else 0
            dept_note = departments[0].get(
                "routing_reason",
                f"Model score: {float(dept_conf):.0f}%",
            ) if departments else "No prediction available"
            metric_card(
                "DEPARTMENT",
                dept_name,
                "🏢",
                "#E8EDF8",
                dept_note
            )

        with c2:
            metric_card(
                "URGENCY",
                urgency["urgency"],
                "⚡",
                "#FFF4D6",
                f"Score: {float(urgency.get('confidence', 0)):.0f}%"
            )

        with c3:
            sent_label = sentiment.get("sentiment", "Neutral")
            sent_conf = sentiment.get("confidence", 0)
            metric_card(
                "SENTIMENT",
                sent_label,
                "💬",
                "#FCE8E7" if sent_label.lower() == "negative" else "#E2F4E9",
                f"Tone Score: {float(sent_conf):.0f}%"
            )

        with c4:
            prio_label = priority.get("priority", "Medium")
            prio_score = priority.get("score", 0)
            metric_card(
                "PRIORITY",
                prio_label,
                "🚩",
                "#FCE8E7" if prio_label in ["Critical", "High"] else "#FFF4D6",
                f"Score: {float(prio_score):.0f}/100"
            )

        if priority.get("needs_human_review"):
            st.warning("⚠️ This complaint requires administrative human review.")

        tab1, tab2, tab3, tab4 = st.tabs([
            "Department & Urgency",
            "Sentiment & Priority",
            "Keywords & Entities",
            "Similar Complaints"
        ])

        with tab1:
            st.caption("Technique: TF-IDF + Logistic Regression")
            col_d, col_u = st.columns(2)
            with col_d:
                st.markdown("#### Department Predictions")
                if departments:
                    dept_df = pd.DataFrame(departments)
                    dept_df["Model Score (%)"] = dept_df["confidence"].astype(float)
                    dept_df.loc[dept_df["Model Score (%)"] <= 1, "Model Score (%)"] *= 100
                    st.dataframe(
                        dept_df.rename(columns={"department": "Department"})[["Department", "Model Score (%)"]],
                        use_container_width=True,
                        hide_index=True
                    )
                    if departments[0].get("routing_reason"):
                        st.caption(
                            "Maintenance was selected by a matching "
                            "lift/elevator repair rule. Scores are the "
                            "classifier's original model outputs."
                        )
                    else:
                        st.caption(
                            "Model scores are not guaranteed probabilities."
                        )
                else:
                    st.info("No department predictions available.")
            with col_u:
                st.markdown("#### Urgency Breakdown")
                if "probabilities" in urgency:
                    urg_df = pd.DataFrame(
                        list(urgency["probabilities"].items()),
                        columns=["Urgency Level", "Probability (%)"]
                    )
                    urg_df["Probability (%)"] = urg_df["Probability (%)"].astype(float)
                    urg_df.loc[urg_df["Probability (%)"] <= 1, "Probability (%)"] *= 100
                    st.dataframe(
                        urg_df,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("Urgency breakdown not available.")

        with tab2:
            st.caption("Technique: RoBERTa (Hugging Face)")
            sent_label = sentiment.get("sentiment", "Neutral")
            sent_conf = sentiment.get("confidence", 0)
            prio_label = priority.get("priority", "Medium")
            prio_score = priority.get("score", 0)

            col_s, col_e, col_p = st.columns(3)
            with col_s:
                st.markdown("#### Sentiment Analysis")
                sentiment_color = "#FCE8E7" if sent_label.lower() == "negative" else "#E2F4E9"
                st.markdown(
                    f'<div style="background:{sentiment_color};border-radius:10px;padding:14px 18px;">'
                    f'<div style="font-size:13px;color:#8290A5;font-weight:700;">DETECTED TONE</div>'
                    f'<div style="font-size:28px;font-weight:800;color:#203B78;">{sent_label}</div>'
                    f'<div style="font-size:12px;color:#9AA5B5;">Confidence: {float(sent_conf):.0f}%</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            with col_e:
                st.markdown("#### Emotion Cues")
                st.metric("Detected Emotion", emotion["emotion"])
                if emotion["cues"]:
                    st.caption(
                        "Matched wording: "
                        + ", ".join(f"`{cue}`" for cue in emotion["cues"])
                    )
                else:
                    st.caption("No clear emotion wording detected.")
            with col_p:
                st.markdown("#### Priority Score")
                st.markdown(
                    f'<div style="background:#FFF4D6;border-radius:10px;padding:14px 18px;">'
                    f'<div style="font-size:13px;color:#8290A5;font-weight:700;">CALCULATED PRIORITY</div>'
                    f'<div style="font-size:28px;font-weight:800;color:#203B78;">{prio_label}</div>'
                    f'<div style="font-size:12px;color:#9AA5B5;">Score: {float(prio_score):.0f}/100</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        with tab3:
            st.caption("Technique: spaCy NER + campus-location list + regex durations")
            k_col, e_col = st.columns(2)
            with k_col:
                st.markdown("#### Extracted Keywords")
                keywords = result.get("keywords", [])
                if keywords:
                    st.write(" · ".join([f"`{k}`" for k in keywords]))
                else:
                    st.info("No distinct keywords identified.")

            with e_col:
                st.markdown("#### Identified Entities & Locations")
                entities = result.get("entities", [])
                if entities:
                    st.dataframe(
                        pd.DataFrame(entities),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("No specific entities or campus locations identified.")

        with tab4:
            st.caption("Technique: Sentence-BERT cosine similarity")
            st.markdown("#### Semantic Reference Matches (Sentence-BERT)")
            sem_matches = result.get("semantic_similar_complaints", [])
            if sem_matches:
                for index, match in enumerate(sem_matches[:3], 1):
                    with st.container(border=True):
                        st.markdown(f"**Match #{index}** — {match['similarity']:.1f}% similarity")
                        st.write(match["complaint"])
                        st.caption(f"Department: **{match['department']}** · Urgency: **{match['urgency']}**")
            else:
                st.info("No similar past complaints found in the training reference set.")

    # BROWSE ALL OPEN CAMPUS ISSUES
    st.write("")
    st.divider()
    with st.expander("🔍 Browse Open Recurring Issues on Campus (+1 Endorsements)"):
        st.caption("Active campus complaints grouped by recurring topics. You can add a +1 to any problem you are also experiencing.")
        complaint_texts = [
            str(complaint.get("complaint_text", "")).strip()
            for complaint in complaints
            if str(complaint.get("complaint_text", "")).strip()
        ]
        if complaint_texts:
            from duplicate_detection import find_recurring_complaint_groups

            vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
            )
            try:
                vectorizer.fit(complaint_texts)
            except ValueError:
                st.info("There are not enough searchable words to group issues yet.")
            else:
                recurring_groups = find_recurring_complaint_groups(
                    complaints,
                    vectorizer,
                )
                if recurring_groups:
                    recurring_groups = sorted(
                        recurring_groups,
                        key=lambda g: g.get("count", 0),
                        reverse=True
                    )
                    rec_limit = st.session_state.get("rec_groups_limit", 10)
                    with st.container(height=460):
                        for group in recurring_groups[:rec_limit]:
                            with st.container(border=True):
                                st.markdown(
                                    f"**{group['topic_label']}** — "
                                    f"*{group['count']} report(s)*"
                                )
                                representative = group["complaints"][0]
                                st.write(representative["complaint"])
                                st.caption(
                                    f"Status: **{representative['status']}** · "
                                    f"{representative['support_count']} "
                                    "additional +1 report(s)"
                                )
                                supported_ids = st.session_state.setdefault("supported_ids", set())
                                rep_id = int(representative["id"])
                                already_supp = rep_id in supported_ids
                                if st.button(
                                    "Already endorsed" if already_supp else "👍 +1 I'm affected too",
                                    key=f"rec_support_{representative['id']}",
                                    disabled=already_supp,
                                ):
                                    add_complaint_support(rep_id)
                                    supported_ids.add(rep_id)
                                    st.session_state["just_supported_id"] = representative["id"]
                                    st.rerun()

                    if len(recurring_groups) > rec_limit:
                        if st.button("Show 10 more", key="rec_show_more"):
                            st.session_state["rec_groups_limit"] = rec_limit + 10
                            st.rerun()
                else:
                    st.info("No open recurring issue clusters found.")
        else:
            st.info("No open recurring issue clusters found.")


# =====================================================
# NLP PIPELINE INTERACTIVE DEMO (PUBLIC)
# =====================================================

elif page == "NLP Pipeline":

    st.markdown(
        '<div class="page-heading">NLP Pipeline Demo</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="page-subtitle">Interactive walkthrough of the 7-stage Natural Language Processing pipeline.</div>',
        unsafe_allow_html=True
    )

    demo_sample_text = (
        "The Wi-Fi in C block has been down for 3 days and it is affecting our exam preparation."
    )

    with st.container(border=True):
        input_text = st.text_area(
            "Complaint Text to Process",
            value=demo_sample_text,
            height=110,
        )
        run_demo = st.button("Run pipeline", type="primary", key="nlp_pipeline_run_btn")

    if run_demo:
        cleaned_text = input_text.strip()
        if len(cleaned_text) < 10:
            st.warning("Please enter at least 10 characters to analyze.")
        else:
            try:
                with st.spinner("Processing complaint through NLP stages..."):
                    from nlp_pipeline import process_complaint as run_process_complaint

                    pipeline_res = run_process_complaint(cleaned_text)
                    st.session_state["nlp_demo_results"] = pipeline_res
                    st.session_state["nlp_demo_analyzed_text"] = cleaned_text
            except Exception as ex:
                st.error(f"Error executing NLP pipeline: {ex}")

    if "nlp_demo_results" in st.session_state:
        # Import needed resources for rendering results
        from nlp_pipeline import nlp as spacy_nlp, tfidf_vectorizer as live_tfidf
        from edit_distance import suggest_corrections
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        
        # Retrieve stored results and the cleaned text
        pipeline_res = st.session_state["nlp_demo_results"]
        cleaned_text = st.session_state.get("nlp_demo_analyzed_text", demo_sample_text)
        
        # Show caption with the analyzed text
        st.caption(f"Showing results for: {cleaned_text}")


        st.write("")
        demo_tabs = st.tabs([
            "0. Spelling Check",
            "1. Tokenization",
            "2. POS Tagging",
            "3. Named Entities",
            "4. TF-IDF",
            "5. Semantic Similarity",
            "6. Classification",
            "7. Sentiment & Emotion"
        ])

        # STAGE 0: Spelling check
        with demo_tabs[0]:
            st.caption("Syllabus: Module 1 - Foundations & Minimum Edit Distance")
            st.markdown("#### Spelling Verification (Levenshtein Distance)")
            # Known vocabulary: TF-IDF feature vocabulary + campus locations
            known_loc_words = {
                w.lower() for loc in [
                    "Block", "Library", "Hostel", "Gate", "Admin", "Academic",
                    "Auditorium", "Cafeteria", "Parking", "Lab", "Ground", "Mess"
                ] for w in loc.split()
            }
            tfidf_vocab = set(live_tfidf.vocabulary_.keys()) if hasattr(live_tfidf, "vocabulary_") and live_tfidf.vocabulary_ else set()
            combined_vocab = sorted(list(tfidf_vocab | known_loc_words))

            raw_tokens = re.findall(r"\b[A-Za-z]+\b", cleaned_text)
            spelling_rows = []
            for tok in raw_tokens:
                if len(tok) < 4 or tok.isdigit():
                    continue
                t_lower = tok.lower()
                if t_lower not in combined_vocab:
                    corrections = suggest_corrections(t_lower, combined_vocab, max_distance=2)
                    top_suggs = ", ".join([f"`{c}` (dist={d})" for c, d in corrections[:3]]) if corrections else "None within distance 2"
                    spelling_rows.append({"Token": tok, "Status": "Unknown", "Suggestions": top_suggs})

            if spelling_rows:
                st.dataframe(pd.DataFrame(spelling_rows), use_container_width=True, hide_index=True)
            else:
                st.success("No unknown words detected.")

        # STAGE 1: Tokenization and normalization
        with demo_tabs[1]:
            st.caption("Syllabus: Module 1 - Tokenization, Stop Words, and Lemmatization")
            st.markdown("#### Tokenization & Normalization")
            if spacy_nlp:
                doc = spacy_nlp(cleaned_text)
                token_data = [
                    {
                        "Token": token.text,
                        "Lowercase": token.text.lower(),
                        "Stop word?": "Yes" if token.is_stop else "No",
                        "Lemma": token.lemma_
                    }
                    for token in doc if not token.is_space
                ]
                st.dataframe(pd.DataFrame(token_data), use_container_width=True, hide_index=True)
            else:
                words = re.findall(r"\b\w+\b", cleaned_text)
                st.dataframe(pd.DataFrame([{"Token": w, "Lowercase": w.lower()} for w in words]), use_container_width=True, hide_index=True)

        # STAGE 2: POS Tagging
        with demo_tabs[2]:
            st.caption("Syllabus: Module 2 - Part-of-Speech Tagging")
            st.markdown("#### Part-of-Speech Tagging")
            if spacy_nlp:
                doc = spacy_nlp(cleaned_text)
                pos_data = [
                    {
                        "Token": token.text,
                        "POS (Universal)": token.pos_,
                        "Fine-grained Tag": token.tag_,
                        "Explanation": spacy.explain(token.tag_) or ""
                    }
                    for token in doc if not token.is_space
                ]
                st.dataframe(pd.DataFrame(pos_data), use_container_width=True, hide_index=True)
            else:
                st.info("spaCy language model not available for POS tagging.")

        # STAGE 3: Named Entities
        with demo_tabs[3]:
            st.caption("Syllabus: Module 2 - Information Extraction & Named Entity Recognition")
            st.markdown("#### Entity Extraction")
            rendered_displacy = False
            if spacy_nlp:
                doc = spacy_nlp(cleaned_text)
                if doc.ents:
                    try:
                        html_displacy = spacy.displacy.render(doc, style="ent", page=False)
                        st.components.v1.html(
                            f"<div style='font-family:DM Sans, sans-serif; padding:10px; background:#FFFFFF; border-radius:8px;'>{html_displacy}</div>",
                            height=130,
                            scrolling=True
                        )
                        rendered_displacy = True
                    except Exception:
                        rendered_displacy = False

            entities_list = pipeline_res.get("entities", [])
            if entities_list:
                st.dataframe(pd.DataFrame(entities_list), use_container_width=True, hide_index=True)
            elif not rendered_displacy:
                st.info("No specific entities or campus locations identified in text.")

        # STAGE 4: TF-IDF
        with demo_tabs[4]:
            st.caption("Syllabus: Module 3 - Vector Semantics & TF-IDF Weighting")
            st.markdown("#### Top TF-IDF Weighted Terms")
            try:
                tfidf_vec = live_tfidf.transform([cleaned_text])
                feature_names = live_tfidf.get_feature_names_out()
                tfidf_scores = tfidf_vec.toarray()[0]
                top_indices = tfidf_scores.argsort()[::-1]
                top_terms = [
                    {"Term": feature_names[idx], "TF-IDF Weight": float(tfidf_scores[idx])}
                    for idx in top_indices if tfidf_scores[idx] > 0
                ][:10]
                if top_terms:
                    top_terms_df = pd.DataFrame(top_terms)
                    st.dataframe(top_terms_df, use_container_width=True, hide_index=True)
                    st.bar_chart(top_terms_df.set_index("Term")["TF-IDF Weight"], height=220)
                else:
                    st.info("None of the words in the text appear in the TF-IDF feature vocabulary.")
            except Exception as ex:
                st.error(f"Error computing TF-IDF terms: {ex}")

        # STAGE 5: Semantic similarity
        with demo_tabs[5]:
            st.caption("Syllabus: Module 3 - Embeddings & Cosine Similarity")
            st.markdown("#### Semantic & Lexical Nearest Neighbors")
            col_sem, col_lex = st.columns(2)
            with col_sem:
                st.markdown("**Sentence-BERT Cosine Nearest 3**")
                sem_matches = pipeline_res.get("semantic_similar_complaints", [])[:3]
                if sem_matches:
                    for idx, m in enumerate(sem_matches, 1):
                        with st.container(border=True):
                            st.markdown(f"**Match #{idx}** · {m['similarity']:.1f}% similarity")
                            st.write(m.get("complaint", ""))
                            st.caption(f"Dept: {m.get('department')} · Urgency: {m.get('urgency')}")
                else:
                    st.info("No semantic reference matches found.")
            with col_lex:
                st.markdown("**TF-IDF Cosine Nearest 3**")
                tfidf_matches = pipeline_res.get("tfidf_similar_complaints", [])[:3]
                if tfidf_matches:
                    for idx, m in enumerate(tfidf_matches, 1):
                        with st.container(border=True):
                            st.markdown(f"**Match #{idx}** · {m['similarity']:.1f}% similarity")
                            st.write(m.get("complaint", ""))
                            st.caption(f"Dept: {m.get('department')} · Urgency: {m.get('urgency')}")
                else:
                    st.info("No TF-IDF reference matches found.")

        # STAGE 6: Classification
        with demo_tabs[6]:
            st.caption("Syllabus: Module 5 - Text Classification (TF-IDF 1-2-grams + Logistic Regression)")
            st.markdown("#### Department & Urgency Probabilities")
            col_d_prob, col_u_prob = st.columns(2)
            with col_d_prob:
                st.markdown("**Department Probabilities (Top 5)**")
                dept_preds = pipeline_res.get("department_predictions", [])[:5]
                if dept_preds:
                    dept_chart_df = pd.DataFrame(dept_preds)
                    dept_chart_df["Score (%)"] = dept_chart_df["confidence"].astype(float)
                    dept_chart_df.loc[dept_chart_df["Score (%)"] <= 1, "Score (%)"] *= 100
                    st.bar_chart(dept_chart_df.set_index("department")["Score (%)"], height=220)
                    top_conf = dept_chart_df.iloc[0]["Score (%)"]
                    if top_conf < 50.0:
                        st.warning(f"⚠️ Low confidence notice: Top department confidence ({top_conf:.1f}%) is below 50%. Manual review recommended.")
            with col_u_prob:
                st.markdown("**Urgency Probabilities**")
                urg_obj = pipeline_res.get("urgency", {})
                if "probabilities" in urg_obj:
                    urg_chart_df = pd.DataFrame(
                        list(urg_obj["probabilities"].items()),
                        columns=["Urgency", "Probability (%)"]
                    )
                    urg_chart_df["Probability (%)"] = urg_chart_df["Probability (%)"].astype(float)
                    urg_chart_df.loc[urg_chart_df["Probability (%)"] <= 1, "Probability (%)"] *= 100
                    st.bar_chart(urg_chart_df.set_index("Urgency")["Probability (%)"], height=220)

        # STAGE 7: Sentiment and emotion
        with demo_tabs[7]:
            st.caption("Syllabus: Modules 4 & 5 - Transformers & Sentiment Analysis")
            st.markdown("#### Tone and Affect Detection")
            col_sent_hf, col_emo_lex = st.columns(2)
            with col_sent_hf:
                st.markdown("**Sentiment Classification**")
                st.caption("cardiffnlp/twitter-roberta-base-sentiment-latest (Hugging Face pipeline, inference only)")
                sent_obj = pipeline_res.get("sentiment", {})
                s_label = sent_obj.get("sentiment", "Neutral")
                s_conf = sent_obj.get("confidence", 0)
                st.metric("Detected Sentiment", s_label, f"Confidence: {float(s_conf):.0f}%")
            with col_emo_lex:
                st.markdown("**Emotion Detection**")
                st.caption("Lexicon-based emotion cues with negation handling")
                emo_obj = pipeline_res.get("emotion", {})
                st.metric("Detected Emotion", emo_obj.get("emotion", "Neutral"))
                if emo_obj.get("cues"):
                    st.caption("Matched wording: " + ", ".join([f"`{c}`" for c in emo_obj["cues"]]))
                else:
                    st.caption("No emotion keywords triggered.")

    # Responsible AI notes
    st.write("")
    with st.expander("Responsible AI notes"):
        st.markdown("""
- **Data Privacy & Storage:** Student complaints may contain sensitive personal or campus situation information. Complaints are stored locally in the database and routed to appropriate department staff.
- **Probabilistic Outputs:** Model classifications (department, urgency, sentiment) are probabilistic estimates. Low-confidence predictions (< 55% or priority High/Critical) are flagged for human review.
- **Model Bias & Generalization:** The classifiers are trained on curated institutional complaint datasets. They may not cover all slang, multilingual expressions, or edge situations.
- **Human-in-the-Loop Governance:** Autonomous punitive or irreversible actions should never be automated solely from NLP scores; campus administrative staff must make all final operational decisions.
""")


# =====================================================
# COMPLAINT MANAGEMENT
# =====================================================

elif page == "Complaint Management":

    st.markdown(
    '<div class="page-heading">Complaint Management</div>',
    unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-subtitle">Search, filter and manage student complaints.</div>',
        unsafe_allow_html=True
    )

    if df.empty:

        st.info("No complaints available.")

    else:

        search = st.text_input(
            "Search complaints",
            placeholder="Search complaint text or ID..."
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            departments = ["All"] + sorted(
                df["department"].dropna().unique().tolist()
            )
            selected_department = st.selectbox(
                "Department", departments
            )

        with c2:
            priorities = ["All"] + sorted(
                df["priority"].dropna().unique().tolist()
            )
            selected_priority = st.selectbox(
                "Priority", priorities
            )

        with c3:
            statuses = ["All", "Pending", "In Progress", "Resolved"]
            selected_status = st.selectbox(
                "Status", statuses
            )

        with c4:
            sentiments = ["All"] + sorted(
                df["sentiment"].dropna().astype(str).unique().tolist()
            )
            if df["sentiment"].isna().any():
                sentiments.append("Not analyzed")
            selected_sentiment = st.selectbox(
                "Sentiment", sentiments
            )

        filtered = df.copy()

        if search:
            filtered = filtered[
                filtered["complaint_text"].fillna("").str.contains(
                    search, case=False, na=False, regex=False
                )
                |
                filtered["id"].astype(str).str.contains(
                    search, case=False, na=False, regex=False
                )
            ]

        if selected_department != "All":
            filtered = filtered[
                filtered["department"] == selected_department
            ]

        if selected_priority != "All":
            filtered = filtered[
                filtered["priority"] == selected_priority
            ]

        if selected_status != "All":
            filtered = filtered[
                filtered["status"] == selected_status
            ]

        if selected_sentiment == "Not analyzed":
            filtered = filtered[filtered["sentiment"].isna()]
        elif selected_sentiment != "All":
            filtered = filtered[
                filtered["sentiment"] == selected_sentiment
            ]

        current_filters = (
            search,
            selected_department,
            selected_priority,
            selected_status,
            selected_sentiment,
        )
        if st.session_state.get("mgmt_filters") != current_filters:
            st.session_state["mgmt_filters"] = current_filters
            st.session_state["mgmt_page"] = 1

        PAGE_SIZE = 10
        total_items = len(filtered)
        total_pages = max(1, (total_items + PAGE_SIZE - 1) // PAGE_SIZE)
        current_page_num = min(max(1, st.session_state.get("mgmt_page", 1)), total_pages)
        st.session_state["mgmt_page"] = current_page_num

        start_idx = (current_page_num - 1) * PAGE_SIZE
        end_idx = min(start_idx + PAGE_SIZE, total_items)
        page_items = filtered.iloc[start_idx:end_idx]

        st.caption(
            f"Showing {len(page_items)} of {total_items} matching complaints ({len(df)} total)"
        )

        for _, complaint in page_items.iterrows():

            with st.expander(
                f"Complaint #{complaint['id']} | "
                f"{complaint['department']} | "
                f"{complaint['priority']}"
            ):

                st.write(complaint["complaint_text"])

                a, b, c, d = st.columns(4)

                a.write(f"**Department:** {complaint['department']}")
                b.write(f"**Urgency:** {complaint['urgency']}")
                c.write(f"**Priority:** {complaint['priority']}")
                sentiment = complaint.get("sentiment")
                sentiment_confidence = complaint.get("sentiment_confidence")
                if pd.notna(sentiment):
                    confidence_text = (
                        f" ({float(sentiment_confidence):.0f}%)"
                        if pd.notna(sentiment_confidence)
                        else ""
                    )
                    d.write(f"**Sentiment:** {sentiment}{confidence_text}")
                else:
                    d.write("**Sentiment:** Not analyzed")

                st.write(
                    f"**Submitted:** {complaint['submitted_at']}"
                )
                support_count = int(
                    complaint.get("support_count", 0) or 0
                )
                if support_count:
                    st.write(
                        f"**Additional +1 reports:** {support_count}"
                    )

                current_status = complaint.get("status", "Pending")

                options = ["Pending", "In Progress", "Resolved"]

                if current_status not in options:
                    current_status = "Pending"

                new_status = st.selectbox(
                    "Update status",
                    options,
                    index=options.index(current_status),
                    key=f"status_{complaint['id']}"
                )

                if st.button(
                    "Save Status",
                    key=f"save_{complaint['id']}"
                ):

                    updated = update_complaint_status(
                        int(complaint["id"]),
                        new_status
                    )

                    if updated:
                        st.success("Status updated successfully.")
                        st.rerun()
                    else:
                        st.error("Could not update the complaint.")

        if total_pages > 1:
            st.write("")
            col_prev, col_info, col_next = st.columns([1, 2, 1])
            with col_prev:
                if st.button("Previous", key="mgmt_prev_page", disabled=(current_page_num <= 1), use_container_width=True):
                    st.session_state["mgmt_page"] = current_page_num - 1
                    st.rerun()
            with col_info:
                st.markdown(
                    f"<div style='text-align:center; padding-top:6px; font-weight:600;'>Page {current_page_num} of {total_pages}</div>",
                    unsafe_allow_html=True
                )
            with col_next:
                if st.button("Next", key="mgmt_next_page", disabled=(current_page_num >= total_pages), use_container_width=True):
                    st.session_state["mgmt_page"] = current_page_num + 1
                    st.rerun()





# =====================================================
# REPORTS
# =====================================================

elif page == "Reports":

    st.markdown(
        '<div class="page-heading">Reports & Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-subtitle">Department performance audit, resolution tracking, and executive briefing.</div>',
        unsafe_allow_html=True
    )

    if df.empty:

        st.info("Reports will appear once complaints are submitted.")

    else:

        report_counts = 1 + df["support_count"].fillna(0).astype(int)
        total = int(report_counts.sum())
        pending = int(report_counts[df["status"].eq("Pending")].sum())
        in_progress = int(report_counts[df["status"].eq("In Progress")].sum())
        resolved = int(report_counts[df["status"].eq("Resolved")].sum())
        resolution_rate = (resolved / total * 100) if total else 0.0

        high_prio_mask = df["priority"].isin(["Critical", "High"]) & df["status"].ne("Resolved")
        critical_backlog = int(report_counts[high_prio_mask].sum())
        active_departments = df["department"].nunique()

        # 1. KPI CARDS (CLEAN & PRACTICAL)
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "TOTAL COMPLAINTS",
                total,
                "📋",
                "#E8EDF8",
                f"{len(df)} distinct submissions"
            )

        with c2:
            metric_card(
                "RESOLUTION RATE",
                f"{resolution_rate:.0f}%",
                "📈",
                "#E2F4E9" if resolution_rate >= 50 else "#FFF4D6",
                f"{resolved} of {total} resolved"
            )

        with c3:
            metric_card(
                "PENDING BACKLOG",
                pending,
                "⏳",
                "#FCE8E7" if pending > 0 else "#E2F4E9",
                f"{critical_backlog} high priority" if critical_backlog > 0 else "0 high priority"
            )

        with c4:
            metric_card(
                "DEPARTMENTS",
                active_departments,
                "🏢",
                "#E8EDF8",
                "Units with active reports"
            )

        st.divider()

        tab_overview, tab_depts, tab_emotions, tab_export = st.tabs([
            "Overview",
            "Departments",
            "Emotions",
            "Export",
        ])

        with tab_overview:
            st.markdown("### 📋 Executive Summary")

            department_totals = (
                df.assign(report_count=report_counts)
                .groupby("department")["report_count"]
                .sum()
                .sort_values(ascending=False)
            )
            top_dept = department_totals.index[0] if not department_totals.empty else "N/A"
            top_dept_count = int(department_totals.iloc[0]) if not department_totals.empty else 0
            top_dept_pct = (top_dept_count / total * 100) if total else 0

            known_locations = [
                "Block A", "Block B", "Block C", "Block D", "Block E", "Hostel",
                "Girls Hostel", "Boys Hostel", "Library", "Cafeteria", "Mess",
                "Auditorium", "Science Lab", "Computer Lab", "Parking Area", "Admin Block"
            ]
            location_counts = {}
            for text, report_count in zip(
                df["complaint_text"].fillna(""),
                report_counts,
            ):
                for loc in known_locations:
                    if re.search(r"\b" + re.escape(loc) + r"\b", text, re.IGNORECASE):
                        location_counts[loc] = (
                            location_counts.get(loc, 0) + int(report_count)
                        )

            top_location = max(location_counts, key=location_counts.get) if location_counts else None
            top_location_hits = location_counts.get(top_location, 0) if top_location else 0

            crit_pending_depts = [str(d) for d in df[high_prio_mask]["department"].unique() if pd.notna(d)]
            crit_pending_str = ", ".join(crit_pending_depts) if crit_pending_depts else "None"

            with st.container(border=True):
                b1, b2 = st.columns(2)
                with b1:
                    if critical_backlog > 0:
                        st.markdown(f"🚨 **Urgent Backlog:** **{critical_backlog}** high-priority complaints pending in **{crit_pending_str}**.")
                    else:
                        st.markdown("✅ **Priority Status:** No critical or high-priority complaints are currently pending.")

                    st.markdown(f"🏢 **Top Department:** **{top_dept}** represents **{top_dept_pct:.0f}%** of total volume ({top_dept_count} complaints).")

                with b2:
                    if top_location:
                        st.markdown(f"📍 **Infrastructure Hotspot:** **{top_location}** ({top_location_hits} incident reports recorded).")
                    else:
                        st.markdown("📍 **Campus Distribution:** Reports currently span general services with no facility cluster.")

                    st.markdown(f"⚡ **Throughput:** Campus-wide resolution sits at **{resolution_rate:.0f}%** ({resolved} closed, {pending} pending).")

        # Prepare department scorecard dataframe for Departments and Export tabs
        scorecard_rows = []
        for dept_name, group in df.groupby("department"):
            g_counts = 1 + group["support_count"].fillna(0).astype(int)
            g_total = int(g_counts.sum())
            g_resolved = int(g_counts[group["status"].eq("Resolved")].sum())
            g_pending = int(g_counts[group["status"].eq("Pending")].sum())
            g_in_prog = int(g_counts[group["status"].eq("In Progress")].sum())
            g_crit = int(g_counts[group["priority"].isin(["Critical", "High"])].sum())
            g_rate = (g_resolved / g_total * 100) if g_total else 0.0

            if g_rate >= 70:
                health = "🟢 On Track"
            elif g_rate >= 40:
                health = "🟡 Needs Attention"
            else:
                health = "🔴 Backlog" if g_pending > 0 else "🟠 In Progress"

            scorecard_rows.append({
                "Department": dept_name,
                "Total Complaints": g_total,
                "Critical / High": g_crit,
                "Pending": g_pending,
                "In Progress": g_in_prog,
                "Resolved": g_resolved,
                "Resolution Rate": f"{g_rate:.0f}%",
                "Status": health
            })

        scorecard_df = pd.DataFrame(scorecard_rows).sort_values("Total Complaints", ascending=False)

        with tab_depts:
            st.markdown("### 🏢 Department Performance")
            st.dataframe(
                scorecard_df,
                use_container_width=True,
                hide_index=True
            )

            st.write("")
            with st.container(border=True):
                st.markdown("**Resolution by Department**")
                chart_data = scorecard_df.set_index("Department")[["Resolved", "Pending", "In Progress"]]
                st.bar_chart(
                    chart_data,
                    color=["#28734A", "#B43F39", "#4164AD"],
                    height=260
                )

        with tab_emotions:
            st.markdown("### 🎭 Reported Emotions")
            with st.container(border=True):
                if "emotion" in df.columns:
                    emotion_counts = (
                        df.assign(report_count=report_counts)
                        .dropna(subset=["emotion"])
                        .groupby("emotion")["report_count"]
                        .sum()
                        .sort_values(ascending=False)
                    )
                else:
                    emotion_counts = pd.Series(dtype="int64")

                if not emotion_counts.empty:
                    st.bar_chart(
                        emotion_counts,
                        color="#E8C96B",
                        horizontal=True,
                        height=260
                    )
                else:
                    st.info(
                        "No emotion results are stored for these complaints yet. "
                        "Older complaints are not analyzed retroactively; "
                        "new submissions will appear here."
                    )

        with tab_export:
            st.markdown("### 📥 Reports & Export")

            current_date = datetime.now().strftime("%B %d, %Y")
            executive_memo = f"""================================================================================
CAMPUSPULSE: EXECUTIVE COMPLAINT INTELLIGENCE REPORT
Date: {current_date}
================================================================================

1. OVERVIEW
--------------------------------------------------------------------------------
- Total Recorded Complaints: {total}
- Campus Resolution Rate: {resolution_rate:.0f}% ({resolved} resolved, {pending} pending, {in_progress} in progress)
- High-Priority Backlog: {critical_backlog} complaint(s)
- Primary Department by Volume: {top_dept} ({top_dept_count} complaints, {top_dept_pct:.0f}%)

2. DEPARTMENT AUDIT
--------------------------------------------------------------------------------
"""
            for _, row in scorecard_df.iterrows():
                executive_memo += (
                    f"- {row['Department']:<22} | Total: {row['Total Complaints']:<3} | "
                    f"Resolved: {row['Resolved']:<3} ({row['Resolution Rate']:<5}) | "
                    f"Pending: {row['Pending']:<3} | Status: {row['Status']}\n"
                )

            executive_memo += f"""
3. RECOMMENDED ACTIONS
--------------------------------------------------------------------------------
- Address the {pending} pending issue(s), prioritizing any critical maintenance or safety items.
- Ensure {top_dept} has sufficient staff allocation to maintain timely turnaround.

================================================================================
CONFIDENTIAL - CAMPUSPULSE GOVERNANCE REPORT
================================================================================
"""

            with st.expander("Preview Executive Briefing Memo", expanded=True):
                st.text(executive_memo)

            exp1, exp2 = st.columns(2)

            with exp1:
                st.download_button(
                    "📄 Download Executive Briefing (.txt)",
                    data=executive_memo,
                    file_name=f"CampusPulse_Executive_Report_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    type="primary",
                    use_container_width=True
                )

            with exp2:
                export_df = df.drop(
                    columns=[
                        "department_predictions",
                        "keywords",
                        "entities",
                        "semantic_matches",
                        "tfidf_matches"
                    ],
                    errors="ignore"
                )
                csv = export_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "📊 Download Complaint Data (CSV)",
                    data=csv,
                    file_name="campuspulse_complaints.csv",
                    mime="text/csv",
                    use_container_width=True
                )

elif page == "N-gram Analysis":
    st.markdown("""<div class='page-heading'>N‑gram Analysis</div>""", unsafe_allow_html=True)
    st.markdown("""<div class='page-subtitle'>Explore most frequent word sequences in the complaint corpus.</div>""", unsafe_allow_html=True)

    # Use the existing DataFrame `df` loaded earlier (contains complaint_text)
    if df.empty:
        st.info("No complaint data available to analyze.")
    else:
        texts = df["complaint_text"].fillna("").astype(str).tolist()
        ngram_option = st.selectbox(
            "Select n‑gram size",
            ["Unigrams", "Bigrams", "Trigrams"],
            index=0,
        )
        n = {"Unigrams": 1, "Bigrams": 2, "Trigrams": 3}[ngram_option]
        vectorizer = CountVectorizer(ngram_range=(n, n), stop_words="english")
        X = vectorizer.fit_transform(texts)
        # Sum frequencies of each n‑gram
        sums = X.sum(axis=0)
        freqs = [(ngram, int(sums[0, idx])) for ngram, idx in vectorizer.vocabulary_.items()]
        freqs.sort(key=lambda x: x[1], reverse=True)
        top_n = 20
        top_ngrams = freqs[:top_n]
        if top_ngrams:
            ngram_df = pd.DataFrame(top_ngrams, columns=["N‑gram", "Count"]).reset_index(drop=True)
            st.dataframe(ngram_df, use_container_width=True, hide_index=True)
        else:
            st.info("No n‑grams could be extracted.")

        st.markdown("---")
        st.markdown("### N-gram language model")
        st.caption("Module 2: N-gram Language Modeling & Smoothing")

        if len(texts) < 10:
            st.info("At least 10 complaints are required to train the language model and calculate held-out perplexity.")
        else:
            import random
            from ngram_lm import BigramLanguageModel

            smoothing_choice = st.selectbox(
                "Smoothing method",
                ["None (Maximum Likelihood)", "Laplace (Add-1)", "Add-k"],
                index=1
            )
            k_val = 1.0
            if smoothing_choice == "Add-k":
                k_val = st.slider("Smoothing parameter k", min_value=0.01, max_value=1.0, value=0.1, step=0.01)
            elif smoothing_choice == "None (Maximum Likelihood)":
                k_val = 0.0

            smoothing_key = "laplace" if "Laplace" in smoothing_choice else ("add-k" if "Add-k" in smoothing_choice else "none")
            active_model = BigramLanguageModel(smoothing=smoothing_key, k=k_val)
            active_model.train(texts)

            pred_col1, pred_col2 = st.columns([1, 1])
            with pred_col1:
                st.markdown("#### Next-word suggestions")
                prev_word_input = st.text_input("Enter previous word", value="the")
                if prev_word_input.strip():
                    candidates = active_model.next_word_candidates(prev_word_input.strip(), top_n=5)
                    if candidates:
                        cand_df = pd.DataFrame(
                            [{"Next Word": w, "P(w | prev)": f"{p:.4f}", "Probability": p} for w, p in candidates]
                        )
                        st.dataframe(cand_df[["Next Word", "P(w | prev)"]], use_container_width=True, hide_index=True)
                        st.bar_chart(cand_df.set_index("Next Word")["Probability"], height=180)
                    else:
                        st.info(f"No suggestions found for '{prev_word_input}'.")

            with pred_col2:
                st.markdown("#### Perplexity evaluation (80/20 train/held-out split)")
                # Deterministic split with fixed seed
                seeded_texts = list(texts)
                rng = random.Random(42)
                rng.shuffle(seeded_texts)
                split_idx = int(len(seeded_texts) * 0.8)
                train_texts = seeded_texts[:split_idx]
                test_texts = seeded_texts[split_idx:]

                eval_models = [
                    ("None (Unsmoothed)", BigramLanguageModel(smoothing="none")),
                    ("Laplace (Add-1)", BigramLanguageModel(smoothing="laplace")),
                    (f"Add-k (k={k_val:.2f})", BigramLanguageModel(smoothing="add-k", k=k_val)),
                ]

                ppl_rows = []
                for label, m in eval_models:
                    m.train(train_texts)
                    ppl = m.perplexity(test_texts)
                    if ppl is None or math.isinf(ppl):
                        display_ppl = "infinite (unseen bigrams)"
                    else:
                        display_ppl = f"{ppl:.2f}"
                    ppl_rows.append({"Smoothing Method": label, "Perplexity": display_ppl})

                st.dataframe(pd.DataFrame(ppl_rows), use_container_width=True, hide_index=True)
                st.caption(
                    f"Evaluated on {len(test_texts)} held-out complaints ({len(train_texts)} train complaints). "
                    "Lower perplexity indicates better predictive generalization."
                )

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    CAMPUSPULSE &nbsp; • &nbsp; SMARTER COMPLAINT MANAGEMENT
</div>
""", unsafe_allow_html=True)
