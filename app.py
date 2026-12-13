import json
import os
import sqlite3
from datetime import datetime
import joblib
import pandas as pd
import requests
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request

load_dotenv()

app = Flask(__name__)
DB_PATH = "scalepulse.db"
MODEL_PATH = "models/lead_scorer.pkl"
METRICS_PATH = "models/metrics.json"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-2.5-flash"

lead_model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def score_lead_ml(lead):
    if lead_model is None:
        return 65, "Warm", ["Default heuristic score"]

    row = pd.DataFrame([{
        "source": lead["source"],
        "industry": lead["industry"],
        "company_size": lead["company_size"],
        "website_visits": int(lead["website_visits"]),
        "time_on_site_min": float(lead["time_on_site_min"]),
        "emails_opened": int(lead["emails_opened"]),
        "demo_requested": int(lead["demo_requested"]),
        "budget_inr_k": int(lead["budget_inr_k"]),
    }])
    prob = float(lead_model.predict_proba(row)[0][1])
    score = int(round(prob * 100))
    tier = "Hot" if score >= 70 else ("Warm" if score >= 45 else "Cold")

    reasons = []
    if int(lead["demo_requested"]) == 1:
        reasons.append("Requested product demo")
    if int(lead["website_visits"]) >= 8:
        reasons.append("High website engagement")
    if int(lead["emails_opened"]) >= 4:
        reasons.append("Strong email open rate")
    if int(lead["budget_inr_k"]) >= 250:
        reasons.append("High budget bracket")
    if lead["source"] in ("Referral", "LinkedIn"):
        reasons.append("High-converting channel")
    if not reasons:
        reasons.append("Early-stage lead; needs nurturing")

    return score, tier, reasons[:3]


def call_gemini(prompt, fallback_text):
    if not GEMINI_API_KEY or GEMINI_API_KEY == "paste_your_key_here":
        return fallback_text, "Smart Template Engine (Offline)"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 900},
    }
    try:
        res = requests.post(url, json=payload, timeout=18)
        if res.status_code == 200:
            data = res.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return text.strip(), f"Gemini API ({GEMINI_MODEL})"
    except Exception:
        pass
    return fallback_text, "Smart Template Engine (Fallback)"


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS leads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            company TEXT NOT NULL,
            source TEXT NOT NULL,
            industry TEXT NOT NULL,
            company_size TEXT NOT NULL,
            website_visits INTEGER DEFAULT 3,
            time_on_site_min REAL DEFAULT 5.0,
            emails_opened INTEGER DEFAULT 1,
            demo_requested INTEGER DEFAULT 0,
            budget_inr_k INTEGER DEFAULT 100,
            stage TEXT DEFAULT 'New',
            ai_score INTEGER DEFAULT 50,
            tier TEXT DEFAULT 'Warm',
            score_reasons TEXT DEFAULT '[]',
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS followups (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lead_id INTEGER,
            lead_name TEXT,
            channel TEXT,
            message TEXT,
            engine TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS content_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content_type TEXT,
            topic TEXT,
            tone TEXT,
            output TEXT,
            engine TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS social_posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            platform TEXT NOT NULL,
            scheduled_date TEXT NOT NULL,
            scheduled_time TEXT NOT NULL,
            caption TEXT NOT NULL,
            hashtags TEXT DEFAULT '',
            status TEXT DEFAULT 'Scheduled'
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS campaigns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            goal TEXT NOT NULL,
            budget_inr INTEGER NOT NULL,
            duration_days INTEGER NOT NULL,
            plan_text TEXT NOT NULL,
            engine TEXT,
            created_at TEXT NOT NULL
        )
    """)

    if cur.execute("SELECT COUNT(*) FROM leads").fetchone()[0] == 0:
        seed_leads = [
            ("Arjun Mehta", "arjun@kisanmart.in", "KisanMart Tech", "Referral", "E-Commerce", "51-200", 14, 18.5, 6, 1, 500, "Qualified"),
            ("Priya Nair", "priya@finpulse.co", "FinPulse Solutions", "LinkedIn", "FinTech", "11-50", 11, 14.2, 5, 1, 250, "Contacted"),
            ("Karthik Subramanian", "karthik@eduspark.in", "EduSpark Academy", "Website", "EdTech", "11-50", 8, 9.4, 3, 1, 100, "Qualified"),
            ("Sneha Kulkarni", "sneha@medbridge.in", "MedBridge Clinics", "Google Ads", "Healthcare", "200+", 12, 16.0, 4, 1, 1000, "Converted"),
            ("Rohan Verma", "rohan@cloudnest.io", "CloudNest SaaS", "LinkedIn", "SaaS", "51-200", 6, 7.5, 2, 0, 250, "Contacted"),
            ("Divya Krishnan", "divya@fabloom.in", "FabLoom Retail", "Instagram", "Retail", "1-10", 4, 3.2, 1, 0, 50, "New"),
            ("Vikramaditya Rao", "vikram@quickship.in", "QuickShip Logistics", "Cold Email", "SaaS", "11-50", 2, 1.8, 0, 0, 50, "New"),
            ("Ananya Sharma", "ananya@glowkart.in", "GlowKart D2C", "Website", "E-Commerce", "11-50", 9, 11.0, 4, 0, 100, "Converted"),
        ]
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        for l in seed_leads:
            lead_dict = {
                "source": l[3], "industry": l[4], "company_size": l[5],
                "website_visits": l[6], "time_on_site_min": l[7],
                "emails_opened": l[8], "demo_requested": l[9], "budget_inr_k": l[10]
            }
            score, tier, reasons = score_lead_ml(lead_dict)
            cur.execute("""
                INSERT INTO leads (name, email, company, source, industry, company_size,
                    website_visits, time_on_site_min, emails_opened, demo_requested,
                    budget_inr_k, stage, ai_score, tier, score_reasons, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (*l, score, tier, json.dumps(reasons), now))

    if cur.execute("SELECT COUNT(*) FROM social_posts").fetchone()[0] == 0:
        seed_posts = [
            ("LinkedIn", "2026-12-15", "10:00", "How Indian SMBs are cutting lead response time by 60% using AI lead scoring.", "#B2B #AIMarketing #SaaSIndia", "Published"),
            ("Instagram", "2026-12-16", "18:30", "3 signs your sales team is chasing cold leads instead of closing hot deals.", "#StartupGrowth #DigitalMarketing #AI", "Scheduled"),
            ("X (Twitter)", "2026-12-17", "11:15", "Stop juggling 6 marketing tools. Automate scoring, follow-ups, and campaigns in one place.", "#MarTech #BuildInPublic #Growth", "Scheduled"),
            ("LinkedIn", "2026-12-18", "09:30", "Case Study: Turning 1,500 raw inquiries into a 3x qualified pipeline in 30 days.", "#RevenueOps #CRM #LeadGen", "Scheduled"),
        ]
        cur.executemany("""
            INSERT INTO social_posts (platform, scheduled_date, scheduled_time, caption, hashtags, status)
            VALUES (?, ?, ?, ?, ?, ?)
        """, seed_posts)

    conn.commit()
    conn.close()


@app.route("/")
def index():
    return render_template("index.html")


# --- 1 & 2. LEADS + AI LEAD SCORING + BULK CSV ---
@app.route("/api/leads", methods=["GET", "POST"])
def leads_api():
    conn = get_db()
    if request.method == "GET":
        rows = conn.execute("SELECT * FROM leads ORDER BY ai_score DESC, id DESC").fetchall()
        conn.close()
        result = []
        for r in rows:
            d = dict(r)
            d["score_reasons"] = json.loads(d["score_reasons"])
            result.append(d)
        return jsonify(result)

    data = request.json
    score, tier, reasons = score_lead_ml(data)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    cur = conn.execute("""
        INSERT INTO leads (name, email, company, source, industry, company_size,
            website_visits, time_on_site_min, emails_opened, demo_requested,
            budget_inr_k, stage, ai_score, tier, score_reasons, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data["name"], data["email"], data["company"], data["source"],
        data["industry"], data["company_size"], int(data["website_visits"]),
        float(data["time_on_site_min"]), int(data["emails_opened"]),
        int(data["demo_requested"]), int(data["budget_inr_k"]),
        data.get("stage", "New"), score, tier, json.dumps(reasons), now
    ))
    conn.commit()
    lead_id = cur.lastrowid
    conn.close()
    return jsonify({"id": lead_id, "ai_score": score, "tier": tier, "score_reasons": reasons}), 201


@app.route("/api/leads/<int:lead_id>", methods=["PATCH", "DELETE"])
def lead_detail(lead_id):
    conn = get_db()
    if request.method == "DELETE":
        conn.execute("DELETE FROM leads WHERE id = ?", (lead_id,))
        conn.commit()
        conn.close()
        return jsonify({"deleted": True})

    stage = request.json.get("stage")
    conn.execute("UPDATE leads SET stage = ? WHERE id = ?", (stage, lead_id))
    conn.commit()
    conn.close()
    return jsonify({"updated": True, "stage": stage})


@app.route("/api/leads/sample-csv", methods=["GET"])
def sample_leads_csv():
    csv_data = (
        "name,email,company,source,industry,company_size,website_visits,time_on_site_min,emails_opened,demo_requested,budget_inr_k,stage\n"
        "Meera Krishnan,meera@zenpay.in,ZenPay FinTech,Referral,FinTech,51-200,15,21.5,7,1,500,Qualified\n"
        "Siddharth Joshi,sid@craftbox.co,CraftBox D2C,LinkedIn,E-Commerce,11-50,10,12.0,4,1,250,Contacted\n"
        "Neha Agarwal,neha@brightedu.in,BrightEdu Labs,Website,EdTech,11-50,7,8.5,3,0,100,New\n"
        "Karan Malhotra,karan@medisync.in,MediSync Health,Google Ads,Healthcare,200+,13,17.0,5,1,1000,Qualified\n"
        "Pooja Iyer,pooja@localmart.in,LocalMart Retail,Cold Email,Retail,1-10,2,2.0,0,0,25,New\n"
    )
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=scalepulse_sample_leads.csv"},
    )


@app.route("/api/leads/bulk", methods=["POST"])
def bulk_upload_leads():
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded"}), 400

    file = request.files["file"]
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({"error": f"Invalid CSV file: {str(e)}"}), 400

    conn = get_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    counts = {"inserted": 0, "Hot": 0, "Warm": 0, "Cold": 0}

    for _, r in df.iterrows():
        lead = {
            "name": str(r.get("name", "Unknown Lead")),
            "email": str(r.get("email", "contact@company.in")),
            "company": str(r.get("company", "SMB Corp")),
            "source": str(r.get("source", "Website")),
            "industry": str(r.get("industry", "SaaS")),
            "company_size": str(r.get("company_size", "11-50")),
            "website_visits": int(r.get("website_visits", 5)) if pd.notna(r.get("website_visits")) else 5,
            "time_on_site_min": float(r.get("time_on_site_min", 6.0)) if pd.notna(r.get("time_on_site_min")) else 6.0,
            "emails_opened": int(r.get("emails_opened", 2)) if pd.notna(r.get("emails_opened")) else 2,
            "demo_requested": int(r.get("demo_requested", 0)) if pd.notna(r.get("demo_requested")) else 0,
            "budget_inr_k": int(r.get("budget_inr_k", 100)) if pd.notna(r.get("budget_inr_k")) else 100,
            "stage": str(r.get("stage", "New")) if pd.notna(r.get("stage")) else "New",
        }
        score, tier, reasons = score_lead_ml(lead)
        conn.execute("""
            INSERT INTO leads (name, email, company, source, industry, company_size,
                website_visits, time_on_site_min, emails_opened, demo_requested,
                budget_inr_k, stage, ai_score, tier, score_reasons, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            lead["name"], lead["email"], lead["company"], lead["source"],
            lead["industry"], lead["company_size"], lead["website_visits"],
            lead["time_on_site_min"], lead["emails_opened"], lead["demo_requested"],
            lead["budget_inr_k"], lead["stage"], score, tier, json.dumps(reasons), now
        ))
        counts["inserted"] += 1
        counts[tier] += 1

    conn.commit()
    conn.close()
    return jsonify(counts), 201


# --- 3. AUTOMATED FOLLOW-UP ASSISTANT ---
@app.route("/api/followup", methods=["POST"])
def generate_followup():
    data = request.json
    lead_id = data.get("lead_id")
    channel = data.get("channel", "Email")
    goal = data.get("goal", "Schedule a 15-minute product demo")

    conn = get_db()
    lead = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
    if not lead:
        conn.close()
        return jsonify({"error": "Lead not found"}), 404

    prompt = (
        f"Write a concise, high-converting {channel} follow-up message for B2B lead {lead['name']} "
        f"at {lead['company']} ({lead['industry']}, {lead['company_size']} employees). "
        f"Lead source: {lead['source']}. Current stage: {lead['stage']}. AI conversion score: {lead['ai_score']}/100 ({lead['tier']}). "
        f"Goal: {goal}. Keep it natural, personalised, and end with a clear call-to-action."
    )
    fallback = (
        f"Subject: Quick next step for {lead['company']} ({lead['industry']})\n\n"
        f"Hi {lead['name']},\n\n"
        f"Thanks for engaging with us via {lead['source']}. Given {lead['company']}'s focus in {lead['industry']} "
        f"and your interest so far (Stage: {lead['stage']}), I'd love to help you hit your Q1 growth targets.\n\n"
        f"Goal: {goal}\n"
        f"Would Thursday at 11:30 AM IST or Friday at 4:00 PM IST work for a quick 15-minute walkthrough?\n\n"
        f"Best regards,\nScalePulse AI Growth Team"
    ) if channel == "Email" else (
        f"Hi {lead['name']}! Reaching out regarding your recent interest from {lead['source']} for {lead['company']}. "
        f"We'd love to help you {goal.lower()}. Are you free for a quick 10-min call tomorrow at 11 AM IST?"
    )

    msg, engine = call_gemini(prompt, fallback)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    conn.execute("""
        INSERT INTO followups (lead_id, lead_name, channel, message, engine, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (lead_id, lead["name"], channel, msg, engine, now))
    conn.commit()
    conn.close()
    return jsonify({"message": msg, "engine": engine, "lead_name": lead["name"]})


# --- 4. AI CONTENT MARKETING ASSISTANT ---
@app.route("/api/content", methods=["POST"])
def generate_content():
    data = request.json
    ctype = data.get("content_type", "SEO Blog Outline")
    topic = data.get("topic", "AI Marketing Automation for Indian SMBs")
    audience = data.get("audience", "Startup founders and marketing managers")
    tone = data.get("tone", "Professional & Persuasive")

    prompt = (
        f"Act as a senior growth marketer. Create a {ctype} about '{topic}' "
        f"for the target audience: {audience}. Tone: {tone}. "
        f"Make it actionable, structured with bullet points, and ready to publish."
    )
    fallback = (
        f"### {ctype}: {topic}\n"
        f"**Target Audience:** {audience} | **Tone:** {tone}\n\n"
        f"**Hook / Headline:**\n"
        f"Stop Losing High-Intent Leads: How {topic} Drives 3x Faster Conversions\n\n"
        f"**Key Value Points:**\n"
        f"- Identify ready-to-buy prospects instantly with predictive ML lead scoring.\n"
        f"- Eliminate manual follow-up delays with personalised multi-channel outreach.\n"
        f"- Unify content creation, social scheduling, and ROI tracking in one dashboard.\n\n"
        f"**Call to Action:**\n"
        f"Book a free 15-minute demo today and launch your first automated campaign this week."
    )

    output, engine = call_gemini(prompt, fallback)
    conn = get_db()
    conn.execute("""
        INSERT INTO content_items (content_type, topic, tone, output, engine, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (ctype, topic, tone, output, engine, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    conn.close()
    return jsonify({"output": output, "engine": engine})


# --- 5. SOCIAL MEDIA CONTENT PLANNER ---
@app.route("/api/posts", methods=["GET", "POST"])
def posts_api():
    conn = get_db()
    if request.method == "GET":
        rows = conn.execute("SELECT * FROM social_posts ORDER BY scheduled_date ASC, scheduled_time ASC").fetchall()
        conn.close()
        return jsonify([dict(r) for r in rows])

    d = request.json
    conn.execute("""
        INSERT INTO social_posts (platform, scheduled_date, scheduled_time, caption, hashtags, status)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (d["platform"], d["scheduled_date"], d["scheduled_time"], d["caption"], d.get("hashtags", ""), "Scheduled"))
    conn.commit()
    conn.close()
    return jsonify({"created": True}), 201


@app.route("/api/posts/<int:post_id>", methods=["PATCH", "DELETE"])
def post_detail(post_id):
    conn = get_db()
    if request.method == "DELETE":
        conn.execute("DELETE FROM social_posts WHERE id = ?", (post_id,))
    else:
        status = request.json.get("status", "Published")
        conn.execute("UPDATE social_posts SET status = ? WHERE id = ?", (status, post_id))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/posts/suggest", methods=["POST"])
def suggest_post():
    d = request.json
    platform = d.get("platform", "LinkedIn")
    topic = d.get("topic", "Product Launch")
    prompt = f"Write a short, engaging {platform} post about '{topic}' with 4 relevant hashtags at the end."
    fallback = f"Excited to share our latest update on {topic}! Helping growing teams work smarter, close faster, and scale effortlessly. #ScalePulseAI #Growth #AIMarketing #SaaS"
    text, engine = call_gemini(prompt, fallback)
    return jsonify({"caption": text, "engine": engine})


# --- 6. AI MARKETING CAMPAIGN GENERATOR ---
@app.route("/api/campaigns", methods=["GET", "POST"])
def campaigns_api():
    conn = get_db()
    if request.method == "GET":
        rows = conn.execute("SELECT * FROM campaigns ORDER BY id DESC").fetchall()
        conn.close()
        return jsonify([dict(r) for r in rows])

    d = request.json
    name = d["name"]
    goal = d["goal"]
    budget = int(d["budget_inr"])
    days = int(d["duration_days"])

    prompt = (
        f"Create a structured marketing campaign blueprint for '{name}'.\n"
        f"Goal: {goal}\nBudget: ₹{budget:,}\nDuration: {days} days.\n"
        f"Include: 1) Target Persona, 2) Channel Budget Split (in ₹ and %), "
        f"3) Week-by-Week Execution Plan, 4) 2 High-Converting Ad Headlines, 5) Expected KPIs."
    )
    fallback = (
        f"CAMPAIGN BLUEPRINT: {name}\n"
        f"Goal: {goal} | Budget: ₹{budget:,} | Duration: {days} Days\n\n"
        f"1. TARGET PERSONA\n"
        f"- Decision makers (Founders, Marketing Heads) at Indian SMBs (10–200 employees) seeking faster ROI.\n\n"
        f"2. CHANNEL BUDGET SPLIT\n"
        f"- LinkedIn & Google Search Ads (45%): ₹{int(budget*0.45):,}\n"
        f"- Instagram & Retargeting Ads (30%): ₹{int(budget*0.30):,}\n"
        f"- Email Automation & Content Boost (15%): ₹{int(budget*0.15):,}\n"
        f"- A/B Testing Buffer (10%): ₹{int(budget*0.10):,}\n\n"
        f"3. EXECUTION TIMELINE\n"
        f"- Phase 1 (Days 1–{max(3, days//3)}): Landing page launch, lead magnet push, awareness creatives.\n"
        f"- Phase 2 (Mid-Campaign): Retarget website visitors, trigger AI lead scoring + automated follow-ups.\n"
        f"- Phase 3 (Final Push): Limited-time demo offer, case-study emails, conversion close.\n\n"
        f"4. AD HEADLINES\n"
        f"- \"Turn Cold Traffic into Qualified Demos with {name}\"\n"
        f"- \"Scale Your Pipeline in {days} Days—Without Doubling Ad Spend\"\n\n"
        f"5. PROJECTED KPIs\n"
        f"- Estimated Leads: {max(25, budget // 450)}–{max(40, budget // 300)} | Target Conversion: 12%–18%"
    )

    plan_text, engine = call_gemini(prompt, fallback)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    conn.execute("""
        INSERT INTO campaigns (name, goal, budget_inr, duration_days, plan_text, engine, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (name, goal, budget, days, plan_text, engine, now))
    conn.commit()
    conn.close()
    return jsonify({"plan_text": plan_text, "engine": engine}), 201


# --- 7. BUSINESS ANALYTICS DASHBOARD ---
@app.route("/api/analytics", methods=["GET"])
def analytics_api():
    conn = get_db()
    leads = [dict(r) for r in conn.execute("SELECT * FROM leads").fetchall()]
    posts = [dict(r) for r in conn.execute("SELECT * FROM social_posts").fetchall()]
    campaigns = conn.execute("SELECT COUNT(*) FROM campaigns").fetchone()[0]
    followups = conn.execute("SELECT COUNT(*) FROM followups").fetchone()[0]
    content_cnt = conn.execute("SELECT COUNT(*) FROM content_items").fetchone()[0]
    conn.close()

    total_leads = len(leads)
    avg_score = round(sum(l["ai_score"] for l in leads) / total_leads, 1) if total_leads else 0
    pipeline_value = sum(l["budget_inr_k"] for l in leads) * 1000
    converted = sum(1 for l in leads if l["stage"] == "Converted")
    conv_rate = round((converted / total_leads) * 100, 1) if total_leads else 0

    tiers = {"Hot": 0, "Warm": 0, "Cold": 0}
    stages = {"New": 0, "Contacted": 0, "Qualified": 0, "Converted": 0}
    sources = {}
    for l in leads:
        tiers[l["tier"]] = tiers.get(l["tier"], 0) + 1
        stages[l["stage"]] = stages.get(l["stage"], 0) + 1
        sources[l["source"]] = sources.get(l["source"], 0) + 1

    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)

    return jsonify({
        "kpis": {
            "total_leads": total_leads,
            "avg_score": avg_score,
            "pipeline_value_inr": pipeline_value,
            "conversion_rate_pct": conv_rate,
            "posts_scheduled": sum(1 for p in posts if p["status"] == "Scheduled"),
            "posts_published": sum(1 for p in posts if p["status"] == "Published"),
            "campaigns_count": campaigns,
            "followups_sent": followups,
            "content_generated": content_cnt,
        },
        "tiers": tiers,
        "stages": stages,
        "sources": sources,
        "model_metrics": metrics,
        "gemini_connected": bool(GEMINI_API_KEY and GEMINI_API_KEY != "paste_your_key_here"),
    })


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)