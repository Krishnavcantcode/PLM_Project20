"""Builds the report content (blocks) from the real project results, then writes spec.json for render.js."""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGD = ROOT / "reports" / "figures"
eda = json.loads((ROOT / "reports" / "eda_summary.json").read_text())
fr = json.loads((ROOT / "reports" / "forecast_results.json").read_text())
inv = json.loads((ROOT / "reports" / "inventory_results.json").read_text())
dr = json.loads((ROOT / "reports" / "drift_results.json").read_text())
ver = json.loads((ROOT / "data" / "processed" / "data_version.json").read_text())
toc_pages = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}

B, P = [], []          # body blocks, prelim blocks
FIGS, TABS = [], []    # for list of figures / tables
ch = [0]


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def h1(t):
    ch[0] += 1
    B.append({"t": "h1", "text": f"CHAPTER {ch[0]} — {t}"})


def h2(t): B.append({"t": "h2", "text": t})
def h3(t): B.append({"t": "h3", "text": t})
def p(t): B.append({"t": "p", "text": t})
def bl(*items): B.append({"t": "bl", "items": list(items)})


eqn = [0]


def eq(t):
    eqn[0] += 1
    B.append({"t": "eq", "text": t, "n": eqn[0]})
    return eqn[0]


def tbl(cap, headers, rows, widths=None, highlight=None):
    n = len(TABS) + 1
    full = f"Table {ch[0]}.{sum(1 for t in TABS if t[0] == ch[0]) + 1}: {cap}"
    TABS.append((ch[0], full))
    B.append({"t": "tbl", "caption": full, "headers": headers, "rows": rows, "widths": widths, "highlight": highlight or []})


def fig(name, cap, w=6.0):
    full = f"Figure {ch[0]}.{sum(1 for f in FIGS if f[0] == ch[0]) + 1}: {cap}"
    FIGS.append((ch[0], full))
    path = FIGD / name
    im = Image.open(path)
    B.append({"t": "fig", "path": str(path), "caption": full, "w": w, "dims": list(im.size)})


def seven(concept, equation, notation, impl, result, interp, decision):
    tbl_rows = [["1. Concept", concept], ["2. Mathematical expression", equation], ["3. Notation", notation],
                ["4. Implementation", impl], ["5. Result", result], ["6. Interpretation", interp], ["7. Decision", decision]]
    B.append({"t": "tbl", "caption": "", "headers": ["Part B step", "Detail"], "rows": tbl_rows, "widths": [1.3, 4.7]})


vc, tc = fr["validation_comparison"], fr["test_comparison"]
LG, NV, RG = "LightGBM (Optuna-tuned)", "Seasonal naive (baseline)", "Ridge regression"
T = inv["test"]
CL, FD, QL = "Classic (s,S) rule", "Forecast + safety stock", "Q-learning agent"
opt = fr["optuna"]
cal = fr["calibration"]
fair = fr["fairness_forecast"]
ea = fr["error_analysis"]

# =====================================================================  CHAPTER 1
h1("PROJECT INTRODUCTION AND PROBLEM DEFINITION")
h2("1.1 Introduction")
p("Grocery retail runs on thin margins and perishable stock. Every day, for every product in every store, someone must decide how many units to reorder. "
  "If the order is too small the shelf empties, the sale is lost and the customer may not come back. If it is too large, cash is tied up in stock, "
  "shelf space is wasted and fresh food spoils. Multiplied across thousands of products and hundreds of stores, these small daily decisions decide a "
  "large share of a retailer's profit and of its food waste.")
p("Many stores still make this decision with fixed rules of thumb, for example “when stock falls below 20, order 50”. Such rules are easy to "
  "operate but they ignore what demand will do next: weekends, holidays, price changes and, in the United States, the days on which families receive "
  "SNAP (Supplemental Nutrition Assistance Program) food benefits. This project, **Project 20 of the course catalogue, “Optimizing Retail Inventory "
  "Replenishment Using Reinforcement Learning”**, studies whether machine learning can make these decisions better, and manages the work as a full AI "
  "project life cycle — from feasibility and stakeholders to deployment, monitoring and responsible AI.")
h2("1.2 Problem Statement")
p("Given the daily sales history, calendar, events and prices of a set of grocery products in several stores, decide every day how many units of each "
  "product to order for each store, so that the total cost of holding stock, losing sales and placing orders is minimised **while every customer group is "
  "served equally well**. Orders arrive after a lead time of two days, so the decision must be made using a forecast of demand that is not yet known.")
h2("1.3 Project Objectives")
bl("**O1** — Build a daily demand forecaster for 200 item-store series that beats a seasonal-naive baseline by at least 10% (WAPE).",
   "**O2** — Build a simulator that replays real demand and compare three ordering policies: a classic (s,S) reorder rule, a forecast-driven (s,S) rule "
   "and a tabular Q-learning agent.",
   "**O3** — Lower total inventory cost versus the classic rule while keeping the fill rate at or above 95%.",
   "**O4** — Ensure fairness: no state and no SNAP-day group is served measurably worse.",
   "**O5** — Package the solution as a tested REST API with drift monitoring, a CI quality gate and responsible-AI documentation.")
h2("1.4 Proposed AI/ML Solution")
p("The solution has two stages. **Stage 1 (forecasting):** a gradient-boosted tree model (LightGBM with a Tweedie loss for count data) predicts daily unit "
  "sales, with a 10th–90th percentile range, using only information available at prediction time. **Stage 2 (decision):** an ordering policy turns the "
  "forecast and the current stock position into an order quantity. Three policies are compared in a simulator that replays 84 days of real, unseen demand. "
  "The reinforcement-learning agent learns its ordering rule from rewards (negative costs) rather than being told the rule. Expected benefits are lower "
  "inventory cost, fewer empty shelves on high-demand days, and a decision that comes with a human-readable reason.")
h2("1.5 Project Scope")
tbl("Project scope", ["In scope", "Out of scope"],
    [["20 best-selling FOODS_3 items × 10 Walmart stores in CA, TX, WI (200 series)", "Slow-moving and non-food products"],
     ["Daily ordering, 2-day lead time, single echelon (store)", "Warehouse / supplier capacity and multi-echelon planning"],
     ["Costs as documented assumptions (US$)", "Real cost accounting of a specific retailer"],
     ["REST API, drift monitor, CI quality gate, model card", "Live integration with a store's ordering system"],
     ["Fairness across states and SNAP days", "Fairness at individual-customer level (no personal data)"]], [1, 1])
h2("1.6 Expected Outcomes and Success Criteria")
p("The success criteria were written before any model was trained, as measurable acceptance criteria (Unit 1). Their final status is reported in Chapter 15.")
tbl("Success criteria defined at initiation", ["#", "Criterion", "Target"],
    [["S1", "Forecast error versus the naive baseline (test window)", "WAPE_model ≤ 0.9 × WAPE_baseline"],
     ["S2", "Total inventory cost versus the classic rule", "Lower"],
     ["S3", "Service level", "Fill rate ≥ 95%"],
     ["S4", "Fairness across states", "max − min fill rate ≤ 2 percentage points"],
     ["S5", "Fairness on SNAP days", "Fill rate(SNAP) ≥ fill rate(non-SNAP) − 1 pp"],
     ["S6", "Responsiveness", "API response ≤ 500 ms"]], [0.4, 3, 2.2])

# =====================================================================  CHAPTER 2
h1("PROJECT LIFE CYCLE FRAMEWORKS")
h2("2.1 AI/ML Project Life Cycle")
p("The course defines a seven-phase AI project life cycle: ideation and feasibility, data acquisition, exploratory data analysis, model development, "
  "evaluation, deployment, and monitoring and maintenance, with a feedback loop from monitoring back to data when drift is detected (Unit 1). "
  "Table 2.1 shows how each phase played out in this project.")
tbl("The seven life-cycle phases applied to Project 20", ["Phase", "What happened in Project 20"],
    [["1. Ideation & feasibility", "Problem framed as cost vs service; four-dimension feasibility; conditional GO (Chapter 3)"],
     ["2. Data acquisition", "M5 Walmart data, subset of 200 series, provenance and version recorded (Chapter 5)"],
     ["3. EDA", "Distributions, weekday and SNAP effects, four data-quality issues (Chapter 6)"],
     ["4. Model development", "Baseline, Ridge, LightGBM + Optuna; simulator + three policies incl. Q-learning (Chapters 9–10)"],
     ["5. Evaluation", "Untouched test window; calibration; fairness; cost and fill rate (Chapter 11)"],
     ["6. Deployment", "FastAPI + Pydantic validation, Dockerfile (Chapter 12)"],
     ["7. Monitoring & maintenance", "PSI drift monitor, Evidently report, retraining trigger, CI gate (Chapter 13)"]], [1.4, 4])
fig("lifecycle.png", "Project-specific life cycle with the feedback loops that occurred", 6.3)
p("The life cycle was iterative, not linear. Two loop-backs actually happened. First, error analysis during modelling showed one item with an error "
  "above 100%; returning to the data revealed weeks priced at $0.05 and long runs of zero sales that were hidden stock-outs, which changed the data "
  "preparation. Second, the drift monitor is designed to send the project back to data collection and retraining when input distributions shift.")
h2("2.2 AI/ML vs Conventional Software Development")
tbl("Conventional software versus this AI/ML project", ["Characteristic", "Conventional software", "Project 20"],
    [["Requirements", "Specified up front", "Partly emergent: the censored-demand requirement appeared only after EDA"],
     ["Behaviour", "Deterministic", "Model output depends on data; RL policy depends on random exploration (seeded)"],
     ["Testing", "Test the code", "Test code (unit tests) **and** data (leakage, versions) **and** model (quality gate)"],
     ["Success known", "At delivery", "Only on unseen data: a held-out test window and, in reality, after deployment"],
     ["Maintenance", "Fix bugs", "Monitor drift and retrain; the model decays as the world changes"]], [1.2, 1.5, 3])
h2("2.3 CRISP-DM Framework")
tbl("CRISP-DM phase mapping", ["CRISP-DM phase", "Project activities", "Output"],
    [["Business Understanding", "Cost-vs-service trade-off, SNAP fairness concern, success criteria S1–S6", "Project statement, requirements"],
     ["Data Understanding", "EDA of 188,400 rows: skew, weekday and SNAP effects, outliers, missingness", "EDA report, figures"],
     ["Data Preparation", "Subset, reshape, joins, stock-out and Christmas flags, lag features (≥ 7 days)", "Model-ready dataset v1.0"],
     ["Modelling", "Seasonal naive, Ridge, LightGBM, Optuna; simulator with three policies; Q-learning", "Models, Q-table"],
     ["Evaluation", "Test-window metrics, calibration, Fairlearn, error analysis, cost / fill rate", "Evaluation results"],
     ["Deployment", "FastAPI service, Dockerfile, drift monitor, CI quality gate", "API, monitoring plan"]], [1.3, 3, 1.5])
p("The riskiest phase was **Data Preparation**: treating a zero sale during an empty-shelf period as zero demand would teach the model to under-order. "
  "The second riskiest was **Modelling** of the RL agent, because simple reorder rules are known to be strong baselines.")
h2("2.4 Microsoft TDSP Framework")
p("TDSP (Team Data Science Process) extends CRISP-DM with Agile, DevOps and explicit team roles (solution architect, project manager, data scientist, "
  "project lead), a standardised repository structure and a formal Customer Acceptance stage (Unit 1). This project borrows two TDSP practices: the "
  "standard repository structure (data / notebooks / src / tests / docs / reports, required by Studio 1) and version control with Git. Because the project "
  "was completed by one person, the team-role structure of TDSP did not apply; the customer-acceptance idea is represented by the measurable acceptance "
  "criteria checked in Chapter 15.")
h2("2.5 Google ML Life Cycle")
p("Google's view separates the **ML pipeline** — the automated steps of training, evaluation and deployment — from the **ML project** — the "
  "human decisions around it: which problem to solve, which data may be used, which metric defines success, when a model is good enough to ship, when drift "
  "requires retraining and who is accountable (Unit 1). In Project 20 the pipeline is the nightly chain data → features → forecast → order "
  "recommendation and the CI quality gate. The project layer is the human decisions documented in this report: choosing WAPE as the primary metric, the "
  "fairness requirements, the retraining trigger thresholds, and keeping the store manager's override so that a person remains accountable for every order.")
h2("2.6 Framework Selection and Justification")
tbl("Framework comparison", ["Aspect", "CRISP-DM", "TDSP", "Google ML life cycle"],
    [["Primary emphasis", "Iterative data-centred phases", "Team process + DevOps", "Pipeline (automation) vs project (judgement)"],
     ["Data work", "Central", "Central + repository standards", "A pipeline step"],
     ["Operations", "Light", "Strong", "Strongest (MLOps)"],
     ["Automation / pipeline", "Not specified", "Partly", "Explicit"],
     ["Team collaboration", "Not specified", "Defined roles", "Not specified"],
     ["Fit for this solo project", "**Best**", "Role-heavy", "Used for deployment"]], [1.2, 1.2, 1.2, 1.6], [5])
p("**Selected framework: CRISP-DM**, used as the main map of the project, because it is simple, widely adopted, iterative, tool-agnostic and is the course's "
  "primary mapping tool. The Google pipeline-versus-project distinction is added for Chapters 12–13, where automation and human accountability must be "
  "separated.")

# =====================================================================  CHAPTER 3
h1("FEASIBILITY ANALYSIS AND REQUIREMENTS ENGINEERING")
h2("3.1 Technical Feasibility")
p("**Data availability and sufficiency.** The M5 dataset is public and complete for the selected items. The course heuristic for supervised learning is "
  "that the number of labelled examples should be at least ten times the number of features:")
eq("n_labelled ≥ 10 × d")
p(f"With d = 14 selected features the requirement is n ≥ 140. The training window alone has n = {fr['rows']['train']:,} usable labelled rows, so the "
  "condition holds by three orders of magnitude.")
p("**Model capability.** The required performance is θ_required: WAPE ≤ 0.9 × baseline. A tree-boosting model on lag features is a well-established "
  "approach for retail demand, so θ_achievable ≥ θ_required was expected; Chapter 11 confirms it.")
p("**Hardware, software and latency.** All training ran on a 2-core CPU without a GPU; the full forecasting pipeline, including 25 Optuna trials, "
  f"took {fr['runtime_seconds']:.0f} seconds. The deployment is a nightly batch, so the latency budget is minutes; even the real-time API answers in a median of "
  "11 ms (Chapter 12), far below the 500 ms budget:")
eq("ℓ_inference(hardware) ≤ ℓ_budget  →  11 ms ≤ 500 ms")
h2("3.2 Economic Feasibility")
p("The course defines the value of improved decisions and the return on investment as:")
eq("ΔV = N × (a_ML − a_baseline) × v")
eq("C_total = C_data + C_label + C_compute + C_eng + C_maint")
eq("ROI = (ΔV − C_total) / C_total × 100%")
saving = T[CL]["total_cost"] - T[FD]["total_cost"]
per = saving / (200 * 84)
seven("Estimate whether better ordering decisions are worth more than the system costs.",
      "ΔV = N × (a_ML − a_baseline) × v; go if ΔV > C_total",
      "N = ordering decisions per year; (a_ML − a_baseline) × v = average cost saved per decision versus the classic rule.",
      "Python simulator (src/inventory_sim.py) replaying 84 real test days for 200 series.",
      f"Saving = ${saving:,.0f} over 200 × 84 = 16,800 decisions = ${per:.2f} per decision. N = 200 × 365 = 73,000 → ΔV ≈ ${per * 73000:,.0f} per year.",
      "Even for only 200 series the yearly saving is material; C_data and C_labelling are $0 (public data, sales are their own labels) and compute is negligible.",
      "Economic feasibility: GO. The remaining cost is engineering and maintenance time, which scales well because the same pipeline serves every item.")
h2("3.3 Operational Feasibility")
p("A perfect model that no one can operate is a failed project (Unit 1). The system runs as a nightly batch job; the API is containerised (Dockerfile) so it "
  "behaves the same on any machine; the drift monitor and retraining trigger are automatic, and an alert is routed to the analytics owner. Store managers "
  "keep a manual override, and every recommendation comes with a plain-language reason, which supports adoption in their workflow.")
h2("3.4 Ethical Feasibility")
p("Ethical feasibility is a veto, not a trade-off. The data contains no personal information: sales are aggregated per item, store and day. The ethical "
  "risk is indirect: a lean ordering policy could empty shelves exactly on SNAP benefit days, when low-income families shop, or could serve one state worse "
  "than another. This risk is turned into two measurable ethical requirements below and audited in Chapter 7.")
h2("3.5 Requirements Engineering")
tbl("Requirements specification", ["ID", "Type", "Requirement", "Acceptance criterion"],
    [["F1", "Functional", "Forecast daily demand per item-store", "API returns 7 daily forecasts with an 80% range"],
     ["F2", "Functional", "Recommend an order with a reason", "Integer ≥ 0, policy name and explanation"],
     ["N1", "Non-functional", "Beat the naive baseline", "WAPE_model ≤ 0.9 × WAPE_naive on the test window"],
     ["N2", "Non-functional", "Responsiveness", "API response ≤ 500 ms"],
     ["N3", "Non-functional", "Service level", "Fill rate ≥ 95%"],
     ["D1", "Data", "Enough history", "≥ 2 years of daily history per series"],
     ["D2", "Data", "Freshness", "Inputs no older than one day at inference"],
     ["D3", "Data (emergent)", "Censored demand handled", "Likely stock-out days never used as zero demand"],
     ["E1", "Ethical", "No state served worse", "max − min fill rate across CA/TX/WI ≤ 2 pp"],
     ["E2", "Ethical", "SNAP shoppers not under-served", "Fill rate(SNAP days) ≥ fill rate(non-SNAP) − 1 pp"]], [0.4, 1, 1.8, 2.4])
p("Requirement D3 is an example of an emergent requirement: it was added after EDA, which is why the course treats AI requirements documents as living documents.")
h2("3.6 Feasibility Decision")
tbl("Four-dimensional feasibility matrix", ["Dimension", "Assessment", "Risk", "Mitigation", "Verdict"],
    [["Technical", "n ≫ 10d; CPU is enough; 11 ms latency", "Hidden stock-outs distort labels", "Flag and exclude (D3)", "GO"],
     ["Economic", f"ΔV ≈ ${per * 73000:,.0f}/yr for 200 series", "Costs are assumptions", "Stated openly; sensitivity noted", "GO"],
     ["Operational", "Nightly batch, Docker, override", "No one answers a drift alert", "Automatic retrain trigger", "GO"],
     ["Ethical (veto)", "No personal data", "Empty shelves on SNAP days", "Requirements E1, E2", "CONDITIONAL"]], [1, 1.6, 1.4, 1.4, 0.9])
p("**Decision: CONDITIONAL GO.** The project proceeds on the condition that the deployed policy meets E1 and E2. Chapter 7 and Chapter 11 show both are met.")

# =====================================================================  CHAPTER 4
h1("STAKEHOLDER IDENTIFICATION AND MANAGEMENT")
h2("4.1 Stakeholder Identification")
p("Following the course stakeholder map, both primary stakeholders (model users, business owners, data owners, data subjects) and secondary stakeholders "
  "(regulators, affected communities, auditors, adversarial stakeholders) were identified.")
h2("4.2 Stakeholder Classification")
tbl("Stakeholder classification", ["Stakeholder", "Class", "Relationship to the system"],
    [["Store managers", "Primary — model users", "Receive and act on the order recommendation"],
     ["Retail chain owner", "Primary — business owner", "Pays for the system, owns the cost savings"],
     ["Walmart / M5 organisers", "Primary — data owner", "Released the data for research use"],
     ["Data subjects", "Primary ★", "None at individual level: sales are aggregated; no customer data"],
     ["SNAP shoppers (low-income families)", "Secondary — affected community", "Need food on the shelf on benefit days"],
     ["Store staff", "Secondary — affected", "Unload deliveries; order frequency changes their workload"],
     ["Regulators", "Secondary", "Consumer protection, food-waste rules, AI rules"],
     ["Auditors", "Secondary", "Need reproducible decisions"],
     ["Suppliers", "Adversarial", "Earn more when stores over-order; accurate ordering reduces their sales"]], [1.6, 1.6, 2.8])
h2("4.3 Stakeholder Interest and Influence Analysis")
tbl("Influence–interest matrix", ["Quadrant", "Stakeholders", "Strategy"],
    [["High influence, high interest", "Retail chain owner, data owner", "Manage closely: success criteria and data terms agreed up front"],
     ["Low influence, high interest", "Store managers, SNAP shoppers", "Keep informed and protect: explanations in the API; ethical requirements E1, E2"],
     ["High influence, lower interest", "Regulators", "Keep satisfied: model card, risk-tier statement, documentation"],
     ["Low influence, low interest", "Staff, auditors, suppliers", "Monitor: versioned data and runs for audit; order-frequency reported"]], [1.6, 1.8, 2.6])
h2("4.4 Stakeholder Conflict Analysis")
bl("**Accuracy vs interpretability.** LightGBM is about 8% more accurate than Ridge on validation, but managers trust rules they can read. Resolution: keep LightGBM and show SHAP reasons with every recommendation.",
   "**Cost cutting vs service (performance vs fairness).** The owner wants less stock; SNAP shoppers need full shelves on benefit days. Resolution: requirements E1, E2 act as hard constraints on the chosen policy.",
   "**Data collection vs privacy.** More granular data (customer baskets) might improve forecasts but would bring personal data. Resolution: data minimisation — aggregated sales only.",
   "**Project speed vs compliance.** Shipping fast versus documentation. Resolution: model card, data card and this report produced as part of the project, not afterwards.")
h2("4.5 Stakeholder Management Strategy")
p("Communication follows the influence–interest matrix: the owner receives the cost and service summary (Chapter 11), managers receive the API with "
  "reasons, regulators and auditors receive the model card and version records, and the affected community is protected by the fairness requirements "
  "and the monitoring plan. Store managers keep the final decision through an override, so accountability stays with a person.")

# =====================================================================  CHAPTER 5
h1("DATA ACQUISITION, GOVERNANCE AND VERSIONING")
h2("5.1 Dataset Description")
rs = ver["raw_shapes"]
tbl("Dataset information", ["Property", "Value"],
    [["Dataset name and source", "M5 Forecasting (Walmart), Makridakis Open Forecasting Center, 2020"],
     ["Raw size", f"{rs['sales_rows']:,} item-store series × {rs['sales_day_columns']:,} days; calendar {rs['calendar_rows']:,} rows; {rs['price_rows']:,} weekly price rows"],
     ["Subset used", f"{ver['selection']}"],
     ["Observations (rows)", f"{ver['rows']:,} item-store-days ({ver['series']} series)"],
     ["Collection period", f"{ver['first_date']} to {ver['last_date']}"],
     ["Target variable", "sales: units sold per item, store and day (integer ≥ 0)"],
     ["Features (raw)", "store, item, state, date, weekday, month, event name/type, SNAP flag, weekly sell price"],
     ["Data types", "categorical (store, item, state), integer (sales, weekday, month, SNAP), float (price), date"],
     ["File size (model-ready)", "21.5 MB CSV"]], [1.6, 4.4])
h2("5.2 Data Provenance")
p("The data originates from Walmart's daily unit sales for 3,049 products in ten stores in California, Texas and Wisconsin, released for the M5 forecasting "
  "competition and widely used in research. Kaggle, the original host, was not reachable from the build network, so the identical files were taken from the "
  "public mirror maintained by Nixtla on GitHub; the file was checked by its structure (30,490 series, 1,941 days, calendar starting 29 January 2011) and its "
  "hash is recorded. The data contains no personal information and is used within its published research purpose.")
h2("5.3 Data Lineage")
fig("lineage.png", "Data lineage from raw files to the model-ready dataset", 6.2)
tbl("Lineage of transformations", ["Step", "Transformation", "Script"],
    [["1", "Read raw wide sales, calendar, prices; add missing 'd' and 'id' keys of the mirror copy", "data_prep.py"],
     ["2", "Keep FOODS_3, top 20 items by last-365-day sales sold in all 10 stores; days d_1000–d_1941", "data_prep.py"],
     ["3", "Melt wide → long (one row per item-store-day)", "data_prep.py"],
     ["4", "Join calendar and weekly price; add the row's own-state SNAP flag", "data_prep.py"],
     ["5", "Flag Christmas closures and likely stock-outs", "data_prep.py"],
     ["6", "Lag and rolling features (≥ 7 days), relative price, usability flag", "features.py"],
     ["7", "Time-based split into train / validation / test", "features.py"]], [0.4, 4.6, 1])
h2("5.4 Data Versioning")
p(f"The model-ready file is version **{ver['version']}** with SHA-256 prefix **{ver['sha256_16']}**, stored in data/processed/data_version.json together with "
  "row counts and the selection rule. Every MLflow run is tagged with this version and hash, so every model can be traced back to the exact data that "
  "trained it, and any result can be reproduced. DVC was not used; the hash-plus-MLflow approach gives the same traceability for a single dataset version.")
h2("5.5 Software Implementation")
tbl("Versioning and tracking tools", ["Tool", "Use in the project", "Status"],
    [["Git / GitHub structure", "Standard repository layout; CI workflow in .github/workflows/ci.yml", "Repository prepared; CI not yet run on GitHub"],
     ["DVC", "Dataset versioning", "Not used (justified above)"],
     ["MLflow", "30 runs logged with parameters, metrics, data version tags", "Implemented (mlflow.db)"]], [1.3, 3, 1.7])

# =====================================================================  CHAPTER 6
h1("DATA QUALITY ASSESSMENT AND EXPLORATORY DATA ANALYSIS")
h2("6.1 Data Quality Assessment")
tbl("Five data-quality dimensions", ["Dimension", "Check", "Finding"],
    [["Completeness", "Missing values; hidden missing demand", f"No missing sales or prices; event name/type empty on {100 - eda['event_day_share_pct']:.1f}% of rows by design (no event). {eda['issue_stockout_pct']}% of rows are likely stock-outs (hidden demand)"],
     ["Accuracy", "Outliers; impossible values", f"{eda['iqr_outliers_pct']}% IQR outliers; 49 price rows below 50% of the item's median (e.g. $0.05); Christmas closures"],
     ["Consistency", "Same entity, same representation", "One id per item-store; state derived consistently from store; SNAP flag matched to the row's own state"],
     ["Timeliness", "Data current enough", "Data ends 22 May 2016; suitable for a retrospective study, would need a live feed in production"],
     ["Uniqueness", "Duplicate item-store-days", f"{eda['duplicate_rows']} duplicates"]], [1.1, 1.6, 3.3])
h2("6.2 Missing Data Analysis")
p("No values of sales or price are missing in the subset. The event columns are empty when there is no event, which is structural missingness, not "
  "a data problem. The important missingness is **hidden**: a sale of zero during a long empty-shelf run does not mean nobody wanted the product. Its value "
  "is missing *because of* the value itself (the shelf was empty), which makes it **MNAR (Missing Not At Random)** — the most dangerous type, because a "
  f"model trained on these zeros learns to under-order. A run of at least 7 consecutive zero days for an item that normally sells ≥ 2 units/day was "
  f"flagged as a likely stock-out: {eda['issue_stockout_rows']:,} rows ({eda['issue_stockout_pct']}%), affecting {eda['issue_stockout_series_affected']} of 200 series.")
fig("eda_stockout_example.png", f"Censored demand example ({eda['stockout_example_id']}): a long zero run between normal sales", 6.0)
h2("6.3 Descriptive Statistics")
eq("μ = (1/n) Σ xᵢ      σ² = (1/n) Σ (xᵢ − μ)²      IQR = Q₃ − Q₁")
ds, dp = eda["describe_sales"], eda["describe_price"]
tbl("Descriptive statistics (188,400 rows)", ["Statistic", "Daily unit sales", "Sell price (US$)"],
    [["Mean", ds["mean"], dp["mean"]], ["Median", ds["median"], dp["median"]], ["Variance", ds["variance"], dp["variance"]],
     ["Standard deviation", ds["std"], dp["std"]], ["Minimum", ds["min"], dp["min"]], ["Maximum", ds["max"], dp["max"]],
     ["Q1 / Q3", f"{ds['q1']} / {ds['q3']}", f"{dp['q1']} / {dp['q3']}"], ["IQR", ds["iqr"], round(dp["iqr"], 2)]], [2, 2, 2])
p(f"Sales are strongly right-skewed: the mean ({ds['mean']}) is well above the median ({ds['median']}) and the maximum is {ds['max']:.0f}. "
  f"{eda['issue_zero_sales_pct']}% of days have zero sales. This shape motivated a Tweedie (count) loss for the model and WAPE rather than MAPE as the metric.")
h2("6.4 Outlier Detection")
eq("x is an outlier if x < Q₁ − 1.5·IQR or x > Q₃ + 1.5·IQR")
p(f"Because items sell at very different levels, the IQR rule was applied **per series**. It flagged {eda['iqr_outliers_rows']:,} rows "
  f"({eda['iqr_outliers_pct']}%). Event days are {eda['event_day_share_pct']}% of all rows but {eda['iqr_outliers_on_event_days_pct']}% of outliers, and most "
  "outliers are weekend peaks. These are **genuine** demand, not measurement errors, so they were kept; the course notes that this distinction needs domain "
  "knowledge, not statistics alone (Unit 2).")
fig("eda_boxplot_store.png", "Daily sales by store; dots are IQR outliers", 6.0)
h2("6.5 Distribution Analysis")
fig("eda_distribution.png", "Distribution of daily unit sales before and after the log(1 + x) transform", 6.0)
fig("eda_timeline.png", "Total daily units sold across the 200 series; red points are Christmas closures", 6.2)
we = eda["weekday_mean_sales"]
p(f"Demand has a strong weekly cycle: Saturday ({we['Saturday']}) and Sunday ({we['Sunday']}) average about 45% more units than Wednesday ({we['Wednesday']}). "
  "On every Christmas Day the stores are closed and total sales drop to almost zero.")
fig("eda_weekday.png", "Average units per day by weekday", 4.8)
su = eda["snap_uplift_pct"]
p(f"SNAP benefit days raise average sales by {su['CA']}% in California, {su['TX']}% in Texas and {su['WI']}% in Wisconsin. This is the group effect that "
  "makes fairness on SNAP days a real concern for the ordering policy.")
fig("eda_snap.png", "Average units per day on SNAP and non-SNAP days, by state", 4.8)
h2("6.6 Correlation Analysis")
eq("ρ(X, Y) = Cov(X, Y) / (σ_X · σ_Y),   −1 ≤ ρ ≤ 1")
cw = eda["corr_with_sales"]
p(f"Recent demand is the strongest linear signal: the 7-day rolling mean (ρ = {cw['roll_mean_7']}), the same weekday last week (ρ = {cw['lag_7']}) and "
  f"four weeks ago (ρ = {cw['lag_28']}). Price (ρ = {cw['sell_price']}) and the SNAP flag (ρ = {cw['snap']}) are weak linear signals overall; "
  "their effects are local (specific items, specific days), which a tree model can capture and a linear correlation cannot.")
fig("eda_correlation.png", "Pearson correlation heatmap of sales and candidate features", 4.6)
h2("6.7 Data Quality Improvement")
tbl("Data-quality issues and remediation", ["#", "Issue", "Evidence", "Remediation"],
    [["1", "Hidden stock-outs (MNAR)", f"{eda['issue_stockout_pct']}% of rows, {eda['issue_stockout_series_affected']} series", "Flag; set to unknown before lags; exclude from training and evaluation; simulator estimates demand with the trailing 28-day mean"],
     ["2", "Christmas closures", f"{eda['issue_christmas_rows']} rows, mean sales {eda['issue_christmas_mean_sales']}", "Exclude from training and evaluation; demand = 0 in the simulator"],
     ["3", "Anomalous price weeks", "49 rows < 50% of item median (FOODS_3_234 at $0.05)", "Keep (may be clearance); add relative-price feature; item highlighted in error analysis"],
     ["4", "Outliers / peaks", f"{eda['iqr_outliers_pct']}% of rows", "Keep as genuine demand; Tweedie loss handles heavy tails"]], [0.3, 1.3, 1.7, 2.7])

# =====================================================================  CHAPTER 7
h1("DATA ETHICS AND BIAS ASSESSMENT")
h2("7.1 Data Privacy and Governance")
p("The GDPR requires a lawful basis for processing **personal** data (consent, contract, legal obligation, vital interest, public task or legitimate interest) "
  "and Article 5 requires data minimisation (Unit 2). The M5 data is not personal data: it records how many units of a product a store sold on a day. No "
  "customer, cashier or card is identifiable. GDPR obligations therefore do not apply directly, but the project follows their spirit.")
h2("7.2 Lawful and Ethical Data Use")
p("Legal permission is not the same as ethical appropriateness. The course test is: would the people in the dataset be surprised by this use? Here there are no "
  "individuals to be surprised, and the data owner released it precisely for forecasting research. The ethical question moves from the data to the "
  "**decisions**: an ordering policy could systematically leave one group of shoppers with empty shelves.")
h2("7.3 Data Minimisation")
p("Only 20 items × 10 stores and the columns needed for forecasting were kept (188,400 of roughly 59 million item-store-days in the raw data). No attempt "
  "was made to obtain customer-level or basket-level data even though it might improve accuracy. State and SNAP flags are retained because they are needed "
  "to **audit** fairness.")
h2("7.4 Sources of Dataset Bias")
tbl("Bias assessment", ["Bias type", "Present?", "Effect on this project", "Mitigation"],
    [["Sampling bias", "Yes", "One retailer, three US states, best-selling items only", "Stated as a limitation; no claim made about Indian stores or slow movers"],
     ["Label bias", "Low", "Labels are till-recorded sales, not human annotations", "None needed"],
     ["Historical bias", "Yes", "Past stock-outs are recorded as low sales, so history under-states demand", "Stock-out flags (MNAR) exclude these rows from training"]], [1, 0.7, 2.2, 2.1])
h2("7.5 Fairness Evaluation")
p("Two proxy groups matter: **state** (CA, TX, WI) and **SNAP day** (a proxy for low-income shoppers). Demographic parity, equalised odds and calibration are "
  "defined for yes/no predictions (Unit 2). For a demand forecast we apply their spirit — equal error and equal service across groups — and we "
  "compute the demographic parity difference on the binary outcome “the shelf ran empty today”:")
eq("DPD = | P(stock-out = 1 | A = a) − P(stock-out = 1 | A = b) |")
seven("Check that no group gets systematically worse forecasts or emptier shelves.",
      "Per-group WAPE and fill rate; DPD on the stock-out indicator (Equation above).",
      "A = sensitive group (state or SNAP day); stock-out = 1 if demand was lost that day.",
      "Fairlearn MetricFrame (forecast error by group) and fairlearn.metrics.demographic_parity_difference (stock-out days).",
      f"Forecast WAPE: CA {pct(fair['state_model']['by_group']['WAPE']['CA'])}, TX {pct(fair['state_model']['by_group']['WAPE']['TX'])}, WI {pct(fair['state_model']['by_group']['WAPE']['WI'])} "
      f"(gap {fair['state_model']['difference']['WAPE'] * 100:.1f} pp vs {fair['state_baseline']['difference']['WAPE'] * 100:.1f} pp for the baseline). "
      f"SNAP days {pct(fair['snap_model']['by_group']['WAPE']['SNAP day'])} vs non-SNAP {pct(fair['snap_model']['by_group']['WAPE']['non-SNAP day'])}. "
      f"Stock-out DPD (forecast-driven policy): states {T[FD]['dpd_stockout_state'] * 100:.2f} pp, SNAP {T[FD]['dpd_stockout_snap'] * 100:.2f} pp.",
      "The model narrows the gap between states compared with the baseline, and SNAP days are forecast slightly better, not worse.",
      "Requirements E1 and E2 are evaluated on fill rate in Chapter 11; the forecaster is accepted as fair.")
tbl("Fairness results by group (test window)", ["Group", "Forecast WAPE (model)", "Forecast WAPE (baseline)", "Fill rate, forecast-driven", "Stock-out day rate"],
    [[g, pct(fair["state_model"]["by_group"]["WAPE"][g]), pct(fair["state_baseline"]["by_group"]["WAPE"][g]),
      pct(T[FD]["fill_rate_by_state"][g], 2), pct(T[FD]["stockout_rate_by_state"][g], 2)] for g in ["CA", "TX", "WI"]] +
    [["SNAP days", pct(fair["snap_model"]["by_group"]["WAPE"]["SNAP day"]), pct(fair["snap_baseline"]["by_group"]["WAPE"]["SNAP day"]), pct(T[FD]["fill_rate_snap_day"], 2), "—"],
     ["Non-SNAP days", pct(fair["snap_model"]["by_group"]["WAPE"]["non-SNAP day"]), pct(fair["snap_baseline"]["by_group"]["WAPE"]["non-SNAP day"]), pct(T[FD]["fill_rate_non_snap_day"], 2), "—"]],
    [1.2, 1.2, 1.2, 1.2, 1.2])
p("**Impossibility note.** When base rates differ between groups (Wisconsin's SNAP uplift is 18% versus 6% in California), demographic parity, equalised odds "
  "and calibration cannot all hold at once. For grocery ordering the context decides that **equal service (fill rate)** is the metric that matters most to "
  "the affected community; it is therefore the one written into the requirements.")
h2("7.6 Bias Mitigation")
bl("Stock-out (MNAR) rows removed from training so historical under-supply is not learnt as low demand.",
   "Fairness written as hard acceptance criteria (E1, E2) on the deployed policy, checked on unseen data.",
   "The SNAP flag was dropped by the feature-selection rule (Chapter 8); fairness on SNAP days was then re-checked and found intact. If it had failed, the flag would have been restored.",
   "Fairlearn mitigation algorithms (e.g. ExponentiatedGradient) target classifiers and were not needed because no gap exceeded the thresholds.")
tbl("Data ethics checklist", ["Item", "Status"],
    [["Provenance documented", "Yes (Section 5.2)"], ["Personal data", "None"], ["Lawful basis needed", "No (not personal data)"],
     ["Data minimisation", "Yes (Section 7.3)"], ["Sensitive / proxy attributes identified", "State, SNAP day"],
     ["Bias sources assessed", "Sampling, label, historical"], ["Fairness metrics computed (Fairlearn)", "Yes"],
     ["Ethical requirements met", "E1 and E2 met (Chapter 11)"], ["Limitations stated", "Yes (Section 14.6)"]], [3, 3])

# =====================================================================  CHAPTER 8
h1("FEATURE ENGINEERING AND PREPROCESSING")
h2("8.1 Feature Identification")
tbl("Feature engineering summary", ["Feature", "Type", "Definition"],
    [["store_id, item_id, state_id", "Raw (categorical)", "Identity of the series"],
     ["wday, month", "Raw", "Calendar"],
     ["sell_price", "Raw", "Weekly price of the item in the store"],
     ["is_event, snap", "Raw", "Event day; SNAP day in the row's own state"],
     ["lag_7, lag_14, lag_21, lag_28", "Derived", "Sales 7, 14, 21, 28 days earlier (stock-out days set to unknown)"],
     ["rmean_7, rmean_28", "Derived", "Mean of sales over 7 / 28 days, ending 7 days before the target day"],
     ["rstd_28", "Derived", "Standard deviation over the same 28 days (demand volatility)"],
     ["price_rel", "Derived", "Price ÷ the series' trailing 8-week median price"]], [1.7, 1.2, 3.1])
p("No learned features (embeddings) were needed: for tabular demand data, derived features built from domain knowledge carry most of the predictive power (Unit 2).")
h2("8.2 Numerical Transformations")
eq("rmean_28(t) = (1/28) Σ_{k=7}^{34} sales(t − k)")
p("**Worked example.** For a target day t the 28-day mean uses days t−34 to t−7. If those 28 days sold a total of 560 units, rmean_28 = 560 / 28 = 20 "
  "units/day; the model never sees days t−6 to t, which would not be known when the order must be placed.")
eq("price_rel(t) = price(t) / median(price over the previous 56 days)")
p("**Worked example.** FOODS_3_234 normally costs $0.20. In a week priced at $0.05, price_rel = 0.05 / 0.20 = 0.25, which flags an unusual price without "
  "depending on the item's absolute price level. For tree models no scaling is needed; for Ridge the numeric features are standardised with "
  "x′ = (x − μ) / σ, where μ and σ are learned from the training data only.")
h2("8.3 Feature Selection")
fs = fr["feature_selection"]
p("One filter method and one embedded method were applied (Studio 6). **Filter:** mutual information between each feature and sales, "
  "I(X;Y) = Σ p(x,y) log[p(x,y) / (p(x)p(y))], independent of any model. **Embedded:** LightGBM gain importance from a trained model. "
  f"**Rule (decided before looking at results):** drop a feature only if it is in the bottom three of **both** rankings. Result: dropped {', '.join(fs['dropped'])}; "
  f"{len(fs['selected'])} features kept.")
fig("feature_selection.png", "Feature selection: mutual information (filter) and LightGBM gain share (embedded)", 6.2)
h2("8.4 Reproducible Preprocessing Pipeline")
p("All feature logic lives in one function (src/features.py, add_features) used identically by training, the simulator, the drift monitor, the CI gate "
  "and the API, so training and serving cannot drift apart (training–serving skew). The Ridge model uses a scikit-learn Pipeline with a "
  "ColumnTransformer (median imputation + StandardScaler for numbers, one-hot encoding for categories) so that fit learns statistics from training data and "
  "transform reuses them. Models are saved with joblib (models/forecaster.joblib).")
fig("pipeline.png", "Preprocessing pipeline: fit on training data, identical transform at inference", 6.2)
p("**Unit tests** (tests/test_features.py) check on synthetic input that (1) the output has the expected shape and numeric dtypes, (2) lag_7 on day 30 equals "
  "the sales of day 23 and the 7-day mean uses days 17–23 only (no leakage), and (3) a stock-out day never feeds a lag. All tests pass.")
tbl("Before and after feature engineering", ["Aspect", "Before (raw)", "After"],
    [["Columns used by the model", "9 raw columns", "14 selected features"],
     ["Hidden stock-outs", "Treated as zero demand", "Set to unknown; excluded from training"],
     ["Price signal", "Absolute price only", "Absolute + relative price"],
     ["Leakage risk", "Any feature could use same-day sales", "All demand features ≥ 7 days old"]], [1.6, 2, 2.4])

# =====================================================================  CHAPTER 9
h1("MODEL SELECTION AND BASELINE DEVELOPMENT")
h2("9.1 Problem Type")
p("Stage 1 is **forecasting** (regression on non-negative counts). Stage 2 is a **sequential decision problem**: today's order changes tomorrow's stock, so "
  "the problem fits reinforcement learning. The decision stage is described in Chapter 10.")
h2("9.2 Candidate Models")
tbl("Model selection matrix", ["Model", "Dataset fit", "Interpretability", "Performance (val WAPE)", "Compute", "Stakeholder fit"],
    [["Seasonal naive (baseline)", "Uses weekly cycle only", "Perfect", pct(vc[NV]["WAPE"]), "None", "What a manager does by hand"],
     ["Ridge regression", "Linear; one-hot stores/items", "High", pct(vc[RG]["WAPE"]), "Seconds", "Weights can be read"],
     ["LightGBM (Tweedie)", "Non-linear; counts with zeros; native categories", "Medium (SHAP)", pct(vc["LightGBM (default)"]["WAPE"]), "~10 s per fit", "Needs explanations"],
     ["LightGBM + Optuna", "As above, tuned", "Medium (SHAP)", pct(vc[LG]["WAPE"]), "+155 s search", "Selected"]], [1.3, 1.5, 0.9, 1, 0.8, 1.2], [3])
h2("9.3 Model Selection Criteria")
p("Dataset characteristics (skewed counts, 10.5% zeros, strong categorical effects) favour a tree model with a Tweedie loss, which is designed for "
  "non-negative data with many zeros. Interpretability favours Ridge. Predictive performance favours LightGBM by about 8% relative WAPE on validation. "
  "Compute cost is small for all three on a CPU. The stakeholder conflict between accuracy and interpretability is resolved by choosing LightGBM and adding "
  "SHAP explanations to every API answer.")
h2("9.4 Baseline Model")
p(f"The baseline is the **seasonal naive** forecast: the sales of the same weekday one week earlier (lag_7), falling back to the 28-day mean when unknown. "
  f"On validation it gives MAE {vc[NV]['MAE']:.2f} units/day and WAPE {pct(vc[NV]['WAPE'])}. Any model that cannot beat it by 10% is not worth deploying "
  "(requirement N1); the same rule is enforced automatically by the CI quality gate.")
h2("9.5 Initial Model Training")
w = fr["windows"]
p(f"The data was split **by time**, never shuffled: train {w['train']} ({fr['rows']['train']:,} rows), validation {w['validation']} "
  f"({fr['rows']['validation']:,} rows, used for model choice and tuning) and test {w['test']} ({fr['rows']['test']:,} rows, used **once** at the end). "
  "Rows flagged as stock-outs or Christmas closures and the first 28 days of each series (no lags yet) are excluded.")
tbl("Validation results", ["Model", "MAE", "RMSE", "R²", "WAPE"],
    [[n, f"{v['MAE']:.3f}", f"{v['RMSE']:.3f}", f"{v['R2']:.3f}", pct(v["WAPE"])] for n, v in vc.items()], [2.2, 1, 1, 1, 1], [3])
fig("mlflow_runs.png", "MLflow run log: baseline, Ridge, default LightGBM, best Optuna trials and the final test run", 6.3)

# =====================================================================  CHAPTER 10
h1("EXPERIMENT TRACKING AND HYPERPARAMETER OPTIMISATION")
h2("10.1 Model Parameters and Hyperparameters")
p("**Parameters** are learned from data during training — for LightGBM, the split thresholds and leaf values of 648 trees. **Hyperparameters** are "
  "chosen before training and control how learning happens.")
ss = opt["search_space"]
bp = opt["best_params"]
tbl("Hyperparameter search space and best values", ["Hyperparameter", "Purpose", "Search range", "Best value"],
    [["learning_rate", "Step size of each tree", ss["learning_rate"], f"{bp['learning_rate']:.4f}"],
     ["num_leaves", "Complexity of each tree", ss["num_leaves"], bp["num_leaves"]],
     ["min_child_samples", "Minimum rows per leaf (guards overfitting)", ss["min_child_samples"], bp["min_child_samples"]],
     ["feature_fraction", "Share of features per tree", ss["feature_fraction"], f"{bp['feature_fraction']:.3f}"],
     ["lambda_l2", "L2 penalty on leaf weights", ss["lambda_l2"], f"{bp['lambda_l2']:.3f}"],
     ["tweedie_variance_power", "Shape of the count noise", ss["tweedie_variance_power"], f"{bp['tweedie_variance_power']:.3f}"],
     ["number of trees", "Chosen by early stopping (50 rounds patience)", "up to 1,500", opt["best_iteration"]]], [1.5, 2.2, 1.2, 1])
h2("10.2 Hyperparameter Optimisation")
eq("θ* = argmin_θ  MAE_validation( model trained with hyperparameters θ )")
p("The objective function trains LightGBM on the training window with hyperparameters θ and returns the MAE on the validation window. The test window is never "
  "used during the search.")
h2("10.3 Optuna Implementation")
p(f"Optuna's TPE (Tree-structured Parzen Estimator) sampler, a Bayesian method, was used for {opt['n_trials']} trials with seed 42. Unlike grid search, TPE builds "
  "a model of which regions of the search space gave good results and samples new trials there.")
fig("optuna_history.png", "Optuna optimisation history (validation MAE per trial and best so far)", 5.8)
fig("optuna_param_importance.png", "Hyperparameter importance estimated by Optuna", 4.6)
pi = opt["param_importance"]
p(f"The most influential hyperparameters were lambda_l2 ({pi['lambda_l2']}), feature_fraction ({pi['feature_fraction']}) and min_child_samples "
  f"({pi['min_child_samples']}) — the regularisation settings — while num_leaves mattered little ({pi['num_leaves']}).")
h2("10.4 Experiment Tracking with MLflow")
p("Every experiment was logged to MLflow (SQLite backend, mlflow.db): 30 runs in the experiment project20_demand_forecast — the baseline, Ridge, default "
  "LightGBM, the Optuna study with 25 nested trial runs, and the final test run. Each run records the hyperparameters, validation or test metrics, fit time, "
  "and tags for the data version and hash. The dashboard opens with run_mlflow_ui.bat.")
h2("10.5 Optimisation Results")
tbl("Before and after optimisation (validation)", ["Model", "MAE", "WAPE"],
    [["LightGBM default", f"{opt['default_val_MAE']:.3f}", pct(vc['LightGBM (default)']['WAPE'], 2)],
     ["LightGBM Optuna-tuned", f"{opt['best_val_MAE']:.3f}", pct(vc[LG]['WAPE'], 2)],
     ["Improvement", f"{(1 - opt['best_val_MAE'] / opt['default_val_MAE']) * 100:.1f}%", f"{(vc['LightGBM (default)']['WAPE'] - vc[LG]['WAPE']) * 100:.2f} pp"]], [2.5, 1.5, 1.5])
h2("10.6 Computational Cost")
p(f"The search took {opt['search_seconds']:.0f} seconds on two CPU cores for a {(1 - opt['best_val_MAE'] / opt['default_val_MAE']) * 100:.1f}% MAE improvement. "
  "**Honest assessment:** the gain is small. It is worth it here because the cost is trivial, but on a full catalogue of 30,000 series the same search would "
  "cost hours and the decision would need a budget. Most of the accuracy came from the features and the data-quality fixes, not from tuning.")

# =====================================================================  CHAPTER 11
h1("MODEL EVALUATION")
h2("11.1 Training, Validation and Testing Strategy")
fig("split.png", "Time-based data split; the test window is used only once", 6.2)
p("A random split would let the model learn from days after the ones it predicts, which is leakage. The time split mirrors reality: train on the past, tune on "
  "the next 84 days, and judge once on the final 84 days. The final model was refit on train + validation with the tuned hyperparameters and the number of "
  "trees found by early stopping.")
h2("11.2 Classification Evaluation")
p("Not applicable: the task is regression/forecasting. Confusion-matrix metrics are replaced by the regression metrics below; a binary view is used only for "
  "the stock-out fairness check in Chapter 7.")
h2("11.3 Regression Evaluation")
eq("MAE = (1/n) Σ |yᵢ − ŷᵢ|")
eq("MSE = (1/n) Σ (yᵢ − ŷᵢ)²,   RMSE = √MSE")
eq("R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²")
nw = eq("WAPE = Σ |yᵢ − ŷᵢ| / Σ yᵢ")
seven("Measure forecast error in a way that works with many zero-sales days and that a manager understands.",
      f"WAPE, Equation ({nw}).",
      "yᵢ = actual units sold on row i; ŷᵢ = forecast; sums over all test rows.",
      "NumPy (src/train_forecast.py, function metrics).",
      f"Test WAPE: LightGBM {pct(tc[LG]['WAPE'])}, Ridge {pct(tc[RG]['WAPE'])}, baseline {pct(tc[NV]['WAPE'])}.",
      f"For every 100 units sold, the model's total error is about {tc[LG]['WAPE'] * 100:.0f} units versus {tc[NV]['WAPE'] * 100:.0f} for the baseline — "
      f"{(1 - tc[LG]['WAPE'] / tc[NV]['WAPE']) * 100:.0f}% less error. MAPE was rejected because it divides by each day's sales and breaks on the 10.5% of zero-sales days.",
      "Requirement N1 (WAPE ≤ 0.9 × baseline = " + pct(fr['requirement_nfr1']['threshold']) + ") is met; LightGBM is selected.")
tbl("Final test-window results (29 Feb – 22 May 2016, untouched)", ["Model", "MAE", "RMSE", "R²", "WAPE"],
    [[n, f"{v['MAE']:.2f}", f"{v['RMSE']:.2f}", f"{v['R2']:.3f}", pct(v["WAPE"])] for n, v in tc.items()], [2.2, 1, 1, 1, 1], [2])
fig("model_comparison.png", "Model comparison on the untouched test window (WAPE)", 5.4)
p("MAPE is not reported because of zero-sales days (Section 6.3). The validation WAPE of the tuned model (30.4%) and its test WAPE (28.5%) are close, which "
  "indicates no overfitting to the validation window.")
h2("11.4 Probability Calibration")
p("The Brier score and reliability diagram apply to predicted probabilities of a yes/no event and are not applicable to a point forecast. The equivalent "
  "check for a forecaster is **interval calibration**: two extra LightGBM models with quantile loss predict the 10th and 90th percentiles; if the forecast is "
  "calibrated, about 80% of actual values should fall inside the interval.")
tbl("Interval calibration on the test window (nominal 80%)", ["Group", "Coverage"],
    [["All", pct(cal["coverage_test"])]] + [[s, pct(v)] for s, v in cal["coverage_by_state"].items()] +
    [["SNAP days", pct(cal["coverage_snap_day"])], ["Non-SNAP days", pct(cal["coverage_non_snap_day"])]], [3, 2])
p(f"Coverage is {pct(cal['coverage_test'])} against a nominal 80%, and almost identical across groups, so the predicted ranges can be trusted for setting "
  "safety stock.")
fig("forecast_example.png", "Test-window forecast with its 10th–90th percentile range for one series", 6.2)
h2("11.5 Final Test-Set Evaluation")
p("The forecaster was evaluated once on the test window (above). The ordering policies were evaluated in the simulator on the same 84 test days for all 200 "
  "series, with costs: holding 1% of price per unit per day, lost sale 30% of price per unit, ordering $2 per order, lead time 2 days (assumptions).")
eq("Q* = √(2 K D / h)")
p("Both rule-based policies use the Economic Order Quantity Q* as their batch size (K = order cost, D = average daily demand, h = holding cost per unit-day). "
  "The classic rule's reorder point uses historical mean and standard deviation; the forecast-driven rule's reorder point is the forecast for the next three days "
  "(lead time + one review day) plus a safety stock of 1.65 × forecast-error standard deviation × √3.")
tbl("Ordering policies on the test window (200 series × 84 days)", ["Policy", "Total cost", "vs classic", "Fill rate", "Stock-out days", "Avg units on shelf"],
    [[n, f"${T[n]['total_cost']:,.0f}", f"{T[n]['cost_vs_classic_pct']:+.1f}%", pct(T[n]['fill_rate']), pct(T[n]['stockout_day_share']), T[n]['avg_units_on_shelf']]
     for n in [CL, FD, QL]], [1.7, 1, 0.8, 0.8, 0.9, 0.9], [1])
fig("policy_comparison.png", "Cost breakdown, fill rate and average stock of the three policies", 6.3)
p(f"**The forecast-driven rule wins on both cost ({T[FD]['cost_vs_classic_pct']:+.1f}%) and service ({pct(T[FD]['fill_rate'])} fill rate).** The Q-learning "
  f"agent also beats the classic rule on cost ({T[QL]['cost_vs_classic_pct']:+.1f}%) and keeps the least stock, but it does so by accepting more stock-out "
  f"days ({pct(T[QL]['stockout_day_share'])}); its fill rate ({pct(T[QL]['fill_rate'])}) still meets the 95% requirement.")
fig("stock_trace.png", "Stock on the shelf under each policy for one series, against real demand", 6.3)
p("**Ethical requirements on the deployed (forecast-driven) policy:** state fill-rate gap "
  f"{T[FD]['ethical_req_1_state_gap_pp']} pp ≤ 2 pp (E1 met); SNAP-day minus non-SNAP fill rate {T[FD]['ethical_req_2_snap_gap_pp']:+.2f} pp ≥ −1 pp "
  "(E2 met). All three policies meet both requirements.")
fig("fairness_fill_rate.png", "Fill rate by state and by SNAP day for each policy", 6.0)
h2("11.6 Error Analysis")
p(f"Errors are larger on event days (MAE {ea['MAE_event_days']:.2f}) than on normal days ({ea['MAE_normal_days']:.2f}), because events are rare in training. "
  f"By store, CA_3 has the highest MAE ({ea['MAE_by_store']['CA_3']}) simply because it sells the most; WI_1 the lowest ({ea['MAE_by_store']['WI_1']}). "
  "The five worst series by WAPE are all **FOODS_3_234**, the item with the $0.05 price weeks and the longest stock-out runs (WAPE above 100%): the "
  "data-quality issue found in EDA is the main source of error. A production system should exclude such items from automatic ordering until their data is "
  "cleaned.")
h2("11.7 Justification of the Final Model")
p("The Optuna-tuned LightGBM is selected because it meets N1 with a margin, is calibrated, does not widen any group gap, and its errors are explained. The "
  "forecast-driven (s,S) policy with EOQ batches is selected as the decision policy because it is cheapest, serves the most demand and meets both ethical "
  "requirements. The Q-learning agent is kept as a research result, not deployed.")

# =====================================================================  CHAPTER 10b RL (inside 12? keep numbering: put RL detail in chapter 9 section?)  -> placed as Chapter 12 intro
# =====================================================================  CHAPTER 12
h1("MODEL DEPLOYMENT AND APPLICATION INTEGRATION")
h2("12.1 Deployment Objectives")
p("Intended users are store managers (one recommendation per item per day) and the analytics owner (monitoring). The production pattern is **batch**: one run "
  "each night after sales are recorded. For the demonstration the same logic is exposed as a **real-time** REST API with an “as-of date” that "
  "replays any day of the test window, so the recommendation can be compared with what really sold.")
h2("12.2 Model Packaging")
p("The three LightGBM boosters (point forecast, P10, P90) are saved as LightGBM text model files (models/model.txt, q10.txt, q90.txt) with "
  "a metadata file (forecaster_meta.json) holding the feature order and the category encodings used in training. Text models are portable across "
  "library versions; a pickled model crashed inside the native LightGBM library on an older Windows/Anaconda set-up during deployment testing, which "
  "is exactly the Dev-Prod gap described in Unit 5. models/q_table.npy stores the learned Q-table.")
p("**Batch scoring.** Because the production pattern is a nightly batch, src/batch_score.py runs the models once over every item-store-day and "
  "writes data/processed/batch_scores.csv with the forecast, the 10th\u201390th percentile range and, for the test window, the exact TreeSHAP contribution "
  "of each feature (LightGBM pred_contrib). The API serves these stored results, so the serving machine needs no machine-learning library at all; "
  "predictions were verified to be identical (maximum difference 0.0) to the original model.")
h2("12.3 API Development")
tbl("API endpoints", ["Endpoint", "Method", "Input", "Output"],
    [["/health", "GET", "—", "status, number of series and features"],
     ["/items", "GET", "—", "valid stores, items and replay dates"],
     ["/forecast", "GET", "store_id, item_id, as_of_date", "7 daily forecasts with 10th–90th percentile and actual sales"],
     ["/recommend-order", "POST (JSON)", "store_id, item_id, on_hand ≥ 0, on_order ≥ 0, as_of_date", "order units, policy, reorder point, safety stock, EOQ, Q-learning comparison, reason text, top-4 SHAP drivers"],
     ["/results", "GET", "—", "headline evaluation results for the dashboard"],
     ["/", "GET", "—", "web UI: order advice (chart, reason, SHAP) and results dashboard"]], [1.2, 0.9, 1.9, 2.4])
h2("12.4 FastAPI Implementation")
p("The service is implemented with FastAPI (app/main.py). Inputs are validated with **Pydantic**: stock values must be integers between 0 and 100,000, "
  "store and item must exist, and the date must lie in the replay window; invalid requests return HTTP 422 with a message. Example response for CA_3, "
  "FOODS_3_090 on 1 April 2016 with 20 units on the shelf:")
B.append({"t": "code", "lines": ['{"recommended_order_units": 643,',
                                 ' "forecast_next_3_days": 431.5, "safety_stock": 73.6,',
                                 ' "reorder_point": 505.1, "eoq_batch": 158.1, "stock_position": 20,',
                                 ' "q_learning_agent_would_order": 575,',
                                 ' "reason": "Expected demand over the next 3 days ... is 431 units; adding a safety',
                                 '            buffer of 74 gives a reorder point of 505 ... order up to 505 + 158 = 643 units.",',
                                 ' "top_forecast_drivers_shap": [rmean_28, lag_7, item_id, rmean_7]}']})
h2("12.5 Containerisation Using Docker")
p("A Dockerfile (python:3.11-slim with only the serving dependencies \u2014 FastAPI, Uvicorn, Pydantic, pandas, NumPy \u2014 plus the source, models, "
  "batch scores and result files) and a .dockerignore were written; the container starts uvicorn on port 8000 with a health check. **Status: written but "
  "not yet built or run** \u2014 reported as incomplete in line with the course rule. The API itself was run and tested outside Docker, including on the "
  "author's Windows laptop.")
h2("12.6 Deployment Testing")
p("tests/test_api.py runs four automated tests with FastAPI's TestClient: health check, rejection of negative stock (422), rejection of an unknown store "
  "(422), and a valid recommendation (positive integer order, 7-day forecast). All pass. Latency over 30 requests: median 11 ms, 95th percentile 14 ms "
  "(requirement N2: ≤ 500 ms, met).")
fig("ui_order_advice.png", "Web UI, order-advice tab: recommendation, reason, forecast vs actual sales with the 80% range, SHAP drivers", 6.0)
fig("ui_dashboard.png", "Web UI, results dashboard tab: model and policy comparison, fairness by group, drift monitor", 6.0)
h2("12.7 Deployment Limitations")
bl("Docker image not built yet; CI workflow not yet executed on GitHub.",
   "The API replays historical dates; a live deployment needs a daily data feed and a scheduler.",
   "The API serves precomputed batch scores; a change of model requires rerunning src/batch_score.py.",
   "Recommendations assume the documented cost parameters; a retailer would plug in its own.")

# =====================================================================  CHAPTER 13
h1("MONITORING, DRIFT AND CONTINUOUS INTEGRATION")
h2("13.1 Model Monitoring Requirements")
tbl("Monitoring plan", ["What", "Metric", "Frequency", "Threshold"],
    [["Input drift", "PSI on top-5 SHAP features + price", "Weekly", "> 0.25 → retrain"],
     ["Forecast quality", "Rolling 7-day MAE", "Daily", "> 1.2 × 6.08 units → retrain"],
     ["Service", "Fill rate, stock-out days", "Daily", "< 95% fill rate → investigate"],
     ["Fairness", "Fill-rate gap by state; SNAP vs non-SNAP", "Weekly", "> 2 pp / < −1 pp → investigate"],
     ["System", "/health, latency", "Continuous", "Down or > 500 ms → alert"]], [1.2, 2.2, 1, 1.8])
h2("13.2 Data Drift")
p("Data drift is a change in the distribution of the inputs, for example prices rising or a different mix of weekdays in a period. The model's learned "
  "relationship may still hold, but it is being applied to inputs unlike those it was trained on.")
h2("13.3 Concept Drift")
p("Concept drift is a change in the relationship between inputs and the target: the same price and the same recent sales now lead to different demand, for "
  "example after a competitor opens nearby or a product's recipe changes. It is detected through rising forecast error (the rolling MAE trigger), since inputs "
  "alone may look unchanged.")
h2("13.4 Drift Detection")
eq("PSI = Σ_bins (a_b − e_b) · ln(a_b / e_b)")
ps = dr["psi"]
seven("Detect when current inputs no longer look like the training data.",
      "Population Stability Index (Equation above) per feature, with 10 bins from the training quantiles.",
      "e_b = share of training rows in bin b; a_b = share of current rows in bin b. Rule of thumb: < 0.10 stable, 0.10–0.25 watch, > 0.25 drift.",
      "NumPy implementation in src/drift.py; Evidently AI DataDriftPreset for the full HTML report.",
      f"Normal spring 2016: all features ≤ {max(ps['Normal spring 2016 (test window)'].values()):.3f}. Holiday season 2015: all ≤ "
      f"{max(ps['Holiday season 2015 (20 Nov - 31 Dec)'].values()):.3f}. Simulated +25% price shock: sell_price PSI = {ps['Simulated price shock (+25%)']['sell_price']:.2f}.",
      "Normal and holiday periods stay below the drift threshold (sell_price is in the watch band), so the trigger is not over-sensitive; a real price shock is "
      "caught immediately. The relative-price feature stays stable by design, so the model is partly robust to a uniform price change.",
      "Retrain triggered only for the price-shock scenario; monitoring thresholds kept as designed.")
fig("drift_psi.png", "PSI per feature for three scenarios against the training data (log scale)", 6.2)
h2("13.5 Monitoring Dashboard")
p("The Evidently AI report (reports/evidently_drift_report.html) compares the training window with the price-shock window feature by feature and is the "
  "dashboard for the analytics owner. The PSI chart above is the compact weekly view. In production the same scripts would run on a schedule and post their "
  "results to the team's dashboard. Status: dashboard documented and generated as static reports; not yet scheduled.")
h2("13.6 Retraining Strategy")
p("**Trigger:** retrain if PSI > 0.25 on any top-5 SHAP feature or on price, **or** the rolling 7-day MAE exceeds 1.2 × 6.08 = 7.30 units. "
  "**Response:** rebuild the dataset with the latest data (new data version), rerun the Optuna search with a reduced budget, pass the CI quality gate, compare "
  "with the current model on the most recent 28 days, and promote only if it is better. The store manager's override remains active throughout.")
h2("13.7 CI/CD with GitHub Actions")
fig("cicd.png", "CI/CD workflow with the quality gate", 6.0)
p("The workflow (.github/workflows/ci.yml) runs on every push or pull request: install dependencies → run the unit tests (features, leakage, API "
  "validation) → train a small LightGBM on 50 of the 200 series → quality gate: **fail the workflow unless WAPE_model ≤ 0.9 × WAPE_baseline** "
  "(src/quality_gate.py). Local run: model WAPE 30.58%, baseline 39.01%, gate ≤ 35.11% → **PASS**. Status: the workflow file is written and the gate "
  "was run locally; it has not yet been executed on GitHub.")

# =====================================================================  CHAPTER 14
h1("RESPONSIBLE AI AND MODEL EXPLAINABILITY")
h2("14.1 Responsible AI Principles")
tbl("Responsible AI principles", ["Principle", "How Project 20 addresses it"],
    [["Fairness", "Requirements E1, E2; Fairlearn group metrics; DPD on stock-out days"],
     ["Transparency", "SHAP reasons with every recommendation; model card; data card"],
     ["Accountability", "Store manager keeps the final decision; versioned data and runs; named owner"],
     ["Privacy", "No personal data; data minimisation"],
     ["Safety", "Pydantic input validation; quality gate; drift-triggered retraining"]], [1.4, 4.6])
h2("14.2 Model Interpretability")
p("Store managers must be able to question an order before placing it. A global explanation (what drives the model overall) and a local explanation (why this "
  "order today) are therefore both required.")
h2("14.3 SHAP Analysis")
sm = fr["shap_mean_abs"]
p(f"SHAP values were computed with TreeExplainer on 2,000 test rows. Globally the strongest drivers are the 28-day mean (mean |SHAP| {sm['rmean_28']}), the 7-day "
  f"mean ({sm['rmean_7']}), last week's same-day sales ({sm['lag_7']}) and the weekday ({sm['wday']}). High recent demand pushes the forecast up; weekends push "
  "it up; price and state matter little once recent demand is known. Values are on the model's log scale (Tweedie link).")
fig("shap_summary.png", "Global SHAP summary: feature impact on the forecast", 5.8)
fig("shap_local.png", "Local SHAP explanation of a single forecast", 5.4)
h2("14.4 DiCE Counterfactual Explanations")
p("**Not implemented.** DiCE is designed mainly for classifiers (“what would change the decision?”). A simpler counterfactual is built into the API: "
  "changing on_hand or on_order shows directly how the recommended order changes (for example, with 600 units already on the shelf the recommendation drops to "
  "zero because the stock position is above the reorder point).")
h2("14.5 Fairness and Risk Review")
p("The fairness concerns from Chapter 7 were re-checked on the final policy: fill-rate gap across states 0.40 pp and SNAP days +0.23 pp, both within "
  "requirements; stock-out DPD 0.58 pp across states. **EU AI Act risk tier: minimal risk** — inventory optimisation is not among the listed high-risk "
  "uses such as credit scoring, recruitment or medical devices. A model card is nevertheless published (docs/model_card.md).")
h2("14.6 Limitations")
bl("Sampling: one US retailer, three states, best-selling items; transfer to Indian retail is untested.",
   "Costs are assumptions; the ranking of policies could change with very different cost ratios.",
   "Demand on stock-out days is estimated, not observed.",
   "The Q-learning agent sees only a 9-bucket stock state; it cannot see weekday or SNAP patterns.",
   "Docker build, GitHub CI execution and DiCE are not completed.")
tbl("Risk mitigation recommendations", ["Risk", "Mitigation"],
    [["Bad data for an item (e.g. FOODS_3_234)", "Exclude items with WAPE > 60% from automatic ordering until data is cleaned"],
     ["Price or demand shock", "PSI + rolling-MAE trigger and retraining protocol"],
     ["Under-serving a group", "Weekly fairness monitor with thresholds E1, E2"],
     ["Over-trust in automation", "Manager override and reason text on every recommendation"]], [2.2, 3.8])

# =====================================================================  CHAPTER 15
h1("PROJECT MANAGEMENT, RESULTS AND CLOSURE")
h2("15.1 Project Timeline and Milestones")
p("The course plan spreads the 13 studio deliverables over 15 weeks. The author was on an approved internship in project management and analytics from "
  "August to November 2026 and could not attend the studios, so the full life cycle was executed afterwards in one compressed solo sprint. Table 15.1 "
  "compares plan and actual honestly.")
tbl("Planned versus actual timeline", ["Studios", "Course plan", "Actual"],
    [["1–3 Scoping, stakeholders, feasibility", "Weeks 1–3", "Compressed sprint after the internship"],
     ["4–6 Data, ethics, features", "Weeks 4–6", "Compressed sprint"],
     ["7–9 Tracking, tuning, evaluation", "Weeks 7–9", "Compressed sprint"],
     ["10–13 API, drift, CI, responsible AI", "Weeks 10–13", "Compressed sprint (Docker build, DiCE pending)"],
     ["14–15 Documentation, presentation", "Weeks 14–15", "14 December 2026"]], [2.3, 1.3, 2.4])
h2("15.2 Team Roles and Responsibilities")
tbl("Contribution matrix", ["Activity", "Krishnav Shende"],
    [["Problem framing, stakeholders, requirements, feasibility", "100%"], ["Data acquisition, EDA, ethics audit", "100%"],
     ["Features, models, tuning, evaluation", "100%"], ["Simulator, policies, Q-learning", "100%"],
     ["API, monitoring, CI, documentation, presentation", "100%"]], [4, 2])
p("This was a solo project. AI assistance (Claude) was used for coding support; problem framing, design decisions and the interpretation of results are the "
  "author's and are explained in the viva.")
h2("15.3 Project Risks and Challenges")
tbl("Risk register", ["Risk / challenge", "Type", "Impact", "Response", "Status"],
    [["Hidden stock-outs distort labels", "Data", "High", "MNAR flag, exclusion, estimation", "Closed"],
     ["First forecast policy ordered every day", "Technical", "Medium", "Added EOQ batching to both rules for a fair comparison", "Closed"],
     ["RL agent may not beat rules", "Technical", "Medium", "Framed as a contest; reported honestly", "Accepted"],
     ["Kaggle blocked on the network", "Operational", "Medium", "Same data from public GitHub mirror; hash logged", "Closed"],
     ["Missed studios (internship)", "Schedule", "High", "Compressed solo sprint; all studios in one repository", "Closed"],
     ["Docker / CI not executed", "Technical", "Low", "Documented as incomplete", "Open"]], [1.8, 0.9, 0.7, 2, 0.7])
h2("15.4 Consolidated Results")
bl(f"Forecast WAPE {pct(tc[LG]['WAPE'])} vs {pct(tc[NV]['WAPE'])} baseline ({(1 - tc[LG]['WAPE'] / tc[NV]['WAPE']) * 100:.0f}% less error); R² {tc[LG]['R2']:.3f}; interval coverage {pct(cal['coverage_test'])}.",
   f"Forecast-driven policy: cost {T[FD]['cost_vs_classic_pct']:+.1f}% vs classic rule, fill rate {pct(T[FD]['fill_rate'])}, stock-out days {pct(T[FD]['stockout_day_share'])}.",
   f"Q-learning agent: cost {T[QL]['cost_vs_classic_pct']:+.1f}% vs classic, fill rate {pct(T[QL]['fill_rate'])}; learnt a reorder-point rule from rewards.",
   "Fairness: all policies meet E1 and E2; forecaster narrows the state gap relative to the baseline.",
   "Working API with validation and explanations (11 ms); drift monitor with a tested trigger; CI quality gate passing locally.")
h2("15.5 Success Criteria Assessment")
tbl("Success criteria: target versus achieved", ["#", "Criterion", "Target", "Achieved", "Met?"],
    [["S1", "Forecast vs baseline", "WAPE ≤ " + pct(fr['requirement_nfr1']['threshold']), pct(tc[LG]['WAPE']), "Yes"],
     ["S2", "Cost vs classic rule", "Lower", f"{T[FD]['cost_vs_classic_pct']:+.1f}%", "Yes"],
     ["S3", "Fill rate", "≥ 95%", pct(T[FD]['fill_rate']), "Yes"],
     ["S4", "State gap", "≤ 2 pp", f"{T[FD]['ethical_req_1_state_gap_pp']} pp", "Yes"],
     ["S5", "SNAP gap", "≥ −1 pp", f"{T[FD]['ethical_req_2_snap_gap_pp']:+.2f} pp", "Yes"],
     ["S6", "API latency", "≤ 500 ms", "11 ms", "Yes"]], [0.4, 1.6, 1.3, 1.3, 0.6])
h2("15.6 Final Project Status")
p("**Status: completed as a working prototype.** Data pipeline, models, simulator, evaluation, fairness audit, API, drift monitor and quality gate are "
  "implemented and run. Not completed: Docker image build and run, CI execution on GitHub, DiCE counterfactuals, scheduled monitoring. The system is not "
  "deployed in a live store.")
h2("15.7 Future Scope")
bl("A deep Q-network agent whose state includes weekday, SNAP day, events and forecast uncertainty.",
   "Build and run the Docker image; execute the CI workflow on GitHub; schedule the drift monitor.",
   "Pilot in one store with the manager override active, measuring real waste and stock-outs.",
   "Re-test the method on Indian retail data (kirana or supermarket chains) and on slow-moving items.",
   "Sensitivity analysis of the policy ranking under different cost assumptions.")
h2("15.8 Conclusion")
p("Project 20 took a retail ordering problem through the complete AI project life cycle. The largest gains did not come from the most advanced algorithm: they "
  "came from understanding the data (hidden stock-outs, odd prices), from honest evaluation on an untouched window, and from turning stakeholder concerns into "
  "measurable requirements. The forecast-driven rule, fed by a calibrated LightGBM forecaster, cut inventory cost by 11% while serving 99.3% of demand and "
  "treating every state and SNAP-day shopper equally. The reinforcement-learning agent learnt a sensible reorder rule purely from rewards, but its coarse view "
  "of the world made it trade service for cost — a useful, honestly reported negative result that defines the next step. The main learning is that in an "
  "AI project the life cycle, not the model, decides success.")

# ---------------- references
B.append({"t": "h1", "text": "REFERENCES"})
refs = [
    "[1] S. Makridakis, E. Spiliotis and V. Assimakopoulos, “M5 accuracy competition: Results, findings, and conclusions,” *International Journal of Forecasting*, vol. 38, no. 4, pp. 1346–1364, 2022.",
    "[2] G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” in *Advances in Neural Information Processing Systems 30*, 2017.",
    "[3] T. Akiba, S. Sano, T. Yanase, T. Ohta and M. Koyama, “Optuna: A next-generation hyperparameter optimization framework,” in *Proc. 25th ACM SIGKDD*, 2019.",
    "[4] S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in *Advances in Neural Information Processing Systems 30*, 2017.",
    "[5] C. J. C. H. Watkins and P. Dayan, “Q-learning,” *Machine Learning*, vol. 8, pp. 279–292, 1992.",
    "[6] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. Cambridge, MA, USA: MIT Press, 2018.",
    "[7] D. Sculley et al., “Hidden technical debt in machine learning systems,” in *Advances in Neural Information Processing Systems 28*, 2015.",
    "[8] M. Mitchell et al., “Model cards for model reporting,” in *Proc. ACM FAccT*, 2019.",
    "[9] T. Gebru et al., “Datasheets for datasets,” *Communications of the ACM*, vol. 64, no. 12, pp. 86–92, 2021.",
    "[10] C. Huyen, *Designing Machine Learning Systems*. Sebastopol, CA, USA: O’Reilly Media, 2022.",
    "[11] S. Bird et al., “Fairlearn: A toolkit for assessing and improving fairness in AI,” Microsoft, Tech. Rep. MSR-TR-2020-32, 2020.",
    "[12] E. A. Silver, D. F. Pyke and D. J. Thomas, *Inventory and Production Management in Supply Chains*, 4th ed. Boca Raton, FL, USA: CRC Press, 2017.",
    "[13] Atlas SkillTech University, “Project Life Cycle Management (BTECH CAP 501): Unit 1 and Unit 2 lecture decks, course file, final report and presentation formats,” 2026.",
]
for r in refs:
    B.append({"t": "p", "text": r})
B.append({"t": "h1", "text": "APPENDIX A — REPOSITORY MAP AND HOW TO REPRODUCE"})
B.append({"t": "code", "lines": [
    "PLM_Project20/",
    "  data/processed/   m5_subset.csv, data_version.json, forecasts_*.csv",
    "  src/              data_prep.py  eda.py  features.py  train_forecast.py",
    "                    inventory_sim.py  drift.py  quality_gate.py",
    "  app/main.py       FastAPI service + demo page",
    "  tests/            test_features.py  test_api.py",
    "  models/           forecaster.joblib  q_table.npy",
    "  reports/          *_results.json, figures/, evidently_drift_report.html",
    "  docs/             project statement, requirements, feasibility, ethics audit,",
    "                    model card, data card",
    "  studios/README.md Studios 1-13 mapped to evidence",
    "  .github/workflows/ci.yml   Dockerfile   requirements.txt",
    "",
    "python src/data_prep.py && python src/eda.py && python src/train_forecast.py",
    "python src/inventory_sim.py && python src/drift.py",
    "pytest -q tests && python src/quality_gate.py",
    "run_demo.bat  ->  http://localhost:8000"]})
B.append({"t": "h1", "text": "APPENDIX B — INDIVIDUAL CONTRIBUTION STATEMENT"})
p("I, Krishnav Shende (Roll No. 2410807), carried out this project alone after completing an approved internship (August–November 2026) during which I "
  "could not attend the project studios. I selected Project 20 from the course catalogue, framed the problem and its stakeholders, defined the requirements "
  "and feasibility, prepared and audited the data, built and evaluated the forecasting models and the ordering policies, and produced the API, monitoring "
  "and documentation. I used an AI assistant (Claude) for coding support and drafting; I reviewed the results and can explain every design decision and "
  "result in this report.")
p("Signature: ____________________          Date: 14 December 2026")

# ===================================================================== PRELIM
def tp(t, size=None, center=True):
    P.append({"t": "p", "text": t, "center": center, **({"size": size} if size else {})})


tp("**ATLAS SKILLTECH UNIVERSITY**", 32)
tp("uGDX School of Technology", 28)
tp("Department of Computer Science — B.Tech CS (Artificial Intelligence & Machine Learning)", 24)
P.append({"t": "blank", "after": 400})
tp("BTECH CAP 501 — Project Life Cycle Management (Specific to AI and ML)", 26)
P.append({"t": "blank", "after": 300})
tp("**FINAL PROJECT IMPLEMENTATION REPORT**", 30)
P.append({"t": "blank", "after": 200})
tp("**Project 20: Optimizing Retail Inventory Replenishment Using Reinforcement Learning**", 34)
P.append({"t": "blank", "after": 400})
tp("Group: Solo (Division Hadoop)", 24)
tp("Submitted by: **Krishnav Shende** — Roll No. 2410807", 26)
tp("Faculty Mentor: Prof. Amrita Banerjee", 24)
tp("Academic Year 2026–27 · Semester 5", 24)

P.append({"t": "h1", "text": "CERTIFICATE OF PROJECT COMPLETION", "center": True})
P.append({"t": "p", "text": "This is to certify that the project titled **“Optimizing Retail Inventory Replenishment Using Reinforcement Learning”** "
          "(Project 20) has been carried out by **Krishnav Shende (Roll No. 2410807)**, a student of the Third Year B.Tech Computer Science (Artificial "
          "Intelligence and Machine Learning) programme at the uGDX School of Technology, Atlas SkillTech University, in partial fulfilment of the requirements "
          "of the course BTECH CAP 501 — Project Life Cycle Management, during the academic year 2026–27."})
P.append({"t": "blank", "after": 1200})
P.append({"t": "p", "text": "Faculty Mentor: ______________________                Head of Department: ______________________"})
P.append({"t": "p", "text": "Date: ____________                                              Place: Mumbai"})

P.append({"t": "h1", "text": "DECLARATION OF ORIGINALITY", "center": True})
P.append({"t": "p", "text": "I hereby declare that this report, “Optimizing Retail Inventory Replenishment Using Reinforcement Learning”, is a record of "
          "work carried out by me as a solo project. The data used is the publicly released M5 (Walmart) dataset, cited in the references. All results reported "
          "were produced by the code in the accompanying repository. Where I used published methods, tools or an AI assistant for coding support, this is "
          "acknowledged. Work that is incomplete is identified as such. This report has not been submitted elsewhere for any degree or course."})
P.append({"t": "blank", "after": 800})
P.append({"t": "p", "text": "Krishnav Shende (Roll No. 2410807)                 Signature: ______________________"})
P.append({"t": "p", "text": "Date: 14 December 2026"})

P.append({"t": "h1", "text": "ACKNOWLEDGEMENT", "center": True})
P.append({"t": "p", "text": "I thank Prof. Amrita Banerjee and the faculty team of Project Life Cycle Management — Prof. Dr. Rabinder Henry, Prof. Sneha "
          "Talreja and Prof. Shakti Sangram Behera — for the course material and formats that structured this work, and for allowing me to complete the "
          "project after my internship. I thank Planners India for the internship in project management and analytics, which showed me why inventory decisions "
          "matter to a business. I also acknowledge the organisers of the M5 competition and Walmart for releasing the data, and the open-source communities "
          "behind LightGBM, Optuna, MLflow, Fairlearn, SHAP, Evidently AI and FastAPI."})

P.append({"t": "h1", "text": "ABSTRACT", "center": True})
P.append({"t": "p", "text":
          "Grocery stores decide every day how much of each product to reorder; ordering too little empties shelves and ordering too much ties up cash and spoils "
          "food. This project addresses Project 20 of the course catalogue by managing a complete AI life cycle for daily inventory replenishment, using the public "
          "M5 Walmart dataset: 20 best-selling food items in 10 stores across California, Texas and Wisconsin (188,400 item-store-days, 2013–2016). "
          "Exploratory analysis revealed hidden stock-outs (5.9% of days, missing not at random), Christmas closures, anomalous price weeks and strong weekday and "
          "SNAP-benefit-day effects. A LightGBM forecaster with a Tweedie loss and leakage-free lag features was tuned with Optuna (25 trials) and tracked in "
          f"MLflow; on an untouched 84-day test window it reached a WAPE of {pct(tc[LG]['WAPE'])} against {pct(tc[NV]['WAPE'])} for a seasonal-naive baseline "
          f"(R² {tc[LG]['R2']:.3f}), with an 80% prediction interval covering {pct(cal['coverage_test'])} of actual sales. A simulator replaying real demand "
          "compared a classic (s,S) reorder rule, a forecast-driven (s,S) rule and a tabular Q-learning agent. The forecast-driven rule was best, cutting total "
          f"inventory cost by {abs(T[FD]['cost_vs_classic_pct']):.1f}% with a {pct(T[FD]['fill_rate'])} fill rate; the Q-learning agent cut cost by "
          f"{abs(T[QL]['cost_vs_classic_pct']):.1f}% but accepted more stock-outs. Fairness audits with Fairlearn showed no state or SNAP-day group served worse "
          "(gaps of 0.40 and +0.23 percentage points). The solution is deployed as a validated FastAPI service with SHAP explanations, a PSI/Evidently drift "
          "monitor with a retraining trigger, and a GitHub Actions quality gate. Status: working prototype; the Docker build and CI execution on GitHub remain "
          "to be completed."})

P.append({"t": "h1", "text": "TABLE OF CONTENTS", "center": True})
P.append({"t": "toc", "entries": "__TOC__"})
P.append({"t": "h1", "text": "LIST OF FIGURES", "center": True})
P.append({"t": "toc", "entries": [{"text": f[1], "lvl": 3, "page": toc_pages.get(f[1], "")} for f in FIGS]})
P.append({"t": "h1", "text": "LIST OF TABLES", "center": True})
P.append({"t": "toc", "entries": [{"text": t[1], "lvl": 3, "page": toc_pages.get(t[1], "")} for t in TABS]})
P.append({"t": "h1", "text": "LIST OF ABBREVIATIONS", "center": True})
abbr = [["AI / ML", "Artificial Intelligence / Machine Learning"], ["API", "Application Programming Interface"], ["CI/CD", "Continuous Integration / Continuous Delivery"],
        ["CRISP-DM", "Cross-Industry Standard Process for Data Mining"], ["DPD", "Demographic Parity Difference"], ["DVC", "Data Version Control"],
        ["EDA", "Exploratory Data Analysis"], ["EOQ", "Economic Order Quantity"], ["GDPR", "General Data Protection Regulation"], ["IQR", "Interquartile Range"],
        ["MAE", "Mean Absolute Error"], ["MAPE", "Mean Absolute Percentage Error"], ["MCAR / MAR / MNAR", "Missing Completely At Random / At Random / Not At Random"],
        ["MI", "Mutual Information"], ["MSE / RMSE", "(Root) Mean Squared Error"], ["PSI", "Population Stability Index"], ["RL", "Reinforcement Learning"],
        ["ROI", "Return on Investment"], ["SHAP", "SHapley Additive exPlanations"], ["SNAP", "Supplemental Nutrition Assistance Program"],
        ["TDSP", "Team Data Science Process (Microsoft)"], ["TPE", "Tree-structured Parzen Estimator"], ["WAPE", "Weighted Absolute Percentage Error"]]
P.append({"t": "tbl", "caption": "", "headers": ["Abbreviation", "Full form"], "rows": abbr, "widths": [1.5, 4.5]})

# chapter TOC entries
toc = []
for b in B:
    if b["t"] == "h1":
        toc.append({"text": b["text"], "lvl": 1, "page": toc_pages.get(b["text"], "")})
    elif b["t"] == "h2":
        toc.append({"text": b["text"], "lvl": 2, "page": toc_pages.get(b["text"], "")})
for b in P:
    if b.get("entries") == "__TOC__":
        b["entries"] = toc

spec = {"title": "Project 20 - Final Project Report - Krishnav Shende", "prelim": P, "body": B}
(ROOT / "report_build" / "spec.json").write_text(json.dumps(spec))
(ROOT / "report_build" / "headings.json").write_text(json.dumps({"headings": [e["text"] for e in toc],
                                                               "captions": [f[1] for f in FIGS] + [t[1] for t in TABS]}))
print("blocks", len(B), "figs", len(FIGS), "tables", len(TABS), "toc", len(toc))
