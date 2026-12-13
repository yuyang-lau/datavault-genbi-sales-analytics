# Building a Data Vault Model for Source-Independent Sales Analytics with GenBI

[![Interactive Schema Explorer](https://img.shields.io/badge/VaultLens-Interactive%20Schema%20Explorer-4f46e5?style=for-the-badge)](https://yuyanglau222.github.io/datavault-genbi-sales-analytics/)
[![Platform](https://img.shields.io/badge/Platform-Microsoft%20Fabric%20%7C%20DuckDB-0284c7?style=for-the-badge)]()
[![Modelling](https://img.shields.io/badge/Architecture-Data%20Vault%202.0%20%2B%20Star%20Schema-059669?style=for-the-badge)]()

An end-to-end analytical data engineering and conversational Business Intelligence (GenBI) prototype that unifies structurally asymmetric **Salesforce** and **Odoo** CRM exports into a single source-independent **Data Vault 2.0** warehouse and **Dimensional Information Mart**, enabling natural-language querying via Gemini LLMs.

🔗 **Live Interactive Schema & Lineage Explorer:** [https://yuyanglau222.github.io/datavault-genbi-sales-analytics/](https://yuyanglau222.github.io/datavault-genbi-sales-analytics/)

---

## Project Overview

Enterprise organizations frequently operate multiple CRM platforms across regional subsidiaries or post-merger business units—such as **Salesforce** (opportunity-centric pipeline tracking) and **Odoo** (lead-to-sales-order workflows with tax-inclusive pricing variants). Traditional point-to-point ETL pipelines tightly couple downstream BI reports to source-specific schemas, making schema evolution brittle and cross-CRM metric reconciliation error-prone.

This project addresses that challenge through a decoupled three-tier architecture:
1. **Raw Data Vault 2.0 (`raw_vault` — 17 Tables):** Insert-only integration layer separating canonical business keys (**4 Hubs**), transactional associations (**2 Links**), and source-aligned historised attributes (**11 Satellites**) using deterministic **SHA-256** hash keys and `hash_diff` change digests.
2. **Dimensional Information Mart (`mart` — 6 Tables):** Conformed Star Schema (**4 Dimensions**, **2 Fact Tables**) applying unified lifecycle status mapping (`Confirmed`, `Open Pipeline`, `Lost/Cancelled`), tax-stripping normalisation into governed MYR net/tax/gross measures, and automated header-to-line mismatch audit flags.
3. **GenBI Semantic Layer & Interactive Prototype (`DuckDB` + `Streamlit` + `Gemini`):** Schema-grounded natural-language-to-SQL engine validated against deterministic ground-truth metrics for accuracy, read-only safety, and cross-CRM consistency.

---

## Architecture Pipeline

```text
generate_crm_datasets.py (Batch 1 & Batch 2 CSVs + Ground Truth JSON)
       │
       ▼
01_load_staging.ipynb       ──► Microsoft Fabric Staging Delta Tables (VAT norm & change digests)
       │
       ▼
02_load_raw_vault.ipynb     ──► raw_vault (4 Hubs, 2 Links, 11 Satellites via SHA-256)
       │
       ▼
03_build_mart.ipynb         ──► mart Star Schema (4 Dimensions, 2 Facts) + Automated Reconciliation
       │
       ├──► 04_genbi_eval.ipynb  ──► Gemini Schema-Grounded Text-to-SQL Accuracy Evaluation
       └──► app.py               ──► DuckDB + Streamlit Conversational Sales Analytics App

---

## Warehouse Schema Blueprint (23 Tables · 24 Relationships)

Explore all tables, primary/hash keys, foreign keys, and animated `1 → *` lineage interactively on **[VaultLens](https://www.google.com/url?sa=E&source=gmail&q=https://yuyanglau222.github.io/datavault-genbi-sales-analytics/)**.

### 1. Raw Vault Schema (`raw_vault` — 17 Tables)

| Entity Type | Tables | Role |
| --- | --- | --- |
| **Hubs (4)** | `hub_customer`, `hub_product`, `hub_salesperson`, `hub_sales_event` | Store unique SHA-256 business key hashes (`hk_*`), canonical business keys (`bk_*`), and resolution provenance (`match_method`). |
| **Links (2)** | `link_sales_order`, `link_sales_line` | Model many-to-many relationships connecting sales events to customers, salespeople, and product line items. |
| **Satellites (11)** | `sat_customer_sf`, `sat_customer_odoo`, `sat_product_sf`, `sat_product_odoo`, `sat_salesperson_sf`, `sat_salesperson_odoo`, `sat_sales_sf`, `sat_lead_odoo`, `sat_order_odoo`, `sat_line_sf`, `sat_line_odoo` | Track source-specific descriptive attributes and historical changes over time via `load_date` and `hash_diff`. |

### 2. Information Mart Schema (`mart` — 6 Tables)

| Entity Type | Tables | Role |
| --- | --- | --- |
| **Dimensions (4)** | `dim_customer`, `dim_product`, `dim_salesperson`, `dim_date` | Conformed master entities with cross-CRM `source_presence` flags (`Both`, `Salesforce Only`, `Odoo Only`). |
| **Facts (2)** | `fact_sales_event`, `fact_sales_line` | Event-grain and line-grain analytical facts exposing governed MYR measures (`clean_net_amount`, `clean_tax_amount`, `clean_gross_amount`) and audit flags. |

---

## Repository Structure

```text
datavault-genbi-sales-analytics/
├── docs/
│   └── index.html                  # Self-contained VaultLens interactive schema explorer (GitHub Pages)
├── output/                         # Generated synthetic CRM CSV batches & ground_truth_metrics.json
├── notebooks/
│   ├── 01_load_staging.ipynb       # Fabric Spark ingestion, VAT normalisation & hash_diff computation
│   ├── 02_load_raw_vault.ipynb     # Idempotent Data Vault 2.0 Hub, Link & Satellite loader
│   ├── 03_build_mart.ipynb         # Dimensional mart transformation & ground-truth reconciliation
│   └── 04_genbi_eval.ipynb         # Schema-prompted Gemini GenBI evaluation suite
├── app.py                          # Local DuckDB + Streamlit conversational BI prototype
├── generate_crm_datasets.py        # Multi-batch synthetic Salesforce & Odoo CRM data generator
├── requirements.txt                # Python dependencies
└── README.md

```

---

## Getting Started

### 1. Clone the Repository & Install Dependencies

```bash
git clone [https://github.com/yuyanglau222/datavault-genbi-sales-analytics.git](https://github.com/yuyanglau222/datavault-genbi-sales-analytics.git)
cd datavault-genbi-sales-analytics
pip install -r requirements.txt

```

### 2. Generate Synthetic CRM Batches & Ground Truth

```bash
python generate_crm_datasets.py

```

This generates Batch 1 (initial historical load) and Batch 2 (incremental updates and new transactions) for both Salesforce and Odoo schemas inside `output/`, alongside `ground_truth_metrics.json` for automated pipeline reconciliation.

### 3. Execute the Warehouse & Evaluation Pipeline

* **Microsoft Fabric Lakehouse (`lakehouse_crm_analytics`):** Upload the generated CSVs to `Files/raw/` and run notebooks `01_load_staging.ipynb` through `04_genbi_eval.ipynb` sequentially.
* **Local Streamlit Prototype:** Launch the conversational sales analytics interface backed by DuckDB:
```bash
streamlit run app.py

```



---

## Acknowledgments & Academic Context

Developed as an undergraduate data analytics research project investigating source-independent data warehousing and LLM-driven Business Intelligence. AI coding and documentation assistants (Gemini and Claude) were utilized during iterative prototyping and frontend visualization design.

```

```
