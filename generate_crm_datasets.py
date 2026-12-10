#!/usr/bin/env python3
"""
generate_crm_datasets.py
========================
Generates two synthetic CRM sales datasets (a Salesforce-shaped export and an
Odoo-shaped export) from ONE shared "business reality", for a Data Vault 2.0 +
GenBI source-independence prototype.

Run:   python generate_crm_datasets.py [--out output]
Needs: pandas, numpy (Faker optional but used automatically when installed).

Design in one paragraph
-----------------------
A master pool (150 customers, 40 products, 15 salespersons, 800 sales events in
2025) is created first. Each customer/product/event is placed in Salesforce
only, Odoo only, or both (70% shared; the other 30% split evenly between the two
systems). Both systems are then *projected* from the master with different
structures and semantics. Batch 1 is the initial load (as of 2025-12-31); batch 2
is a delta load (as of 2026-01-31). Known defects are injected and logged, and
ground-truth metrics are computed three ways: master truth, master truth
restricted to what each system holds, and what each system's files actually say.

Defaults chosen where the brief was open (all are constants below):
* Overlap per entity type: 105/23/22 customers, 28/6/6 products, 560/120/120
  events (both/SF-only/Odoo-only). All 15 salespersons exist in both systems.
* Event lifecycle -> Salesforce stage / Odoo CRM stage / Odoo order state:
    prospecting   -> Prospecting          / New        / (no order)
    qualification -> Qualification        / Qualified  / (no order)
    quotation     -> Proposal/Price Quote / Proposition/ draft | sent
    won           -> Closed Won           / Won        / sale | done
    lost          -> Closed Lost          / lost(active=False) / cancel (60%) or no order
* Odoo also gets crm_stage.csv and crm_lead.csv (pipeline) and sale_order gets an
  extra opportunity_id column (as added by Odoo's sale_crm module), so every
  event can be traced across systems. Everything else follows the brief.
* Single currency (MYR); line tax rates 0%, 6%, 8%; no discounts.
* Odoo orders use either a tax-exclusive or tax-inclusive price convention
  (tax_included_flag is a synthetic helper column, not a native Odoo field).
* Batch 2 files are DELTAS: new + changed rows only (per system: 50 new events,
  30 stage/status updates, 15 customer attribute changes) plus 10 exact
  duplicate rows (5 re-sent batch-1 rows, 5 repeated batch-2 rows).
* Win rate = won / (won + lost). Open pipeline = net value of non-closed events.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from copy import deepcopy
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:  # Faker is optional so the script can also run where it is not installed
    from faker import Faker

    HAVE_FAKER = True
except ImportError:  # pragma: no cover
    Faker = None
    HAVE_FAKER = False

# =============================================================================
# 0. Configuration
# =============================================================================
SEED = 42

N_CUSTOMERS, N_PRODUCTS, N_SALESPERSONS = 150, 40, 15
CUST_SPLIT = {"both": 105, "sf": 23, "odoo": 22}        # 70% shared
PROD_SPLIT = {"both": 28, "sf": 6, "odoo": 6}           # 70% shared
EVENT_SPLIT_B1 = {"both": 560, "sf": 120, "odoo": 120}  # 800 events, 70% shared
EVENT_SPLIT_B2 = {"both": 35, "sf": 15, "odoo": 15}     # 65 new events -> 50 per system
UPDATES_B2 = {"both": 21, "sf": 9, "odoo": 9}           # 30 status updates per system
CUST_CHANGES_B2 = {"both": 10, "sf": 5, "odoo": 5}      # 15 customer changes per system
DUPLICATES_PER_SYSTEM = 10                              # 5 re-sent + 5 repeated
DEFECT_RATE = 0.02
VAT_VARIANT_RATE = 0.05
NAME_VARIANT_RATE = 0.15                                # of shared customers, in Odoo

AS_OF_B1 = datetime(2025, 12, 31, 23, 59, 59)
AS_OF_B2 = datetime(2026, 1, 31, 23, 59, 59)
WINDOW_B1 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
WINDOW_B2 = (datetime(2026, 1, 1), datetime(2026, 1, 31))

SF_STAGES = ["Prospecting", "Qualification", "Proposal/Price Quote", "Closed Won", "Closed Lost"]
SF_OPEN = ["Prospecting", "Qualification", "Proposal/Price Quote"]
SF_PROB = {"Prospecting": 10, "Qualification": 25, "Proposal/Price Quote": 50,
           "Closed Won": 100, "Closed Lost": 0}
ODOO_STAGES = [(1, "New", 1, False), (2, "Qualified", 2, False),
               (3, "Proposition", 3, False), (4, "Won", 4, True)]
ODOO_PROB = {1: 10, 2: 30, 3: 60, 4: 100}               # deliberately differs from Salesforce

MONTHS_B1 = [f"2025-{m:02d}" for m in range(1, 13)]
MONTHS_B2 = MONTHS_B1 + ["2026-01"]

INDUSTRIES = ["Manufacturing", "Retail", "Logistics", "Healthcare", "Education",
              "Financial Services", "Construction", "Hospitality", "Technology", "Agriculture"]
COUNTRIES = ["Malaysia", "Singapore", "Indonesia", "Thailand", "Vietnam", "Philippines", "Brunei"]
COUNTRY_P = [0.70, 0.12, 0.06, 0.04, 0.03, 0.03, 0.02]
REGIONS = ["Northern", "Central", "Southern", "East Coast", "East Malaysia"]
FAMILIES = ["Hardware", "Software", "Services", "Accessories", "Consumables"]
BIZ_WORDS = ["Trading", "Logistics", "Engineering", "Holdings", "Industries", "Solutions",
             "Supplies", "Resources", "Marketing", "Technologies", "Systems", "Ventures"]
TOPICS = ["Annual Supply Agreement", "System Upgrade", "Q1 Replenishment", "Service Contract",
          "Equipment Package", "Licence Renewal", "Pilot Project", "Bulk Order",
          "Maintenance Plan", "Expansion Order"]
ADJ = ["Compact", "Industrial", "Smart", "Premium", "Standard", "Advanced", "Portable",
       "Modular", "Secure", "Rapid", "Heavy-Duty", "Eco"]
NOUN = ["Scanner", "Printer", "Router", "Sensor", "Terminal", "Controller", "License Pack",
        "Support Plan", "Cable Kit", "Battery Pack", "Display", "Gateway", "Tablet", "Server"]
FALLBACK_FIRST = ["Ahmad", "Siti", "Wei Jie", "Mei Ling", "Raj", "Priya", "Hafiz", "Nurul", "Jun Hao",
                  "Aisyah", "Kumar", "Farah", "Daniel", "Sarah", "Kevin", "Amirul", "Lakshmi",
                  "Zul", "Hui Min", "Arjun"]
FALLBACK_LAST = ["Abdullah", "Tan", "Lim", "Wong", "Kumar", "Rahman", "Ismail", "Lee", "Chong",
                 "Nair", "Hassan", "Ong", "Ibrahim", "Teh", "Singh", "Yusof", "Goh", "Pillai",
                 "Hamid", "Chua", "Ng", "Aziz", "Lau", "Razak", "Ho", "Mansor", "Yap", "Daud"]

SF_PREFIX = {"account": "001", "user": "005", "product": "01t", "opp": "006", "line": "00k"}
B62 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
CHK = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"

SF_NUMERIC = {"opportunity": ["Amount", "Probability"],
              "opportunity_line_item": ["Quantity", "UnitPrice", "TotalPrice"],
              "product2": ["UnitPrice"]}
OD_NUMERIC = {"crm_lead": ["expected_revenue", "probability", "stage_id"],
              "sale_order": ["amount_untaxed", "amount_tax", "amount_total"],
              "sale_order_line": ["product_uom_qty", "price_unit", "tax_rate",
                                  "price_subtotal", "price_tax", "price_total"],
              "product_product": ["list_price"]}
SF_KEYS = {"account": "Id", "user": "Id", "product2": "Id",
           "opportunity": "Id", "opportunity_line_item": "Id"}
OD_KEYS = {"res_partner": "id", "res_users": "id", "product_product": "id", "crm_stage": "id",
           "crm_lead": "id", "sale_order": "id", "sale_order_line": "id"}


# =============================================================================
# 1. Small helpers
# =============================================================================
def r2(x) -> float:
    return round(float(x), 2) + 0.0


def ri(rng, lo: int, hi: int) -> int:
    """Random int in [lo, hi] inclusive."""
    return int(rng.integers(lo, hi + 1))


def sf_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def od_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def dstr(d) -> str:
    return d.strftime("%Y-%m-%d")


def sf_18(id15: str) -> str:
    """Salesforce 15 -> 18 character ID (real case-safe checksum algorithm)."""
    suffix = ""
    for i in range(0, 15, 5):
        bits = sum(1 << j for j, ch in enumerate(id15[i:i + 5]) if ch.isupper())
        suffix += CHK[bits]
    return id15 + suffix


class SfIds:
    def __init__(self, rng):
        self.rng, self.used = rng, set()

    def new(self, kind: str) -> str:
        while True:
            body = "".join(B62[i] for i in self.rng.integers(0, 62, size=12))
            sid = sf_18(SF_PREFIX[kind] + body)
            if sid not in self.used:
                self.used.add(sid)
                return sid


class Names:
    """Uses Faker when installed, otherwise a built-in pool (recorded in metadata)."""

    def __init__(self, rng):
        self.rng, self.fake = rng, None
        if HAVE_FAKER:
            Faker.seed(SEED)
            self.fake = Faker("en_US")
            self.fake.seed_instance(SEED)

    def person(self) -> str:
        if self.fake:
            return self.fake.name()
        return f"{self.rng.choice(FALLBACK_FIRST)} {self.rng.choice(FALLBACK_LAST)}"

    def surname(self) -> str:
        if self.fake:
            return self.fake.last_name()
        return str(self.rng.choice(FALLBACK_LAST))


def slug(text: str, n: int = 16) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())[:n]


def odoo_name(name: str, kind) -> str:
    """Odoo-side spelling of a customer name (identity noise for entity resolution)."""
    if kind == "upper":
        return name.upper()
    if kind == "nopunct":
        return name.replace(".", "").replace(",", "")
    if kind == "abbrev":
        return name.replace("Berhad", "Bhd").replace("Enterprise", "Ent.")
    return name


def rename_company(name: str) -> str:
    if name.endswith("Sdn. Bhd."):
        return name[: -len("Sdn. Bhd.")] + "Berhad"
    if name.endswith("Berhad"):
        return name[: -len("Berhad")] + "Holdings Berhad"
    return name[: -len("Enterprise")] + "Sdn. Bhd."


def fmt_vat(reg: str) -> str:
    return f"MY{reg}"


# =============================================================================
# 2. Master data ("shared business reality")
# =============================================================================
def presence_list(split: dict, rng) -> list:
    items = ["both"] * split["both"] + ["sf"] * split["sf"] + ["odoo"] * split["odoo"]
    return [items[i] for i in rng.permutation(len(items))]


def build_people(rng, names) -> dict:
    people, used = {}, set()
    for i in range(N_SALESPERSONS):
        name = names.person()
        email = f"{slug(name, 20)}@salesco.example"
        while email in used:
            email = f"{slug(name, 18)}{ri(rng, 2, 99)}@salesco.example"
        used.add(email)
        region = REGIONS[i % len(REGIONS)]
        people[f"SP{i + 1:02d}"] = dict(key=f"SP{i + 1:02d}", name=name, email=email,
                                         emp_code=f"EMP{i + 1:03d}", region=region,
                                         team=f"Team {region}")
    return people


def build_customers(rng, names) -> dict:
    pres = presence_list(CUST_SPLIT, rng)
    custs, used_name, used_reg, used_email = {}, set(), set(), set()
    for i in range(N_CUSTOMERS):
        while True:
            base = f"{names.surname()} {BIZ_WORDS[ri(rng, 0, len(BIZ_WORDS) - 1)]}"
            suffix = str(rng.choice(["Sdn. Bhd.", "Berhad", "Enterprise"], p=[0.7, 0.2, 0.1]))
            name = f"{base} {suffix}"
            if name not in used_name:
                break
        used_name.add(name)
        while True:
            reg = f"{ri(rng, 1995, 2023)}{ri(rng, 1, 12):02d}{ri(rng, 0, 999999):06d}"
            if reg not in used_reg:
                break
        used_reg.add(reg)
        email = f"{rng.choice(['info', 'sales', 'accounts', 'admin'])}@{slug(base)}.com.my"
        while email in used_email:
            email = f"{rng.choice(['info', 'sales', 'accounts', 'admin'])}{ri(rng, 2, 99)}@{slug(base)}.com.my"
        used_email.add(email)
        created = datetime(2023, 1, 1, 9) + timedelta(days=ri(rng, 0, 729), hours=ri(rng, 0, 8),
                                                      minutes=ri(rng, 0, 59), seconds=ri(rng, 0, 59))
        key = f"C{i + 1:03d}"
        custs[key] = dict(key=key, short=base, name=name, reg_no=reg, email=email,
                          industry=str(rng.choice(INDUSTRIES)),
                          country=str(rng.choice(COUNTRIES, p=COUNTRY_P)),
                          created_dt=created, presence=pres[i], name_variant=None, vat_variant=None)
    # Odoo-side name variants for a share of the SHARED customers (entity-resolution noise)
    shared = sorted(k for k, c in custs.items() if c["presence"] == "both")
    n_var = int(round(NAME_VARIANT_RATE * len(shared)))
    for k in rng.choice(shared, size=n_var, replace=False):
        c = custs[str(k)]
        opts = ["upper", "nopunct"] if c["name"].endswith("Sdn. Bhd.") else ["upper", "abbrev"]
        c["name_variant"] = str(rng.choice(opts))
    return custs


def build_products(rng) -> dict:
    pres = presence_list(PROD_SPLIT, rng)
    prods, used = {}, set()
    for i in range(N_PRODUCTS):
        while True:
            name = f"{ADJ[ri(rng, 0, len(ADJ) - 1)]} {NOUN[ri(rng, 0, len(NOUN) - 1)]}"
            if name not in used:
                break
        used.add(name)
        price = r2(np.exp(rng.uniform(np.log(30), np.log(4000))))
        prods[f"P{i + 1:02d}"] = dict(key=f"P{i + 1:02d}", sku=f"SKU-{1001 + i}", name=name,
                                      family=str(rng.choice(FAMILIES)), price=price,
                                      tax_rate=float(rng.choice([0.0, 0.06, 0.08], p=[0.3, 0.4, 0.3])),
                                      presence=pres[i])
    return prods


def pool_for(items: dict, presence: str) -> list:
    ok = {"both": ("both",), "sf": ("both", "sf"), "odoo": ("both", "odoo")}[presence]
    return sorted(k for k, v in items.items() if v["presence"] in ok)


def initial_state(rng, ev: dict, kind: str, as_of: datetime) -> dict:
    """Event status at creation batch; also fixes static order fields on the event."""
    created = ev["created_dt"]
    st = dict(stage=None, close_dt=None, close_date=None, sf_modified=None, order_state=None,
              order_date=None, order_write=None, lead_stage_id=None, lead_active=True)
    ev["order_created_dt"] = None
    if kind in ("prospecting", "qualification"):
        st["stage"] = "Prospecting" if kind == "prospecting" else "Qualification"
        st["lead_stage_id"] = 1 if kind == "prospecting" else 2
        st["close_date"] = (created + timedelta(days=ri(rng, 14, 120))).date()
        st["sf_modified"] = min(as_of, created + timedelta(hours=ri(rng, 1, 24 * 40)))
    elif kind == "quotation":
        oc = min(created + timedelta(hours=ri(rng, 2, 96)), as_of).replace(microsecond=0)
        ev["order_created_dt"] = oc
        st.update(stage="Proposal/Price Quote", lead_stage_id=3,
                  order_state="draft" if rng.random() < 0.4 else "sent", order_date=oc,
                  order_write=min(as_of, oc + timedelta(hours=ri(rng, 1, 24 * 15))),
                  close_date=(created + timedelta(days=ri(rng, 14, 120))).date())
        st["sf_modified"] = st["order_write"]
    else:  # won / lost
        close = created + timedelta(days=ri(rng, 7, 90), hours=ri(rng, 0, 7))
        if close > as_of:
            close = as_of - timedelta(hours=ri(rng, 1, 47))
        close = close.replace(microsecond=0)
        st.update(close_dt=close, close_date=close.date(), sf_modified=close)
        has_quote = kind == "won" or rng.random() < 0.6
        if has_quote:
            oc = created + timedelta(hours=ri(rng, 2, 96))
            if oc >= close:
                oc = created + (close - created) / 2
            ev["order_created_dt"] = oc.replace(microsecond=0)
        if kind == "won":
            locked = close <= as_of - timedelta(days=45) and rng.random() < 0.6
            st.update(stage="Closed Won", lead_stage_id=4, order_state="done" if locked else "sale",
                      order_date=close, order_write=close)
        else:
            st.update(stage="Closed Lost", lead_active=False,
                      lead_stage_id=3 if has_quote else ri(rng, 1, 2))
            if has_quote:
                st.update(order_state="cancel", order_date=ev["order_created_dt"], order_write=close)
    return st


def make_events(rng, M, split, window, as_of, type_p, batch, start_idx, force_cov) -> list:
    pres = presence_list(split, rng)
    span = (window[1] - window[0]).days
    kinds = ["prospecting", "qualification", "quotation", "won", "lost"]
    cust_w = M.cust_weight
    sf_c = iter(M.cust_only["sf"] if force_cov else [])
    od_c = iter(M.cust_only["odoo"] if force_cov else [])
    sf_p = iter(M.prod_only["sf"] if force_cov else [])
    od_p = iter(M.prod_only["odoo"] if force_cov else [])
    events = []
    for n, presence in enumerate(pres):
        key = f"E{start_idx + n:04d}"
        created = window[0] + timedelta(days=ri(rng, 0, span), hours=ri(rng, 8, 18),
                                        minutes=ri(rng, 0, 59), seconds=ri(rng, 0, 59))
        forced_c = forced_p = None
        if presence == "sf":
            forced_c, forced_p = next(sf_c, None), next(sf_p, None)
        elif presence == "odoo":
            forced_c, forced_p = next(od_c, None), next(od_p, None)
        if forced_c:
            cust = forced_c
        else:
            pool = M.cust_pool[presence]
            w = np.array([cust_w[k] for k in pool])
            cust = pool[int(rng.choice(len(pool), p=w / w.sum()))]
        kind = str(rng.choice(kinds, p=type_p))
        if kind in ("won", "lost") and created + timedelta(days=7) > as_of:
            kind = str(rng.choice(["qualification", "quotation"]))
        if kind == "prospecting" or kind == "qualification":
            pass
        # lines
        pp = M.prod_pool[presence]
        n_lines = min(int(rng.choice([1, 2, 3, 4], p=[0.3, 0.35, 0.25, 0.1])), len(pp))
        chosen = [str(x) for x in rng.choice(pp, size=n_lines, replace=False)]
        if forced_p and forced_p not in chosen:
            chosen[0] = forced_p
        lines, net, tax = [], 0.0, 0.0
        for ln, pk in enumerate(chosen, 1):
            p = M.products[pk]
            qty = ri(rng, 1, 20)
            line_net = r2(qty * p["price"])
            line_tax = r2(line_net * p["tax_rate"])
            lines.append(dict(line_no=ln, product_key=pk, qty=qty, unit_net=p["price"],
                              rate=p["tax_rate"], line_net=line_net, line_tax=line_tax))
            net, tax = net + line_net, tax + line_tax
        short = M.customers[cust]["short"]
        topic = TOPICS[ri(rng, 0, len(TOPICS) - 1)]
        ev = dict(key=key, batch_created=batch, customer_key=cust,
                  owner_key=f"SP{ri(rng, 1, N_SALESPERSONS):02d}", created_dt=created.replace(microsecond=0),
                  presence=presence, topic=topic, sf_name=f"{short} - {topic}",
                  od_name=f"{topic} / {short}", tax_included=bool(rng.random() < 0.4),
                  net=r2(net), tax=r2(tax), gross=r2(net + tax), kind=kind)
        ev["state"] = initial_state(rng, ev, kind, as_of)
        M.lines[key] = lines
        events.append(ev)
    return events


def jan_ts(rng, floor_day: int = 2) -> datetime:
    return datetime(2026, 1, ri(rng, floor_day, 31), ri(rng, 9, 18), ri(rng, 0, 59), ri(rng, 0, 59))


def build_master(rng, names) -> SimpleNamespace:
    M = SimpleNamespace()
    M.people = build_people(rng, names)
    M.customers = build_customers(rng, names)
    M.products = build_products(rng)
    M.cust_pool = {p: pool_for(M.customers, p) for p in ("both", "sf", "odoo")}
    M.prod_pool = {p: pool_for(M.products, p) for p in ("both", "sf", "odoo")}
    M.cust_only = {p: sorted(k for k, c in M.customers.items() if c["presence"] == p) for p in ("sf", "odoo")}
    M.prod_only = {p: sorted(k for k, c in M.products.items() if c["presence"] == p) for p in ("sf", "odoo")}
    order = [str(k) for k in rng.permutation(sorted(M.customers))]
    M.cust_weight = {k: 1.0 / (i + 1) ** 0.5 for i, k in enumerate(order)}
    M.lines, M.events = {}, {}

    b1 = make_events(rng, M, EVENT_SPLIT_B1, WINDOW_B1, AS_OF_B1, [0.14, 0.11, 0.20, 0.30, 0.25],
                     1, 1, True)
    b2 = make_events(rng, M, EVENT_SPLIT_B2, WINDOW_B2, AS_OF_B2, [0.22, 0.18, 0.30, 0.15, 0.15],
                     2, len(b1) + 1, False)
    for ev in b1 + b2:
        M.events[ev["key"]] = ev
    M.state = {1: {e["key"]: e["state"] for e in b1}, 2: {}}
    for e in b1:
        M.state[2][e["key"]] = deepcopy(e["state"])
    for e in b2:
        M.state[2][e["key"]] = e["state"]
    for e in b1 + b2:
        del e["state"]

    # ---- customer attribute state per batch -------------------------------------------------
    M.cust_state = {1: {}, 2: {}}
    for k, c in M.customers.items():
        s = dict(name=c["name"], industry=c["industry"], country=c["country"], email=c["email"],
                 modified=c["created_dt"])
        M.cust_state[1][k], M.cust_state[2][k] = dict(s), dict(s)

    # ---- batch 2: stage/status updates ------------------------------------------------------
    M.updates = []
    b1_keys = [e["key"] for e in b1]
    for grp, n in UPDATES_B2.items():
        n_prosp = int(round(0.3 * n))
        n_quote = n - n_prosp
        n_won = int(round(0.65 * n_quote))
        quote_pool = sorted(k for k in b1_keys if M.events[k]["presence"] == grp
                            and M.state[1][k]["stage"] == "Proposal/Price Quote")
        prosp_pool = sorted(k for k in b1_keys if M.events[k]["presence"] == grp
                            and M.state[1][k]["stage"] == "Prospecting")
        qs = [str(x) for x in rng.choice(quote_pool, size=n_quote, replace=False)]
        ps = [str(x) for x in rng.choice(prosp_pool, size=n_prosp, replace=False)]
        for i, k in enumerate(qs):
            st, ts = M.state[2][k], jan_ts(rng)
            old = (st["stage"], st["order_state"])
            if i < n_won:
                st.update(stage="Closed Won", close_dt=ts, close_date=ts.date(), sf_modified=ts,
                          order_state="sale", order_date=ts, order_write=ts, lead_stage_id=4)
            else:
                st.update(stage="Closed Lost", close_dt=ts, close_date=ts.date(), sf_modified=ts,
                          order_state="cancel", order_write=ts, lead_stage_id=3, lead_active=False)
            M.updates.append(dict(event=k, presence=grp, sf_from=old[0], sf_to=st["stage"],
                                  odoo_order_from=old[1], odoo_order_to=st["order_state"]))
        for k in ps:
            st, ts = M.state[2][k], jan_ts(rng)
            st.update(stage="Qualification", sf_modified=ts, lead_stage_id=2)
            M.updates.append(dict(event=k, presence=grp, sf_from="Prospecting", sf_to="Qualification",
                                  odoo_order_from=None, odoo_order_to=None))

    # ---- batch 2: customer attribute changes ------------------------------------------------
    M.changed_customers = {}
    used_email = {c["email"] for c in M.customers.values()}
    attrs = {"both": ["name", "country"], "sf": ["industry", "country", "name"],
             "odoo": ["email", "country", "name"]}
    for grp, n in CUST_CHANGES_B2.items():
        pool = sorted(k for k, c in M.customers.items() if c["presence"] == grp)
        for k in [str(x) for x in rng.choice(pool, size=n, replace=False)]:
            attr = str(rng.choice(attrs[grp]))
            s = M.cust_state[2][k]
            if attr == "name":
                s["name"] = rename_company(s["name"])
            elif attr == "country":
                s["country"] = str(rng.choice([c for c in COUNTRIES if c != s["country"]]))
            elif attr == "industry":
                s["industry"] = str(rng.choice([c for c in INDUSTRIES if c != s["industry"]]))
            else:
                new = f"billing@{slug(M.customers[k]['short'])}.com.my"
                s["email"] = new if new not in used_email else f"ar@{slug(M.customers[k]['short'])}.com.my"
                used_email.add(s["email"])
            s["modified"] = jan_ts(rng)
            M.changed_customers[k] = dict(group=grp, attribute=attr)

    assign_ids(M, rng)
    return M


def assign_ids(M, rng) -> None:
    sfid = SfIds(rng)
    M.sf = {"account": {}, "user": {}, "product": {}, "opp": {}, "line": {}}
    M.od = {"partner": {}, "user": {}, "product": {}, "lead": {}, "order": {}, "line": {}}
    for k in sorted(M.customers):
        if M.customers[k]["presence"] in ("both", "sf"):
            M.sf["account"][k] = sfid.new("account")
    for k in sorted(M.people):
        M.sf["user"][k] = sfid.new("user")
    for k in sorted(M.products):
        if M.products[k]["presence"] in ("both", "sf"):
            M.sf["product"][k] = sfid.new("product")
    evs = sorted(M.events.values(), key=lambda e: (e["created_dt"], e["key"]))
    for e in evs:
        if e["presence"] in ("both", "sf"):
            M.sf["opp"][e["key"]] = sfid.new("opp")
            for ln in M.lines[e["key"]]:
                M.sf["line"][(e["key"], ln["line_no"])] = sfid.new("line")
    # Odoo integer ids (offsets differ per table so FK mix-ups are detectable)
    n = 8
    for k in sorted(M.customers, key=lambda x: (M.customers[x]["created_dt"], x)):
        if M.customers[k]["presence"] in ("both", "odoo"):
            M.od["partner"][k], n = n, n + 1
    for i, k in enumerate(sorted(M.people)):
        M.od["user"][k] = 6 + i
    i = 1
    for k in sorted(M.products):
        if M.products[k]["presence"] in ("both", "odoo"):
            M.od["product"][k], i = i, i + 1
    lead_n = 1
    for e in evs:
        if e["presence"] in ("both", "odoo"):
            M.od["lead"][e["key"]], lead_n = lead_n, lead_n + 1
    order_n = line_n = 1
    for e in sorted((e for e in evs if e["presence"] in ("both", "odoo") and e["order_created_dt"]),
                    key=lambda e: (e["order_created_dt"], e["key"])):
        M.od["order"][e["key"]], order_n = order_n, order_n + 1
        for ln in M.lines[e["key"]]:
            M.od["line"][(e["key"], ln["line_no"])], line_n = line_n, line_n + 1
    M.sf_key = {"account": {v: k for k, v in M.sf["account"].items()},
                "product": {v: k for k, v in M.sf["product"].items()}}
    M.od_key = {"partner": {v: k for k, v in M.od["partner"].items()},
                "product": {v: k for k, v in M.od["product"].items()}}


# =============================================================================
# 3. Defect plan (documented, ~2%)
# =============================================================================
def plan_defects(rng, M) -> dict:
    def sample(keys, rate=DEFECT_RATE):
        keys = sorted(keys)
        k = max(1, int(round(rate * len(keys))))
        return [str(x) for x in rng.choice(keys, size=k, replace=False)]

    changed = set(M.changed_customers)
    sf_cust = [k for k, c in M.customers.items() if c["presence"] in ("both", "sf") and k not in changed]
    od_cust = [k for k, c in M.customers.items() if c["presence"] in ("both", "odoo") and k not in changed]
    sf_events = [k for k, e in M.events.items() if e["presence"] in ("both", "sf")]
    od_orders = [k for k, e in M.events.items() if e["presence"] in ("both", "odoo") and e["order_created_dt"]]
    sf_prod = [k for k, p in M.products.items() if p["presence"] in ("both", "sf")]
    od_prod = [k for k, p in M.products.items() if p["presence"] in ("both", "odoo")]
    D = {}
    D["sf_acct_industry_null"] = set(sample(sf_cust))
    D["sf_opp_amount_mismatch"] = {k: float(rng.choice([-1, 1]) * rng.uniform(0.03, 0.15)) for k in sample(sf_events)}
    D["sf_prod_family_null"] = set(sample(sf_prod))
    D["odoo_partner_email_null"] = set(sample(od_cust))
    D["odoo_order_header_mismatch"] = {k: float(rng.choice([-1, 1]) * rng.uniform(0.03, 0.10)) for k in sample(od_orders)}
    D["odoo_order_validity_null"] = set(sample(od_orders))
    D["odoo_prod_categ_null"] = set(sample(od_prod))
    vat = sample([k for k, c in M.customers.items() if c["presence"] in ("both", "odoo")], VAT_VARIANT_RATE)
    D["odoo_vat_missing"] = set(vat[: len(vat) // 2])
    D["odoo_vat_format"] = set(vat[len(vat) // 2:])
    return D


# =============================================================================
# 4. Projection: master -> Salesforce / Odoo tables (state as of a batch)
# =============================================================================
def _log(log, system, table, rid, mkey, col, issue, detail):
    if log is not None:
        log.append(dict(system=system, table=table, record_id=rid, master_key=mkey,
                        column=col, issue_type=issue, detail=detail))


def project_sf(M, b, D, log=None) -> dict:
    cs, st = M.cust_state[b], M.state[b]
    acc, usr, prd, opp, oli = [], [], [], [], []
    for ck in sorted(M.customers):
        c = M.customers[ck]
        if c["presence"] not in ("both", "sf"):
            continue
        s, sid = cs[ck], M.sf["account"][ck]
        ind = None if ck in D["sf_acct_industry_null"] else s["industry"]
        if ck in D["sf_acct_industry_null"]:
            _log(log, "salesforce", "account", sid, ck, "Industry", "NULL_OPTIONAL_FIELD", "Industry set to null")
        acc.append(dict(Id=sid, Name=s["name"], RegistrationNumber__c=c["reg_no"], Industry=ind,
                        BillingCountry=s["country"], CreatedDate=sf_ts(c["created_dt"]),
                        LastModifiedDate=sf_ts(s["modified"])))
    for pk, p in sorted(M.people.items()):
        usr.append(dict(Id=M.sf["user"][pk], FullName=p["name"], EmployeeCode__c=p["emp_code"],
                        Email=p["email"], Region__c=p["region"]))
    for pk in sorted(M.products):
        p = M.products[pk]
        if p["presence"] not in ("both", "sf"):
            continue
        fam = None if pk in D["sf_prod_family_null"] else p["family"]
        if pk in D["sf_prod_family_null"]:
            _log(log, "salesforce", "product2", M.sf["product"][pk], pk, "Family", "NULL_OPTIONAL_FIELD", "Family set to null")
        prd.append(dict(Id=M.sf["product"][pk], ProductCode=p["sku"], Name=p["name"], Family=fam,
                        UnitPrice=p["price"]))
    for ek in sorted(st):
        e = M.events[ek]
        if e["presence"] not in ("both", "sf"):
            continue
        s = st[ek]
        amount = e["net"]
        if ek in D["sf_opp_amount_mismatch"]:
            amount = r2(e["net"] * (1 + D["sf_opp_amount_mismatch"][ek]))
            _log(log, "salesforce", "opportunity", M.sf["opp"][ek], ek, "Amount", "AMOUNT_MISMATCH",
                 f"Amount {amount:.2f} vs sum of line items {e['net']:.2f}")
        opp.append(dict(Id=M.sf["opp"][ek], AccountId=M.sf["account"][e["customer_key"]],
                        OwnerId=M.sf["user"][e["owner_key"]], Name=e["sf_name"], StageName=s["stage"],
                        Probability=SF_PROB[s["stage"]], Amount=amount, CloseDate=dstr(s["close_date"]),
                        CreatedDate=sf_ts(e["created_dt"]), LastModifiedDate=sf_ts(s["sf_modified"])))
        for ln in M.lines[ek]:
            oli.append(dict(Id=M.sf["line"][(ek, ln["line_no"])], OpportunityId=M.sf["opp"][ek],
                            Product2Id=M.sf["product"][ln["product_key"]], Quantity=ln["qty"],
                            UnitPrice=ln["unit_net"], TotalPrice=ln["line_net"]))
    return {"account": pd.DataFrame(acc), "user": pd.DataFrame(usr), "product2": pd.DataFrame(prd),
            "opportunity": pd.DataFrame(opp), "opportunity_line_item": pd.DataFrame(oli)}


def odoo_lines(e, lines, M):
    """Line amounts under the order's pricing convention (tax-exclusive or tax-inclusive)."""
    out = []
    for ln in lines:
        rate, qty = ln["rate"], ln["qty"]
        if e["tax_included"]:
            unit = r2(ln["unit_net"] * (1 + rate))
            total = r2(qty * unit)
            sub = r2(total / (1 + rate))
            tax = r2(total - sub)
        else:
            unit, sub = ln["unit_net"], ln["line_net"]
            tax = r2(sub * rate)
            total = r2(sub + tax)
        out.append(dict(price_unit=unit, qty=qty, rate=rate, sub=sub, tax=tax, total=total))
    return out


def project_odoo(M, b, D, log=None) -> dict:
    cs, st = M.cust_state[b], M.state[b]
    par, usr, prd, lead, so, sol = [], [], [], [], [], []
    for ck in sorted(M.customers):
        c = M.customers[ck]
        if c["presence"] not in ("both", "odoo"):
            continue
        s, pid = cs[ck], M.od["partner"][ck]
        name = odoo_name(s["name"], c["name_variant"])
        if c["name_variant"]:
            _log(log, "odoo", "res_partner", pid, ck, "name", "NAME_VARIANT",
                 f"{c['name_variant']}: '{s['name']}' -> '{name}'")
        vat = c["reg_no"]
        if ck in D["odoo_vat_missing"]:
            vat = None
            _log(log, "odoo", "res_partner", pid, ck, "vat", "MISSING_VAT", "Registration number missing")
        elif ck in D["odoo_vat_format"]:
            vat = fmt_vat(c["reg_no"])
            _log(log, "odoo", "res_partner", pid, ck, "vat", "FORMAT_VARIANT", f"'{c['reg_no']}' -> '{vat}'")
        email = None if ck in D["odoo_partner_email_null"] else s["email"]
        if ck in D["odoo_partner_email_null"]:
            _log(log, "odoo", "res_partner", pid, ck, "email", "NULL_OPTIONAL_FIELD", "Email set to null")
        par.append(dict(id=pid, name=name, vat=vat, email=email, country_name=s["country"],
                        create_date=od_ts(c["created_dt"]), write_date=od_ts(s["modified"])))
    for pk, p in sorted(M.people.items()):
        usr.append(dict(id=M.od["user"][pk], login=p["email"], partner_name=p["name"],
                        employee_code=p["emp_code"], sales_team=p["team"]))
    for pk in sorted(M.products):
        p = M.products[pk]
        if p["presence"] not in ("both", "odoo"):
            continue
        cat = None if pk in D["odoo_prod_categ_null"] else f"All / Saleable / {p['family']}"
        if pk in D["odoo_prod_categ_null"]:
            _log(log, "odoo", "product_product", M.od["product"][pk], pk, "categ_name", "NULL_OPTIONAL_FIELD",
                 "Category set to null")
        prd.append(dict(id=M.od["product"][pk], default_code=p["sku"], name=p["name"], categ_name=cat,
                        list_price=p["price"]))
    stage_df = pd.DataFrame([dict(id=i, name=n, sequence=s, is_won=w) for i, n, s, w in ODOO_STAGES])
    for ek in sorted(st):
        e = M.events[ek]
        if e["presence"] not in ("both", "odoo"):
            continue
        s = st[ek]
        lead_id = M.od["lead"][ek]
        prob = ODOO_PROB[s["lead_stage_id"]] if s["lead_active"] else 0
        lead.append(dict(id=lead_id, name=e["od_name"], partner_id=M.od["partner"][e["customer_key"]],
                         user_id=M.od["user"][e["owner_key"]], stage_id=s["lead_stage_id"],
                         expected_revenue=e["net"], probability=prob, date_deadline=dstr(s["close_date"]),
                         active=bool(s["lead_active"]), type="opportunity",
                         create_date=od_ts(e["created_dt"]), write_date=od_ts(s["sf_modified"])))
        if not e["order_created_dt"]:
            continue
        calc = odoo_lines(e, M.lines[ek], M)
        for ln, c in zip(M.lines[ek], calc):
            sol.append(dict(id=M.od["line"][(ek, ln["line_no"])], order_id=M.od["order"][ek],
                            product_id=M.od["product"][ln["product_key"]], product_uom_qty=c["qty"],
                            price_unit=c["price_unit"], tax_rate=c["rate"], price_subtotal=c["sub"],
                            price_tax=c["tax"], price_total=c["total"]))
        untaxed = r2(sum(c["sub"] for c in calc))
        taxv = r2(sum(c["tax"] for c in calc))
        if ek in D["odoo_order_header_mismatch"]:
            f = D["odoo_order_header_mismatch"][ek]
            untaxed, taxv = r2(untaxed * (1 + f)), r2(taxv * (1 + f))
            _log(log, "odoo", "sale_order", M.od["order"][ek], ek, "amount_untaxed", "HEADER_MISMATCH",
                 f"Header untaxed {untaxed:.2f} vs sum of lines {r2(sum(c['sub'] for c in calc)):.2f}")
        validity = (e["order_created_dt"] + timedelta(days=30)).date()
        vstr = None if ek in D["odoo_order_validity_null"] else dstr(validity)
        if ek in D["odoo_order_validity_null"]:
            _log(log, "odoo", "sale_order", M.od["order"][ek], ek, "validity_date", "NULL_OPTIONAL_FIELD",
                 "validity_date set to null")
        so.append(dict(id=M.od["order"][ek], name=f"S{M.od['order'][ek]:05d}", state=s["order_state"],
                       partner_id=M.od["partner"][e["customer_key"]], user_id=M.od["user"][e["owner_key"]],
                       date_order=od_ts(s["order_date"]), validity_date=vstr, amount_untaxed=untaxed,
                       amount_tax=taxv, amount_total=r2(untaxed + taxv), tax_included_flag=bool(e["tax_included"]),
                       create_date=od_ts(e["order_created_dt"]), write_date=od_ts(s["order_write"]),
                       opportunity_id=lead_id))
    return {"res_partner": pd.DataFrame(par), "res_users": pd.DataFrame(usr),
            "product_product": pd.DataFrame(prd), "crm_stage": stage_df, "crm_lead": pd.DataFrame(lead),
            "sale_order": pd.DataFrame(so), "sale_order_line": pd.DataFrame(sol)}


# =============================================================================
# 5. Delta (batch 2) with duplicates
# =============================================================================
def _strrows(df):
    return {str(r[0]): tuple(map(str, r)) for r in df.fillna("").itertuples(index=False)}


def delta_tables(t1: dict, t2: dict, keys: dict, rng, dup_table: str):
    out, changed_ids = {}, {}
    for name, df2 in t2.items():
        k = keys[name]
        old = _strrows(t1[name][[k] + [c for c in t1[name].columns if c != k]])
        d2 = df2[[k] + [c for c in df2.columns if c != k]]
        mask = [(str(r[0]) not in old) or (old[str(r[0])] != tuple(map(str, r)))
                for r in d2.fillna("").itertuples(index=False)]
        out[name] = df2[mask].reset_index(drop=True)
        changed_ids[name] = set(out[name][k].astype(str))
    # exact duplicates: 5 re-sent batch-1 rows (unchanged) + 5 repeated batch-2 rows
    k, base = keys[dup_table], t1[dup_table]
    unchanged = base[~base[k].astype(str).isin(changed_ids[dup_table])]
    resent = unchanged.iloc[sorted(rng.choice(len(unchanged), size=5, replace=False))]
    repeated = out[dup_table].iloc[sorted(rng.choice(len(out[dup_table]), size=5, replace=False))]
    dups = pd.concat([resent, repeated])
    info = dict(table=dup_table, ids=[str(x) for x in dups[k]],
                resent_from_batch_1=[str(x) for x in resent[k]],
                repeated_within_batch_2=[str(x) for x in repeated[k]])
    out[dup_table] = pd.concat([out[dup_table], dups], ignore_index=True)
    return out, info


# =============================================================================
# 6. Metrics
# =============================================================================
def in_scope(presence, scope):
    return scope == "all" or presence in ("both", scope)


def top5(d: dict, n=5):
    return sorted(d.items(), key=lambda kv: (-round(kv[1], 2), kv[0]))[:n]


def master_metrics(M, b, scope) -> dict:
    ev = [(k, M.events[k], M.state[b][k]) for k in sorted(M.state[b]) if in_scope(M.events[k]["presence"], scope)]
    stage_counts = {s: 0 for s in SF_STAGES}
    won_net = won_tax = open_net = 0.0
    cust, prod, monthly = {}, {}, {m: 0.0 for m in (MONTHS_B1 if b == 1 else MONTHS_B2)}
    for k, e, s in ev:
        stage_counts[s["stage"]] += 1
        if s["stage"] == "Closed Won":
            won_net += e["net"]
            won_tax += e["tax"]
            cust[e["customer_key"]] = cust.get(e["customer_key"], 0.0) + e["net"]
            monthly[dstr(s["close_date"])[:7]] += e["net"]
            for ln in M.lines[k]:
                prod[ln["product_key"]] = prod.get(ln["product_key"], 0.0) + ln["line_net"]
        elif s["stage"] in SF_OPEN:
            open_net += e["net"]
    won, lost = stage_counts["Closed Won"], stage_counts["Closed Lost"]
    return dict(
        event_count=len(ev), events_by_stage=stage_counts,
        confirmed_sales_net=r2(won_net), confirmed_sales_gross=r2(won_net + won_tax),
        open_pipeline_net=r2(open_net), win_rate=round(won / (won + lost), 4) if won + lost else None,
        top5_customers=[dict(master_key=k, name=M.cust_state[b][k]["name"], confirmed_net=r2(v)) for k, v in top5(cust)],
        top5_products=[dict(master_key=k, sku=M.products[k]["sku"], confirmed_net=r2(v)) for k, v in top5(prod)],
        monthly_confirmed_net={m: r2(v) for m, v in monthly.items()})


def _num(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c])
    return df


def typed(tables: dict, spec: dict) -> dict:
    return {n: (_num(df, spec[n]) if n in spec else df) for n, df in tables.items()}


def sf_metrics(T, M, b) -> dict:
    T = typed(T, SF_NUMERIC)
    opp, oli, prod, acc = T["opportunity"], T["opportunity_line_item"], T["product2"], T["account"]
    won, lost = opp[opp.StageName == "Closed Won"], opp[opp.StageName == "Closed Lost"]
    openo = opp[opp.StageName.isin(SF_OPEN)]
    names = dict(zip(acc.Id, acc.Name))
    cust = {}
    for aid, amt in zip(won.AccountId, won.Amount):
        k = M.sf_key["account"][aid]
        cust[k] = cust.get(k, 0.0) + float(amt)
    wl = oli[oli.OpportunityId.isin(won.Id)]
    prod_sum = {}
    for pid, tot in zip(wl.Product2Id, wl.TotalPrice):
        k = M.sf_key["product"][pid]
        prod_sum[k] = prod_sum.get(k, 0.0) + float(tot)
    monthly = {m: 0.0 for m in (MONTHS_B1 if b == 1 else MONTHS_B2)}
    for cd, amt in zip(won.CloseDate, won.Amount):
        monthly[cd[:7]] += float(amt)
    return dict(
        record_counts={n: int(len(df)) for n, df in T.items()},
        event_count=int(len(opp)), events_by_stage={s: int((opp.StageName == s).sum()) for s in SF_STAGES},
        confirmed_sales_net=r2(won.Amount.sum()), confirmed_sales_gross=None,
        open_pipeline_net=r2(openo.Amount.sum()),
        win_rate=round(len(won) / (len(won) + len(lost)), 4) if len(won) + len(lost) else None,
        top5_customers=[dict(master_key=k, name=M.cust_state[b][k]["name"], confirmed_net=r2(v)) for k, v in top5(cust)],
        top5_products=[dict(master_key=k, sku=M.products[k]["sku"], confirmed_net=r2(v)) for k, v in top5(prod_sum)],
        monthly_confirmed_net={m: r2(v) for m, v in monthly.items()},
        note="Salesforce Amount is net of tax; gross revenue is not available in this export.")


def odoo_metrics(T, M, b) -> dict:
    T = typed(T, OD_NUMERIC)
    lead, so, sol = T["crm_lead"], T["sale_order"], T["sale_order_line"]
    conf = so[so.state.isin(["sale", "done"])]
    quot = so[so.state.isin(["draft", "sent"])]
    active = lead.active.astype(str).str.lower() == "true"
    won_l = lead[lead.stage_id == 4]
    lost_l = lead[~active]
    open_l = lead[active & (lead.stage_id != 4)]
    cust = {}
    for pid, amt in zip(conf.partner_id.astype(int), conf.amount_untaxed):
        k = M.od_key["partner"][pid]
        cust[k] = cust.get(k, 0.0) + float(amt)
    wl = sol[sol.order_id.isin(conf.id)]
    prod_sum = {}
    for pid, sub in zip(wl.product_id.astype(int), wl.price_subtotal):
        k = M.od_key["product"][pid]
        prod_sum[k] = prod_sum.get(k, 0.0) + float(sub)
    monthly = {m: 0.0 for m in (MONTHS_B1 if b == 1 else MONTHS_B2)}
    for do, amt in zip(conf.date_order, conf.amount_untaxed):
        monthly[do[:7]] += float(amt)
    stage_counts = {s: 0 for s in SF_STAGES}
    for _, r in lead.iterrows():
        a = str(r.active).lower() == "true"
        stage_counts["Closed Lost" if not a else {1: "Prospecting", 2: "Qualification",
                                                    3: "Proposal/Price Quote", 4: "Closed Won"}[int(r.stage_id)]] += 1
    return dict(
        record_counts={n: int(len(df)) for n, df in T.items()},
        event_count=int(len(lead)), events_by_stage=stage_counts,
        confirmed_sales_net=r2(conf.amount_untaxed.sum()), confirmed_sales_gross=r2(conf.amount_total.sum()),
        open_pipeline_net=r2(open_l.expected_revenue.sum()),
        open_quotation_value_net=r2(quot.amount_untaxed.sum()),
        win_rate=round(len(won_l) / (len(won_l) + len(lost_l)), 4) if len(won_l) + len(lost_l) else None,
        top5_customers=[dict(master_key=k, name=M.cust_state[b][k]["name"], confirmed_net=r2(v)) for k, v in top5(cust)],
        top5_products=[dict(master_key=k, sku=M.products[k]["sku"], confirmed_net=r2(v)) for k, v in top5(prod_sum)],
        monthly_confirmed_net={m: r2(v) for m, v in monthly.items()},
        note="Odoo amounts follow each order's pricing convention; net revenue can differ from master "
             "truth by cent-level rounding on tax-inclusive orders plus injected header mismatches.")


def variance(delivered: dict, expected: dict) -> dict:
    keys = ["event_count", "confirmed_sales_net", "open_pipeline_net", "win_rate"]
    v = {k: (None if delivered.get(k) is None or expected.get(k) is None else round(delivered[k] - expected[k], 4))
         for k in keys}
    v["monthly_confirmed_net"] = {m: r2(delivered["monthly_confirmed_net"][m] - expected["monthly_confirmed_net"][m])
                                  for m in expected["monthly_confirmed_net"]}
    return v


def overlap_stats(M, b) -> dict:
    ev = [M.events[k]["presence"] for k in M.state[b]]
    cnt = lambda items, p: sum(1 for x in items.values() if x["presence"] == p)
    return dict(customers=dict(both=cnt(M.customers, "both"), salesforce_only=cnt(M.customers, "sf"), odoo_only=cnt(M.customers, "odoo")),
                products=dict(both=cnt(M.products, "both"), salesforce_only=cnt(M.products, "sf"), odoo_only=cnt(M.products, "odoo")),
                salespersons=dict(both=len(M.people)),
                events=dict(both=ev.count("both"), salesforce_only=ev.count("sf"), odoo_only=ev.count("odoo")))


def build_ground_truth(M, tables, batch2_info) -> dict:
    gt = dict(metadata=dict(
        seed=SEED, faker_installed=HAVE_FAKER, as_of_batch_1=dstr(AS_OF_B1), as_of_batch_2=dstr(AS_OF_B2),
        currency="MYR",
        definitions=dict(
            confirmed_sales="Won events: Salesforce StageName='Closed Won'; Odoo sale_order.state in ('sale','done').",
            open_pipeline_net="Net value of events not yet won or lost (Salesforce open stages; Odoo active crm_lead not in Won stage).",
            win_rate="won / (won + lost)",
            monthly="Confirmed net revenue by close month (Salesforce CloseDate; Odoo date_order = confirmation date).",
            top5="Ranked by confirmed net revenue; ties broken by master key.",
            views="master_truth = all events deduplicated across systems; "
                  "expected_from_master_for_system = master truth restricted to events the system holds; "
                  "as_delivered = recomputed from that system's files; variance = as_delivered - expected."),
        batch_2_semantics="batch_2 files are deltas (new + changed rows) plus exact duplicate rows; "
                          "batch_2_cumulative figures apply batch_2 to batch_1 and de-duplicate by id.",
        batch_2_changes=dict(status_updates=M.updates, customer_changes=M.changed_customers,
                             duplicate_rows=batch2_info)))
    for b, label in ((1, "batch_1"), (2, "batch_2_cumulative")):
        sf = sf_metrics(tables[b]["sf"], M, b)
        od = odoo_metrics(tables[b]["od"], M, b)
        exp_sf, exp_od = master_metrics(M, b, "sf"), master_metrics(M, b, "odoo")
        gt[label] = dict(
            overlap=overlap_stats(M, b),
            master_truth=master_metrics(M, b, "all"),
            salesforce=dict(expected_from_master_for_system=exp_sf, as_delivered=sf, variance=variance(sf, exp_sf)),
            odoo=dict(expected_from_master_for_system=exp_od, as_delivered=od, variance=variance(od, exp_od)))
    return gt


# =============================================================================
# 7. Validation (assert-based)
# =============================================================================
def validate_master(M) -> None:
    assert len(M.customers) == N_CUSTOMERS and len(M.products) == N_PRODUCTS and len(M.people) == N_SALESPERSONS
    for items, split in ((M.customers, CUST_SPLIT), (M.products, PROD_SPLIT)):
        for p, n in split.items():
            assert sum(1 for x in items.values() if x["presence"] == p) == n, (p, n)
    assert len({c["reg_no"] for c in M.customers.values()}) == N_CUSTOMERS, "registration numbers must be unique"
    assert len({c["email"] for c in M.customers.values()}) == N_CUSTOMERS, "customer emails must be unique"
    assert len({p["sku"] for p in M.products.values()}) == N_PRODUCTS
    assert len({p["emp_code"] for p in M.people.values()}) == N_SALESPERSONS
    b1 = [e for e in M.events.values() if e["batch_created"] == 1]
    b2 = [e for e in M.events.values() if e["batch_created"] == 2]
    assert len(b1) == 800 and len(b2) == 65
    for evs, split in ((b1, EVENT_SPLIT_B1), (b2, EVENT_SPLIT_B2)):
        for p, n in split.items():
            assert sum(1 for e in evs if e["presence"] == p) == n
    for k, e in M.events.items():
        c, ok = M.customers[e["customer_key"]], {"both": ("both",), "sf": ("both", "sf"), "odoo": ("both", "odoo")}[e["presence"]]
        assert c["presence"] in ok, f"{k}: customer not present in all systems holding the event"
        assert e["owner_key"] in M.people
        for ln in M.lines[k]:
            assert M.products[ln["product_key"]]["presence"] in ok, f"{k}: product not present in all systems"
            assert abs(ln["line_net"] - round(ln["qty"] * ln["unit_net"], 2)) < 0.005
        assert abs(e["net"] - sum(l["line_net"] for l in M.lines[k])) < 0.005
        assert abs(e["gross"] - (e["net"] + e["tax"])) < 0.005
        assert len({l["product_key"] for l in M.lines[k]}) == len(M.lines[k])
    for b in (1, 2):
        as_of = AS_OF_B1 if b == 1 else AS_OF_B2
        for k, s in M.state[b].items():
            e = M.events[k]
            assert e["created_dt"] <= s["sf_modified"] <= as_of, f"{k}: modified date out of range (batch {b})"
            if s["stage"] in ("Closed Won", "Closed Lost"):
                assert s["close_dt"] and e["created_dt"] < s["close_dt"] <= as_of
            if e["order_created_dt"]:
                assert e["created_dt"] <= e["order_created_dt"] <= as_of
                assert s["order_write"] >= e["order_created_dt"], f"{k}: order write before create"
    assert len(M.updates) == sum(UPDATES_B2.values())
    assert len(M.changed_customers) == sum(CUST_CHANGES_B2.values())


def validate_tables(M, sf, od, b, D) -> None:
    for t, df in sf.items():
        assert df[SF_KEYS[t]].is_unique, f"SF {t}: duplicate ids"
    for t, df in od.items():
        assert df[OD_KEYS[t]].is_unique, f"Odoo {t}: duplicate ids"
    for kind, tbl in (("account", "account"), ("user", "user"), ("product", "product2"),
                      ("opp", "opportunity"), ("line", "opportunity_line_item")):
        for sid in sf[tbl].Id:
            assert len(sid) == 18 and sid[:3] == SF_PREFIX[kind] and sf_18(sid[:15]) == sid, f"bad SF id {sid}"
    # foreign keys
    F = lambda df, col, ref: set(df[col]) <= set(ref)
    assert F(sf["opportunity"], "AccountId", sf["account"].Id) and F(sf["opportunity"], "OwnerId", sf["user"].Id)
    assert F(sf["opportunity_line_item"], "OpportunityId", sf["opportunity"].Id)
    assert F(sf["opportunity_line_item"], "Product2Id", sf["product2"].Id)
    assert F(od["crm_lead"], "partner_id", od["res_partner"].id) and F(od["crm_lead"], "user_id", od["res_users"].id)
    assert F(od["crm_lead"], "stage_id", od["crm_stage"].id)
    assert F(od["sale_order"], "partner_id", od["res_partner"].id) and F(od["sale_order"], "user_id", od["res_users"].id)
    assert F(od["sale_order"], "opportunity_id", od["crm_lead"].id)
    assert F(od["sale_order_line"], "order_id", od["sale_order"].id) and F(od["sale_order_line"], "product_id", od["product_product"].id)
    # arithmetic: Salesforce
    li = sf["opportunity_line_item"]
    assert (abs(li.TotalPrice - (li.Quantity * li.UnitPrice).round(2)) < 0.005).all()
    sums = li.groupby("OpportunityId").TotalPrice.sum()
    flagged_sf = {M.sf["opp"][k] for k in D["sf_opp_amount_mismatch"] if k in M.state[b]}
    bad = {r.Id for r in sf["opportunity"].itertuples() if abs(r.Amount - sums.get(r.Id, 0.0)) > 0.005}
    assert bad == flagged_sf, "Salesforce Amount mismatches must equal the documented defects"
    assert all(SF_PROB[r.StageName] == r.Probability for r in sf["opportunity"].itertuples())
    # arithmetic: Odoo
    sl = od["sale_order_line"]
    assert (abs(sl.price_total - (sl.price_subtotal + sl.price_tax)) < 0.015).all()
    inc = od["sale_order"].set_index("id").tax_included_flag.to_dict()
    for r in sl.itertuples():
        if inc[r.order_id]:
            assert abs(r.price_total - r.product_uom_qty * r.price_unit) < 0.005
            assert abs(r.price_subtotal - round(r.price_total / (1 + r.tax_rate), 2)) < 0.005
        else:
            assert abs(r.price_subtotal - r.product_uom_qty * r.price_unit) < 0.005
            assert abs(r.price_tax - round(r.price_subtotal * r.tax_rate, 2)) < 0.005
    g = sl.groupby("order_id")[["price_subtotal", "price_tax", "price_total"]].sum()
    flagged_od = {M.od["order"][k] for k in D["odoo_order_header_mismatch"] if k in M.state[b]}
    bad = set()
    for r in od["sale_order"].itertuples():
        assert abs(r.amount_total - (r.amount_untaxed + r.amount_tax)) < 0.015
        if abs(r.amount_untaxed - g.loc[r.id, "price_subtotal"]) > 0.015 or abs(r.amount_total - g.loc[r.id, "price_total"]) > 0.03:
            bad.add(r.id)
    assert bad == flagged_od, "Odoo header mismatches must equal the documented defects"
    # cross-system consistency for shared events
    sfo = sf["opportunity"].set_index("Id")
    odl = od["crm_lead"].set_index("id")
    odo = od["sale_order"].set_index("id")
    allowed = {"Prospecting": (1, True, None), "Qualification": (2, True, None),
               "Proposal/Price Quote": (3, True, ("draft", "sent")), "Closed Won": (4, True, ("sale", "done")),
               "Closed Lost": (None, False, ("cancel", None))}
    for k in M.state[b]:
        e = M.events[k]
        stage_sf = sfo.loc[M.sf["opp"][k], "StageName"] if e["presence"] in ("both", "sf") else None
        if e["presence"] == "both":
            lead = odl.loc[M.od["lead"][k]]
            sid, active, ostates = allowed[stage_sf]
            assert bool(str(lead.active) == "True") == active, f"{k}: active flag"
            if sid:
                assert lead.stage_id == sid, f"{k}: crm stage {lead.stage_id} vs {stage_sf}"
            if k in M.od["order"]:
                state = odo.loc[M.od["order"][k], "state"]
                assert ostates and state in ostates, f"{k}: order {state} vs {stage_sf}"
            else:
                assert ostates is None or None in ostates, f"{k}: {stage_sf} should have an order"
            assert abs(sfo.loc[M.sf["opp"][k], "Amount"] - lead.expected_revenue) < 0.005 or k in D["sf_opp_amount_mismatch"]
    # dates and overlaps
    for t, cs in (("account", ("CreatedDate", "LastModifiedDate")), ("opportunity", ("CreatedDate", "LastModifiedDate"))):
        assert (sf[t][cs[0]] <= sf[t][cs[1]]).all()
    for t in ("res_partner", "crm_lead", "sale_order"):
        assert (od[t].create_date <= od[t].write_date).all()
    sf_c = {M.sf_key["account"][a] for a in sf["account"].Id}
    od_c = {M.od_key["partner"][p] for p in od["res_partner"].id}
    assert len(sf_c & od_c) == CUST_SPLIT["both"] and len(sf_c - od_c) == CUST_SPLIT["sf"] and len(od_c - sf_c) == CUST_SPLIT["odoo"]


# =============================================================================
# 8. Output, crosswalk, defect log, and read-back verification
# =============================================================================
def write_tables(tables: dict, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(path / f"{name}.csv", index=False, encoding="utf-8", float_format="%.2f")


def build_crosswalk(M) -> pd.DataFrame:
    rows = []
    for k, c in sorted(M.customers.items()):
        flags = ";".join(x for x in (f"name_variant={c['name_variant']}" if c["name_variant"] else "",
                                     "vat_missing" if k in M.defects["odoo_vat_missing"] else "",
                                     "vat_format_variant" if k in M.defects["odoo_vat_format"] else "") if x)
        rows.append(dict(entity_type="customer", master_key=k, salesforce_id=M.sf["account"].get(k),
                         odoo_id=M.od["partner"].get(k), odoo_secondary_id=None, presence=c["presence"],
                         business_key=c["reg_no"], flags=flags))
    for k, p in sorted(M.products.items()):
        rows.append(dict(entity_type="product", master_key=k, salesforce_id=M.sf["product"].get(k),
                         odoo_id=M.od["product"].get(k), odoo_secondary_id=None, presence=p["presence"],
                         business_key=p["sku"], flags=""))
    for k, p in sorted(M.people.items()):
        rows.append(dict(entity_type="salesperson", master_key=k, salesforce_id=M.sf["user"][k],
                         odoo_id=M.od["user"][k], odoo_secondary_id=None, presence="both",
                         business_key=p["emp_code"], flags=""))
    for k, e in sorted(M.events.items()):
        rows.append(dict(entity_type="event", master_key=k, salesforce_id=M.sf["opp"].get(k),
                         odoo_id=M.od["lead"].get(k), odoo_secondary_id=M.od["order"].get(k),
                         presence=e["presence"], business_key="", flags=f"created_batch={e['batch_created']}"))
    df = pd.DataFrame(rows)
    for col in ("odoo_id", "odoo_secondary_id"):
        df[col] = df[col].astype("Int64")  # keep Odoo ids as integers (blank where absent)
    return df


def read_dir(path: Path, keys: dict) -> dict:
    return {n: pd.read_csv(path / f"{n}.csv", dtype=str, keep_default_na=False) for n in keys}


def upsert(t1: dict, t2: dict, keys: dict) -> dict:
    out = {}
    for n, k in keys.items():
        out[n] = pd.concat([t1[n], t2[n]], ignore_index=True).drop_duplicates(subset=k, keep="last") \
                   .sort_values(k, key=lambda s: s.astype(str)).reset_index(drop=True)
    return out


def canon(tables: dict) -> dict:
    """String form of every table (floats at 2 dp, as written to CSV) for exact comparison."""
    out = {}
    for n, df in tables.items():
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        df = df.fillna("").astype(str)
        out[n] = df.sort_values(df.columns[0], key=lambda s: s.astype(str)).reset_index(drop=True)
    return out


def verify_written(out: Path, M, tables, gt) -> None:
    """Re-read every CSV, apply batch 2 to batch 1, and check state + metrics against ground truth."""
    for system, keys, metric_fn, key in (("salesforce", SF_KEYS, sf_metrics, "sf"), ("odoo", OD_KEYS, odoo_metrics, "od")):
        b1 = read_dir(out / system / "batch_1", keys)
        b2 = read_dir(out / system / "batch_2", keys)
        cum = upsert(b1, b2, keys)
        for b, got in ((1, b1), (2, cum)):
            want = canon(tables[b][key])
            for n in keys:
                assert canon(got)[n].equals(want[n]), f"{system} {n} batch {b}: files differ from state"
            m = metric_fn(got, M, b)
            exp = gt["batch_1" if b == 1 else "batch_2_cumulative"][system]["as_delivered"]
            assert json.loads(json.dumps(m)) == json.loads(json.dumps(exp)), f"{system} batch {b}: metrics differ"
    saved = json.loads((out / "ground_truth_metrics.json").read_text(encoding="utf-8"))
    assert saved["batch_1"]["master_truth"]["event_count"] == 800
    assert saved["batch_2_cumulative"]["master_truth"]["event_count"] == 865


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    out = Path(ap.parse_args().out)
    rng = np.random.default_rng(SEED)
    names = Names(rng)
    M = build_master(rng, names)
    validate_master(M)
    D = plan_defects(rng, M)
    M.defects = D

    log = []
    tables = {1: {"sf": project_sf(M, 1, D), "od": project_odoo(M, 1, D)},
              2: {"sf": project_sf(M, 2, D, log), "od": project_odoo(M, 2, D, log)}}
    for b in (1, 2):
        validate_tables(M, tables[b]["sf"], tables[b]["od"], b, D)

    sf_delta, sf_dup = delta_tables(tables[1]["sf"], tables[2]["sf"], SF_KEYS, rng, "opportunity")
    od_delta, od_dup = delta_tables(tables[1]["od"], tables[2]["od"], OD_KEYS, rng, "sale_order")
    gt = build_ground_truth(M, tables, dict(salesforce=sf_dup, odoo=od_dup))

    for name, t in (("salesforce", tables[1]["sf"]), ("odoo", tables[1]["od"])):
        write_tables(t, out / name / "batch_1")
    write_tables(sf_delta, out / "salesforce" / "batch_2")
    write_tables(od_delta, out / "odoo" / "batch_2")
    gt["batch_2_cumulative"]["salesforce"]["rows_in_batch_2_file"] = {n: int(len(d)) for n, d in sf_delta.items()}
    gt["batch_2_cumulative"]["odoo"]["rows_in_batch_2_file"] = {n: int(len(d)) for n, d in od_delta.items()}
    (out / "ground_truth_metrics.json").write_text(json.dumps(gt, indent=2, default=str), encoding="utf-8")
    build_crosswalk(M).to_csv(out / "ground_truth_entity_map.csv", index=False)
    pd.DataFrame(log).to_csv(out / "data_quality_injections.csv", index=False)
    verify_written(out, M, tables, gt)

    b1, b2 = gt["batch_1"], gt["batch_2_cumulative"]
    print(f"Faker installed: {HAVE_FAKER} | seed {SEED} | output: {out.resolve()}")
    print("All assertions passed (master, foreign keys, arithmetic, cross-system, CSV read-back).")
    for label, g in (("batch 1", b1), ("batch 2 cumulative", b2)):
        mt = g["master_truth"]
        print(f"[{label}] events={mt['event_count']} confirmed_net={mt['confirmed_sales_net']:,.2f} "
              f"gross={mt['confirmed_sales_gross']:,.2f} open_pipeline={mt['open_pipeline_net']:,.2f} "
              f"win_rate={mt['win_rate']}")
        for s in ("salesforce", "odoo"):
            v = g[s]["variance"]
            print(f"    {s:<10} events={g[s]['as_delivered']['event_count']} variance vs expected: "
                  f"net={v['confirmed_sales_net']} pipeline={v['open_pipeline_net']} win_rate={v['win_rate']}")


if __name__ == "__main__":
    sys.exit(main())