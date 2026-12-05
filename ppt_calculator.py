"""
Deterministic Personal Property Tax Valuation & Depreciation Engine.

Provides realistic, transparent calculations for tangible personal property
across common asset classes and state/county assessment profiles.
"""

from datetime import datetime


DEPRECIATION_SCHEDULES = {
    "computers_it": {
        "label": "Computers & IT Equipment (4-Year Schedule)",
        "factors": {0: 0.85, 1: 0.85, 2: 0.60, 3: 0.35, 4: 0.20},
        "floor": 0.10,
    },
    "vehicles": {
        "label": "Motor Vehicles & Fleet (6-Year Schedule)",
        "factors": {0: 0.85, 1: 0.85, 2: 0.70, 3: 0.55, 4: 0.42, 5: 0.30},
        "floor": 0.20,
    },
    "machinery_equipment": {
        "label": "Machinery & Industrial Equipment (8-Year Schedule)",
        "factors": {0: 0.90, 1: 0.90, 2: 0.78, 3: 0.67, 4: 0.56, 5: 0.46, 6: 0.37, 7: 0.28},
        "floor": 0.20,
    },
    "office_furniture": {
        "label": "Office Furniture & Fixtures (10-Year Schedule)",
        "factors": {0: 0.92, 1: 0.92, 2: 0.84, 3: 0.76, 4: 0.68, 5: 0.60, 6: 0.52, 7: 0.44, 8: 0.36, 9: 0.28},
        "floor": 0.20,
    },
    "boats_aircraft": {
        "label": "Boats, Marine & Aircraft (10-Year Schedule)",
        "factors": {0: 0.90, 1: 0.90, 2: 0.82, 3: 0.74, 4: 0.66, 5: 0.58, 6: 0.50},
        "floor": 0.45,
    },
    "household_personal": {
        "label": "Household Goods & Personal Effects",
        "factors": {0: 0.50, 1: 0.50},
        "floor": 0.20,
    },
}

JURISDICTION_PROFILES = {
    "texas": {
        "label": "Texas (BPP 100% Assessment, ~$2.20 per $100 avg rate)",
        "assessment_ratio": 1.00,
        "tax_rate": 0.022,
        "de_minimis_exemption": 2500.0,
        "household_exempt": True,
        "lien_date": "January 1",
    },
    "virginia": {
        "label": "Virginia (Personal Property ~100% NADA/Cost, ~$3.50 per $100 avg vehicle/BPP)",
        "assessment_ratio": 1.00,
        "tax_rate": 0.035,
        "de_minimis_exemption": 0.0,
        "household_exempt": True,
        "lien_date": "January 1",
    },
    "florida": {
        "label": "Florida (TPP $25,000 Constitutional Exemption, ~$1.80 per $100)",
        "assessment_ratio": 1.00,
        "tax_rate": 0.018,
        "de_minimis_exemption": 25000.0,
        "household_exempt": True,
        "lien_date": "January 1",
    },
    "california": {
        "label": "California (Prop 13 ~1.10% Business Personal Property Rate)",
        "assessment_ratio": 1.00,
        "tax_rate": 0.011,
        "de_minimis_exemption": 0.0,
        "household_exempt": True,
        "lien_date": "January 1",
    },
    "north_carolina": {
        "label": "North Carolina (100% Market Value, ~$1.15 per $100 avg county+city)",
        "assessment_ratio": 1.00,
        "tax_rate": 0.0115,
        "de_minimis_exemption": 0.0,
        "household_exempt": True,
        "lien_date": "January 1",
    },
    "default": {
        "label": "Standard U.S. County Personal Property Schedule (2.0% effective rate)",
        "assessment_ratio": 1.00,
        "tax_rate": 0.020,
        "de_minimis_exemption": 1000.0,
        "household_exempt": True,
        "lien_date": "January 1",
    },
}


def match_jurisdiction(jurisdiction_text: str) -> dict:
    """Resolve free-text jurisdiction into a standardized profile."""
    text = (jurisdiction_text or "").lower()
    if any(k in text for k in ["texas", "tx", "austin", "dallas", "houston", "travis", "harris"]):
        return {"key": "texas", **JURISDICTION_PROFILES["texas"]}
    if any(k in text for k in ["virginia", "va", "fairfax", "arlington", "loudoun", "richmond"]):
        return {"key": "virginia", **JURISDICTION_PROFILES["virginia"]}
    if any(k in text for k in ["florida", "fl", "miami", "orlando", "tampa", "orange county"]):
        return {"key": "florida", **JURISDICTION_PROFILES["florida"]}
    if any(k in text for k in ["california", "ca", "los angeles", "san francisco", "santa clara"]):
        return {"key": "california", **JURISDICTION_PROFILES["california"]}
    if any(k in text for k in ["north carolina", "nc", "wake", "mecklenburg", "charlotte", "raleigh"]):
        return {"key": "north_carolina", **JURISDICTION_PROFILES["north_carolina"]}
    return {"key": "default", **JURISDICTION_PROFILES["default"]}


def calculate_personal_property_tax(
    asset_category: str,
    original_cost: float,
    acquisition_year: int,
    tax_year: int,
    jurisdiction_text: str,
    entity_type: str = "business",
    disposed_or_sold: bool = False,
    intent: str = "assessment",
) -> dict:
    """
    Compute depreciated value, exemption amount, taxable value, and estimated tax.
    """
    current_year = datetime.now().year
    effective_tax_year = tax_year if tax_year and tax_year >= 2000 else current_year
    effective_acq_year = acquisition_year if acquisition_year and acquisition_year >= 1980 else effective_tax_year - 1

    age_years = max(0, effective_tax_year - effective_acq_year)
    schedule = DEPRECIATION_SCHEDULES.get(asset_category, DEPRECIATION_SCHEDULES["machinery_equipment"])
    percent_good = schedule["factors"].get(age_years, schedule["floor"])

    jurisdiction = match_jurisdiction(jurisdiction_text)
    cost = max(0.0, float(original_cost or 0.0))

    if disposed_or_sold:
        depreciated_value = 0.0
        assessed_value = 0.0
    else:
        depreciated_value = round(cost * percent_good, 2)
        assessed_value = round(depreciated_value * jurisdiction["assessment_ratio"], 2)

    exemption_reason = "None"
    exempt_amount = 0.0

    if disposed_or_sold:
        exempt_amount = 0.0
        exemption_reason = "Asset disposed/sold prior to January 1 lien date (not taxable on roll)"
    elif asset_category == "household_personal" and jurisdiction["household_exempt"]:
        exempt_amount = assessed_value
        exemption_reason = "Household goods & personal effects statutory exemption"
    elif entity_type in ("nonprofit", "veteran_senior"):
        exempt_amount = assessed_value
        exemption_reason = (
            "501(c)(3) Charitable/Nonprofit exemption (subject to certification)"
            if entity_type == "nonprofit"
            else "Qualifying Veteran/Senior personal property relief"
        )
    elif entity_type == "agricultural":
        exempt_amount = assessed_value
        exemption_reason = "Qualifying agricultural/farm equipment exemption"
    elif jurisdiction["de_minimis_exemption"] > 0 and assessed_value > 0:
        if jurisdiction["key"] == "florida":
            exempt_amount = min(assessed_value, jurisdiction["de_minimis_exemption"])
            exemption_reason = f"Florida ${jurisdiction['de_minimis_exemption']:,.0f} TPP exemption applied"
        elif assessed_value <= jurisdiction["de_minimis_exemption"]:
            exempt_amount = assessed_value
            exemption_reason = f"Below ${jurisdiction['de_minimis_exemption']:,.0f} de minimis personal property threshold"

    taxable_value = max(0.0, round(assessed_value - exempt_amount, 2))
    estimated_tax = round(taxable_value * jurisdiction["tax_rate"], 2)

    # For appeals/disposal, estimate tax impact / potential savings
    full_cost_tax = round(cost * jurisdiction["assessment_ratio"] * jurisdiction["tax_rate"], 2)
    potential_savings = round(max(0.0, full_cost_tax - estimated_tax), 2) if intent == "appeal" else round(exempt_amount * jurisdiction["tax_rate"], 2)
    if disposed_or_sold and cost > 0:
        potential_savings = round(cost * percent_good * jurisdiction["tax_rate"], 2)

    return {
        "schedule_name": schedule["label"],
        "jurisdiction_label": jurisdiction["label"],
        "lien_date": jurisdiction["lien_date"],
        "tax_year": effective_tax_year,
        "acquisition_year": effective_acq_year,
        "asset_age_years": age_years,
        "original_cost": round(cost, 2),
        "percent_good": percent_good,
        "depreciated_value": depreciated_value,
        "assessed_value": assessed_value,
        "exempt_amount": round(exempt_amount, 2),
        "exemption_reason": exemption_reason,
        "taxable_value": taxable_value,
        "effective_tax_rate_pct": round(jurisdiction["tax_rate"] * 100, 3),
        "estimated_tax": estimated_tax,
        "potential_savings": potential_savings,
    }
