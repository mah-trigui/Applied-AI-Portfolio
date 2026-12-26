# Applied AI Portfolio | rag_assistant | world (synthetic TelcoNova data)

SEGMENTS = {
    "SME": dict(label="SME", base_logo=1.8, accounts=4200, arpa=310),
    "LARGE": dict(label="Large Enterprise", base_logo=0.7, accounts=380, arpa=9800),
    "PUBLIC": dict(label="Public Sector", base_logo=0.4, accounts=150, arpa=14500),
    "CARRIER": dict(label="Wholesale Carrier", base_logo=0.9, accounts=45, arpa=52000),
}

METRICS = {
    "logo_churn_pct": "logo churn rate (%)",
    "revenue_churn_pct": "revenue churn rate (%)",
    "mttr_hours": "mean time to repair, MTTR (hours)",
}

CHURN_REASONS = ["Price", "SLA breaches", "Competitor offer", "Contract end", "Service quality", "Merger or acquisition"]

# Each item: one document. qa = list of (question, [keywords that must appear in a correct answer]).
FACT_DOCS = [
    dict(id="KPI-HEALTH-SCORE", type="kpi_glossary", title="KPI: Account Health Score", date="2024-01-01",
         text="The account health score is a number from 0 to 100 computed monthly for every business account. "
              "It combines service usage trend, open incidents, SLA breaches and payment delays.\n\n"
              "## Thresholds\nAn account with a health score below 40 is flagged 'at risk' and is added to the retention watchlist. "
              "An account above 70 is considered healthy.",
         qa=[("Below what health score is a business account flagged as at risk?", ["40"])]),
    dict(id="KPI-NRR", type="kpi_glossary", title="KPI: Net Revenue Retention (NRR)", date="2024-01-01",
         text="Net revenue retention is computed as (starting MRR + expansion - contraction - churned MRR) / starting MRR.\n\n"
              "## Target\nThe company target for NRR is 102 percent on a rolling twelve-month basis.",
         qa=[("What is the company target for net revenue retention?", ["102"])]),
    dict(id="KPI-SLA-AVAIL", type="kpi_glossary", title="KPI: Service Availability", date="2024-01-01",
         text="Service availability is the share of minutes in a month during which a service is operational.\n\n"
              "## Targets\nThe contractual availability target for the Fiber Leased Line product is 99.95 percent. "
              "The target for SD-WAN is 99.9 percent.",
         qa=[("What is the contractual availability target for the Fiber Leased Line product?", ["99.95"]),
             ("What is the availability target for SD-WAN?", ["99.9"])]),
    dict(id="KPI-MTTR", type="kpi_glossary", title="KPI: Mean Time To Repair (MTTR)", date="2024-01-01",
         text="MTTR is the average time between the opening of a priority-1 incident and its resolution.\n\n"
              "## Target\nThe MTTR target for priority-1 incidents is 4 hours.",
         qa=[("What is the MTTR target for priority-1 incidents?", ["4 hours"])]),
    dict(id="KPI-RENEWAL", type="kpi_glossary", title="KPI: Renewal Rate and Renewal Window", date="2024-01-01",
         text="The renewal rate is the share of contracts reaching their end date that are renewed.\n\n"
              "## Renewal window\nThe renewal window opens 120 days before the contract end date. "
              "Account managers must make the first renewal contact inside this window.",
         qa=[("How many days before the contract end date does the renewal window open?", ["120 days"])]),
    dict(id="POL-DISCOUNT", type="policy", title="Policy: Discount Approval Authority", date="2024-02-01",
         text="Retention discounts require approval according to their size.\n\n"
              "## Approval levels\nAn account manager can approve a discount of up to 8% alone. "
              "A discount between 8% and 15% must be approved by the sales director. "
              "Any discount above 15% requires approval from the CFO.",
         qa=[("What is the maximum discount an account manager can approve alone?", ["8%"]),
             ("Who must approve a 12% retention discount?", ["sales director"])]),
    dict(id="POL-SLA-CREDIT", type="policy", title="Policy: SLA Credits", date="2024-02-01",
         text="When monthly availability falls below the contractual target, the customer receives a service credit.\n\n"
              "## Credit rule\nThe credit is 5% of the monthly fee for each 0.1 percentage point below target. "
              "The credit is capped at 30% of the monthly fee.",
         qa=[("What is the maximum SLA credit as a share of the monthly fee?", ["30%"])]),
    dict(id="POL-CONTACT", type="policy", title="Policy: Retention Contact Frequency", date="2024-03-01",
         text="To avoid customer fatigue, contact frequency is capped.\n\n"
              "## Cap\nAn account can receive at most 2 retention contacts per quarter, all channels combined.",
         qa=[("How many retention contacts can an account receive per quarter at most?", ["2 retention contacts"])]),
    dict(id="POL-PRIVACY", type="policy", title="Policy: Data Privacy and Retention", date="2024-03-01",
         text="Call detail records of business accounts are personal data under the privacy policy.\n\n"
              "## Retention period\nCall detail records are retained for 12 months and then anonymized.",
         qa=[("For how long are call detail records of business accounts retained?", ["12 months"])]),
    dict(id="POL-NOTICE", type="policy", title="Policy: Termination Notice Periods", date="2024-03-01",
         text="Customers must give notice before terminating a contract.\n\n"
              "## Notice periods\nSME accounts must give 90 days notice. Large Enterprise accounts must give 180 days notice.",
         qa=[("What termination notice period applies to SME accounts?", ["90 days"]),
             ("What termination notice period applies to Large Enterprise accounts?", ["180 days"])]),
    dict(id="SEG-SME", type="segment_playbook", title="Segment Playbook: SME", date="2024-01-15",
         text="SME accounts are small and medium companies buying bundles of connectivity and cloud PBX.\n\n"
              "## Contract profile\nThe typical contract length is 24 months. The main churn reason is price sensitivity. "
              "SME accounts are served by the digital sales team with limited dedicated account management.",
         qa=[("What is the typical contract length for SME accounts?", ["24 months"])]),
    dict(id="SEG-LARGE", type="segment_playbook", title="Segment Playbook: Large Enterprise", date="2024-01-15",
         text="Large Enterprise accounts have multi-site networks and custom SLAs.\n\n"
              "## Contract profile\nThe typical contract length is 36 months. The main churn reason is SLA breaches. "
              "Each account has a named account manager and a quarterly business review.",
         qa=[("What is the typical contract length for Large Enterprise accounts?", ["36 months"])]),
    dict(id="SEG-PUBLIC", type="segment_playbook", title="Segment Playbook: Public Sector", date="2024-01-15",
         text="Public Sector accounts buy through public tenders.\n\n"
              "## Contract profile\nContracts last 48 months and are renewed through a tender process. "
              "Churn is driven by tender outcomes, not by price changes during the contract.",
         qa=[("How long are Public Sector contracts?", ["48 months"])]),
    dict(id="SEG-CARRIER", type="segment_playbook", title="Segment Playbook: Wholesale Carrier", date="2024-01-15",
         text="Wholesale Carrier accounts are other operators buying voice termination and capacity.\n\n"
              "## Contract profile\nContracts last 12 months and renew on a rolling basis. "
              "Churn is driven by per-minute price and route quality.",
         qa=[("What is the contract length for Wholesale Carrier accounts?", ["12 months"])]),
    dict(id="PRD-SDWAN", type="product", title="Product Sheet: SD-WAN", date="2024-01-20",
         text="SD-WAN connects multiple company sites over a managed overlay network.\n\n"
              "## Delivery\nThe standard lead time for SD-WAN installation is 21 days.",
         qa=[("What is the standard installation lead time for SD-WAN?", ["21 days"])]),
    dict(id="PRD-FIBER", type="product", title="Product Sheet: Fiber Leased Line", date="2024-01-20",
         text="The Fiber Leased Line is a dedicated symmetric fiber connection.\n\n"
              "## Delivery\nThe standard lead time for a Fiber Leased Line is 45 days.",
         qa=[("What is the standard lead time for a Fiber Leased Line?", ["45 days"])]),
    dict(id="PRD-IOT", type="product", title="Product Sheet: IoT Connectivity", date="2024-01-20",
         text="IoT Connectivity provides managed SIM cards for connected devices.\n\n"
              "## Commercial terms\nThe minimum order is 500 SIM cards.",
         qa=[("What is the minimum order for IoT Connectivity?", ["500 SIM"])]),
    dict(id="PRD-PBX", type="product", title="Product Sheet: Cloud PBX", date="2024-01-20",
         text="Cloud PBX is a hosted business telephony service.\n\n"
              "## Commercial terms\nEach Cloud PBX subscription includes 10 seats. Additional seats are billed monthly.",
         qa=[("How many seats are included in a Cloud PBX subscription?", ["10 seats"])]),
]

UNANSWERABLE = [
    "What was the logo churn rate of TelcoNova's Moroccan subsidiary in 2025?",
    "What will the SME logo churn rate be in March 2026?",
    "What is the monthly price of the competitor's SD-WAN offer?",
    "How many employees work in the retention team?",
    "What is the consumer prepaid churn rate in December 2025?",
    "What is the 5G coverage percentage in rural areas?",
    "Who is the CEO of TelcoNova Business?",
]
