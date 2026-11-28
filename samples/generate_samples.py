"""Generate the multi-format sample document sets (MD, TXT, CSV, PDF, DOCX) under samples/."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas


def write_pdf(path: Path, title: str, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=LETTER)
    y = 750
    c.setFont("Helvetica-Bold", 13)
    c.drawString(54, y, title)
    y -= 26
    c.setFont("Helvetica", 10)
    for line in lines:
        if y < 60:
            c.showPage()
            y = 750
            c.setFont("Helvetica", 10)
        c.drawString(54, y, line)
        y -= 16
    c.save()


def write_docx(path: Path, title: str, paragraphs: list[str], table_rows: list[list[str]] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading(title, level=1)
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    doc.save(str(path))


def build_hr_policy(root: Path) -> None:
    docs = root / "samples" / "hr_policy" / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    (docs / "shore_leave_policy.md").write_text(
        "\n".join(
            [
                "# OceanLine Maritime Services — Shore Staff Leave Policy (v2026.1)",
                "",
                "## 1. Annual Leave",
                "- Full-time permanent shore staff receive 24 days of paid annual leave per calendar year.",
                "- Up to 5 unused annual leave days may be carried forward into Q1 (until 31 March) of the next year.",
                "- Annual leave requests of 5 or more consecutive days require manager approval at least 14 days in advance.",
                "",
                "## 2. Sick and Compassionate Leave",
                "- Shore staff receive 12 paid sick leave days per calendar year.",
                "- A medical certificate from a licensed physician is mandatory for sick leave exceeding 2 consecutive days.",
                "- Bereavement leave grants 5 paid days for immediate family members (spouse, parent, child, sibling).",
                "",
                "## 3. Parental Leave",
                "- Primary caregiver maternity leave provides 26 weeks at 100% base salary after 6 months of tenure.",
                "- Paternity leave provides 14 calendar days of paid leave within 6 months of the child's birth or adoption.",
                "",
                "## 4. Probation and Notice Periods",
                "- Standard probation for new shore hires is 6 months from the start date.",
                "- During probation, either party may terminate employment with 14 days written notice.",
                "- After confirmation, the standard resignation notice period is 60 days for Grades S1-S4 and 90 days for Senior Managers (S5+).",
            ]
        ),
        encoding="utf-8",
    )

    (docs / "shore_travel_expenses.txt").write_text(
        "\n".join(
            [
                "OCEANLINE MARITIME SERVICES — SHORE STAFF TRAVEL & EXPENSE POLICY",
                "Effective Date: 1 January 2026",
                "",
                "1. Meals and Per Diem",
                "Domestic business travel meal reimbursement is capped at USD 45 per day with itemized receipts.",
                "International business travel per diem is USD 95 per day (USD 75 per day if breakfast and lunch are hosted).",
                "Alcoholic beverages and personal mini-bar charges are strictly non-reimbursable.",
                "",
                "2. Accommodation and Flights",
                "Hotel reimbursement is capped at USD 180 per night in Tier-1 port cities (Singapore, Rotterdam, London, Tokyo) and USD 130 per night elsewhere.",
                "Economy class airfare must be booked via the corporate travel desk at least 14 days prior to departure.",
                "Business class upgrades are permitted only for single flight sectors exceeding 8 hours with VP approval.",
                "",
                "3. Ground Transport and Claims",
                "Private vehicle mileage reimbursement is USD 0.62 per kilometer for approved business trips.",
                "All expense claims with scanned receipts must be submitted within 30 days of trip completion.",
                "Claims submitted later than 45 days require Finance Controller sign-off.",
            ]
        ),
        encoding="utf-8",
    )

    write_pdf(
        docs / "shore_remote_benefits.pdf",
        "OceanLine Shore Staff Hybrid Work & Benefits Guide",
        [
            "1. Hybrid Work Eligibility",
            "Confirmed shore staff who have completed their 6-month probation may work remotely up to 2 days per week.",
            "Core collaboration hours are 09:30 to 16:00 local office time on all working days.",
            "Tuesday and Thursday are designated anchor in-office collaboration days for all shore teams.",
            "",
            "2. Home-Office and Wellness Stipends",
            "Eligible hybrid employees receive a one-time home-office equipment stipend of USD 350 every 24 months.",
            "Annual preventive medical checkup reimbursement is capped at USD 250 per employee per year.",
            "Role-relevant training and certification budget is USD 1200 per calendar year with line manager approval.",
            "",
            "3. Payroll Currency",
            "All shore staff salaries are paid monthly by bank transfer in local fiat payroll currency on the 28th of each month.",
        ],
    )


def build_ship_spares(root: Path) -> None:
    docs = root / "samples" / "ship_spares" / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    (docs / "spares_catalogue.csv").write_text(
        "\n".join(
            [
                "part_id,part_name,engine_family,supplier_code,unit_price_usd,moq,lead_time_days,stock_status,port_warehouse",
                "NMP-101,Main Engine Fuel Injector Nozzle,MAN-6S50MC,SUP-NMP,420,2,5,In Stock,Rotterdam",
                "NMP-104,Turbocharger Rotor Bearing Kit,MAN-6S50MC,SUP-NMP,1280,1,7,In Stock,Rotterdam",
                "NMP-109,Cylinder Liner Honing Ring Set,MAN-7S60ME,SUP-NMP,640,2,10,Low Stock,Hamburg",
                "NMP-115,Exhaust Valve Spindle Nimonic,Wartsila-6L46,SUP-NMP,910,2,12,Backorder,Rotterdam",
                "NMP-122,High Pressure Fuel Pipe Assembly,MAN-6S50MC,SUP-NMP,275,4,4,In Stock,Singapore",
                "NMP-130,Jacket Water Thermostat Element,Wartsila-6L46,SUP-NMP,165,4,3,In Stock,Rotterdam",
                "PVS-201,Sea Water Cooling Pump Mechanical Seal,Grundfos-NK,SUP-PVS,185,2,3,In Stock,Singapore",
                "PVS-205,Ballast Butterfly Valve DN150 Actuator,MarineFlow-B15,SUP-PVS,760,1,5,In Stock,Singapore",
                "PVS-210,Bilge Oily Water Separator Coalescer Filter,OWS-Pro-50,SUP-PVS,240,3,2,In Stock,Rotterdam",
                "PVS-218,Air Starting Pilot Valve Rebuild Kit,Yanmar-6EY22,SUP-PVS,310,2,4,In Stock,Singapore",
                "PVS-224,Lubricating Oil Purifier Bowl Seal Ring,Alfa-MOPX207,SUP-PVS,95,5,2,In Stock,Rotterdam",
                "PVS-231,Boiler Safety Relief Valve Calibrated 18bar,Aalborg-OS,SUP-PVS,890,1,6,In Stock,Singapore",
            ]
        ),
        encoding="utf-8",
    )

    write_pdf(
        docs / "supplier_nordic_marine.pdf",
        "Supplier Commercial Terms: Nordic Marine Propulsion (SUP-NMP)",
        [
            "Supplier Code: SUP-NMP | Primary Hub: Rotterdam & Hamburg",
            "1. Volume Discount Tiers",
            "Orders of 10 to 24 identical units qualify for a 5% volume discount off catalogue unit_price_usd.",
            "Orders of 25 or more identical units qualify for a 10% volume discount off catalogue unit_price_usd.",
            "",
            "2. Freight, Hazmat, and Payment Terms",
            "Standard sea/road consolidation to Rotterdam port is included for orders above USD 1500.",
            "Urgent air-freight courier surcharge is USD 320 flat for parcels up to 25 kg.",
            "Hazmat dangerous-goods packing fee is USD 95 per shipment when sealants or solvents are included.",
            "Standard payment terms are Net 45 days from bill of lading or delivery note.",
            "",
            "3. Warranty",
            "OEM parts carry a warranty of 18 months from commissioning or 24 months from delivery, whichever occurs first.",
        ],
    )

    write_pdf(
        docs / "supplier_pacific_valves.pdf",
        "Supplier Commercial Terms: Pacific Valve & Seal Co. (SUP-PVS)",
        [
            "Supplier Code: SUP-PVS | Primary Hub: Singapore & Rotterdam",
            "1. Delivery SLA and Minimum Order",
            "Standard port delivery SLA is 3 business days within Singapore and Rotterdam anchorage zones.",
            "Minimum order value is USD 500; orders below USD 500 incur a USD 45 small-order handling fee.",
            "",
            "2. Class Certificates and Returns",
            "ABS or DNV class material inspection certificate fee is USD 140 per line item when requested.",
            "Unused sealed spares may be returned within 14 days of delivery subject to a 15% restocking fee.",
            "Standard payment terms are Net 30 days.",
        ],
    )

    write_docx(
        docs / "procurement_approval_matrix.docx",
        "Fleet Technical Procurement Approval Matrix",
        [
            "All spare-part purchase orders (POs) must reference a valid vessel IMO number and catalogue part_id.",
            "Orders exceeding USD 5000 require at least 3 competitive supplier quotes unless an OEM sole-source waiver is signed.",
            "Emergency drydock breakdown orders may bypass the 3-quote rule with written Fleet Manager sign-off within 24 hours.",
        ],
        table_rows=[
            ["Order Total (USD)", "Required Approver", "SLA Target"],
            ["Up to USD 2500", "Vessel Technical Superintendent", "1 business day"],
            ["USD 2501 to USD 15000", "Fleet Technical Manager", "2 business days"],
            ["Above USD 15000", "Technical Director & CFO", "3 business days"],
        ],
    )


def build_unseen_check(root: Path) -> None:
    docs = root / "samples" / "unseen_check" / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    (docs / "lab_safety_manual.md").write_text(
        "\n".join(
            [
                "# Marine Robotics & AUV Lab Safety Manual",
                "- Safety glasses and closed-toe shoes are mandatory inside the wet-bench bay at all times.",
                "- LiPo battery charging must take place inside a rated fireproof LiPo charging bag at max 1C rate.",
                "- Unattended LiPo charging overnight is strictly prohibited; batteries must be stored at 3.85V per cell.",
                "- Hyperbaric pressure tank tests are limited to 30 bar maximum with the steel interlock latch verified.",
                "- Any leak, electrical spark, or near-miss incident must be logged in the Safety Portal within 2 hours.",
                "- Solo work after 20:00 hours requires buddy check-in every 60 minutes.",
            ]
        ),
        encoding="utf-8",
    )

    (docs / "equipment_inventory.csv").write_text(
        "\n".join(
            [
                "asset_id,item_name,daily_rate_usd,max_booking_days,deposit_usd,requires_cert",
                "AUV-01,BlueROV2 Heavy Underwater Vehicle,120,7,500,Yes",
                "AUV-02,Autonomous Surface Craft Mini-USV,95,5,400,Yes",
                "SEN-10,Doppler Velocity Log DVL-A50,75,10,300,No",
                "SEN-14,Multibeam Imaging Sonar M750d,140,5,600,Yes",
                "TNK-01,Hyperbaric Pressure Test Tank 30bar,85,3,250,Yes",
                "BAT-22,LiPo 4S 18Ah Subsea Battery Pack,25,7,100,No",
            ]
        ),
        encoding="utf-8",
    )

    (docs / "booking_sop.txt").write_text(
        "\n".join(
            [
                "MARINE ROBOTICS LAB — EQUIPMENT BOOKING SOP",
                "1. Internal enrolled students receive a 50% academic discount off daily_rate_usd for capstone projects.",
                "2. External industry researchers pay 100% of daily_rate_usd plus the refundable deposit_usd.",
                "3. Equipment bookings must be submitted at least 48 hours before the scheduled pickup window.",
                "4. Cancellations made within 24 hours of pickup incur a 50% cancellation fee on the first day's rate.",
                "5. All wet equipment must be freshwater-rinsed and returned to Bay-2 lockup before 18:00 on the final day.",
            ]
        ),
        encoding="utf-8",
    )


def build_single_pdf_check(root: Path) -> None:
    docs = root / "samples" / "single_pdf_check" / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    write_pdf(
        docs / "library_circulation_policy.pdf",
        "Metro Public Library — Borrowing, Fines & Study Room Policy (2026)",
        [
            "1. Physical Book Borrowing Limits",
            "Adult cardholders may borrow up to 12 physical books simultaneously for a 21-day loan period.",
            "Youth cardholders (ages 6 to 17) may borrow up to 6 physical books for a 14-day loan period.",
            "Books without pending holds may be renewed online up to 2 times for an extra 14 days each.",
            "",
            "2. Overdue Fines and Lost Items",
            "Standard overdue fine is USD 0.25 per day per late book, capped at USD 10.00 per item.",
            "Items overdue by more than 45 days are marked Lost and billed at replacement cost plus a USD 15 processing fee.",
            "Borrowing privileges are suspended automatically whenever unpaid fines reach USD 25.00 or more.",
            "",
            "3. Study Rooms and Digital E-Book Holds",
            "Registered patrons may reserve quiet study rooms for up to 2 hours per day, 7 days in advance.",
            "Digital e-book patrons may place up to 5 active holds and borrow up to 8 e-books concurrently for 14 days.",
            "E-books expire automatically at the end of the 14-day loan period with zero overdue fines.",
        ],
    )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    build_hr_policy(project_root)
    build_ship_spares(project_root)
    build_unseen_check(project_root)
    build_single_pdf_check(project_root)
    print("Generated all sample documents successfully.")
