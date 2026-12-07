"""Generate a multi-page sample PDF handbook in examples/."""

from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def main() -> None:
    out_path = Path(__file__).resolve().parent / "sample_handbook.pdf"
    c = canvas.Canvas(str(out_path), pagesize=A4)

    pages = [
        [
            "Employee Onboarding Handbook - Page 1",
            "Welcome to Sahyadri Systems. Standard working hours are 9:30 AM to 6:00 PM IST.",
            "Remote work is allowed up to two days per week with manager approval.",
        ],
        [
            "Expenses and Travel Policy - Page 2",
            "Meals during business travel are reimbursed up to INR 1200 per day with receipts.",
            "Rail and flight bookings should be submitted at least 7 days before departure.",
        ],
        [
            "Security and Incident Response - Page 3",
            "All laptops must enable full-disk encryption and automatic screen lock after 5 minutes.",
            "Report suspected phishing emails immediately to security@example.com.",
        ],
    ]
    for lines in pages:
        c.setFont("Helvetica", 12)
        y = 770
        for line in lines:
            c.drawString(50, y, line)
            y -= 24
        c.showPage()
    c.save()
    print(f"Generated {out_path}")


if __name__ == "__main__":
    main()
