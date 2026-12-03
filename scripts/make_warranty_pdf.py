"""Generate docs_corpus/warranty-policy.pdf so the corpus includes a PDF source.

The text below is the source of truth; the PDF is committed so ingestion can be
tested on a real PDF without this script.
"""

from pathlib import Path

from fpdf import FPDF

SECTIONS = [
    ("Warranty Policy", ""),
    (
        "Coverage",
        "All products come with a 1-year limited warranty from the date of delivery. "
        "Kitchen appliances, including espresso machines, blenders and kettles, are covered "
        "for 2 years. The warranty covers defects in materials and workmanship under normal use.",
    ),
    (
        "What is not covered",
        "The warranty does not cover accidental damage, water damage to non-waterproof items, "
        "normal wear such as scratches or faded colours, batteries after 6 months, or damage "
        "caused by repairs made by anyone other than an authorised service centre.",
    ),
    (
        "Making a claim",
        "Start a warranty claim from the Orders page by selecting Report a problem and choosing "
        "Warranty. Describe the fault and attach a photo or short video. Claims are reviewed "
        "within 5 business days. If the claim is approved we repair the item, replace it, or "
        "refund the purchase price if neither repair nor replacement is possible.",
    ),
    (
        "Proof of purchase",
        "Your order number is your proof of purchase. Items bought as gifts can be claimed by "
        "the recipient using the gift receipt.",
    ),
]


def main() -> None:
    pdf = FPDF()
    pdf.add_page()
    for title, body in SECTIONS:
        pdf.set_font("Helvetica", "B", 16 if not body else 13)
        pdf.multi_cell(0, 9, title, new_x="LMARGIN", new_y="NEXT")
        if body:
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
    out = Path(__file__).resolve().parent.parent / "docs_corpus" / "warranty-policy.pdf"
    pdf.output(str(out))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
