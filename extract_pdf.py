import pdfplumber

pdf_path = r"Text-to-PDF-BZx.pdf"

def extract_text_from_pdf(pdf_path):
    extracted_text = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                extracted_text += text + "\n"

    return extracted_text


if __name__ == "__main__":
    text = extract_text_from_pdf(pdf_path)

    with open("output.txt", "w", encoding="utf-8") as f:
        f.write(text)

    print("✅ Text successfully extracted and saved to output.txt")