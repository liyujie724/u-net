from docx import Document

doc = Document('人工智能2201王东旭开题报告.docx')

print("=== 段落内容 ===")
for para in doc.paragraphs:
    if para.text.strip():
        print(para.text)

print("\n=== 表格内容 ===")
for table in doc.tables:
    for row in table.rows:
        row_text = []
        for cell in row.cells:
            if cell.text.strip():
                row_text.append(cell.text.strip())
        if row_text:
            print(' | '.join(row_text))
    print("-" * 50)
