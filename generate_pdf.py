import os
from fpdf import FPDF
import re

class PDF(FPDF):
    def header(self):
        self.set_font("helvetica", "B", 10)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, "Pac-Man RL Agent v5 - Project Report", align="R")
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

def markdown_to_pdf(md_filepath, pdf_filepath):
    pdf = PDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_left_margin(15)
    pdf.set_right_margin(15)
    
    with open(md_filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    pdf.set_font("helvetica", size=11)
    
    for line in lines:
        line = line.strip()
        
        # Clean up markdown syntax for raw text
        line = re.sub(r'\*\*(.*?)\*\*', r'\1', line)  # Remove bold **
        line = re.sub(r'`(.*?)`', r'\1', line)      # Remove code `
        
        # Replace unicode characters that FPDF doesn't like with ASCII
        line = line.replace('—', '-')
        line = line.replace('🧠', '[Brain]')
        line = line.replace('🌍', '[Environment]')
        line = line.replace('📈', '[Curriculum]')
        line = line.replace('💻', '[Colab]')
        line = line.replace('🔁', '[Fine-tuning]')
        line = line.replace('🎛️', '[Hyperparameter]')
        line = line.replace('📊', '[Metrics]')
        line = line.replace('🏆', '[Benchmark]')
        
        # Convert to latin-1
        line = line.encode('latin-1', 'replace').decode('latin-1')

        if line.startswith("# "):
            pdf.ln(5)
            pdf.set_font("helvetica", "B", 18)
            pdf.set_text_color(0, 0, 0)
            pdf.multi_cell(0, 10, line[2:])
            pdf.set_font("helvetica", size=11)
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(4)
            pdf.set_font("helvetica", "B", 14)
            pdf.set_text_color(0, 50, 100)
            pdf.multi_cell(0, 10, line[3:])
            pdf.set_font("helvetica", size=11)
            pdf.set_text_color(0, 0, 0)
            pdf.ln(1)
        elif line.startswith("- "):
            pdf.set_font("helvetica", size=11)
            pdf.set_text_color(0, 0, 0)
            pdf.set_x(20)
            pdf.multi_cell(0, 7, chr(149) + " " + line[2:])
        elif line == "":
            pdf.ln(3)
        else:
            pdf.set_font("helvetica", size=11)
            pdf.set_text_color(0, 0, 0)
            pdf.multi_cell(0, 6, line)

    pdf.output(pdf_filepath)
    print(f"PDF generated successfully at {pdf_filepath}")

if __name__ == "__main__":
    md_file = "C:\\RL\\pacman-rl\\project_report.md"
    pdf_file = "C:\\RL\\pacman-rl\\pacman_rl_project_report.pdf"
    if os.path.exists(md_file):
        markdown_to_pdf(md_file, pdf_file)
    else:
        print(f"Error: Could not find {md_file}")
