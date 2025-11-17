# 🤖 AI-Powered Veterans Disability Claim Verifier

**Powered by Groq Llama 3.3 70B Versatile**

## 🚀 Quick Start

### Prerequisites
```bash
# (Recommended) Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
# For OCR support: pip install pytesseract Pillow pdf2image
```

### API Configuration

1. Copy the example environment file:

   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your Groq API key:

   ```bash
   GROQ_API_KEY=your_actual_groq_api_key_here
   ```

   Get your API key from: <https://console.groq.com/keys>

### Usage
```bash
# Start the Streamlit UI
streamlit run claim_verification_ui.py
```

## 📁 Files

### Core Components
- **`claim_verification_ui.py`** - Streamlit UI for uploading and analyzing claim document ZIPs
- **`simple_ai_agent.py`** - AI-only agent for document classification, quality assessment, and expert analysis (Groq Llama 3)
- **`requirements.txt`** - Python dependencies

### Test Scenarios & Demo Files
- **`scenario1_missing_docs.zip`** - Missing mandatory documents
- **`scenario2_basic_quality.zip`** - Complete but basic quality
- **`scenario3_perfect.zip`** - Perfect quality with nexus letter
- **`complete_veteran_claim_package.zip`** - Example full claim
- **`test_file.txt`**, **`test_ocr_image.png`**, **`test_va_form.pdf`** - Sample files for upload/testing

## 🎯 Features
- **OCR Document Processing** - Reads PDFs, images, and scanned documents
- **Smart Content-Based Classification** - AI identifies document types from content (not just filenames)
- **Advanced Quality Assessment** - AI evaluates completeness and quality
- **Expert Analysis** - Simulates 20+ years VA experience
- **Professional Reports** - Detailed analysis with AI insights
- **Decision Making** - APPROVED/REJECTED/NEEDS_REVIEW with confidence
- **Flexible File Naming** - Works with any filename (DD214.pdf, medical_exam.pdf, etc.)

## How It Works

### `claim_verification_ui.py`
- Provides a modern Streamlit web interface for uploading ZIP files of claim documents.
- Displays document analysis, expert recommendations, and allows saving reports.
- Uses `AIOnlyVeteransClaimAgent` for all backend logic (no AWS, no fallback, pure Groq AI).

### `simple_ai_agent.py`
- Implements `AIOnlyVeteransClaimAgent` class.
- Handles:
  - Document classification (type detection)
  - Quality assessment (completeness, clarity, credibility, etc.)
  - Expert packet analysis (missing docs, strengths, gaps, recommendations)
  - Generates detailed, professional reports
- Uses Groq Llama 3.3 70B via OpenAI API for all AI tasks.
- Supports OCR for PDFs/images if dependencies are installed.

## Example Output
```
🎯 AI-POWERED VETERANS CLAIM VERIFICATION
Veteran ID: V123456789
Completeness Score: 33%
OCR Processing: Enabled

📋 DETAILED DOCUMENT ANALYSIS (1):
✅ VA_Form_21-526EZ.txt (va_form_21_526ez) - Quality: 90% [TXT]
🎯 Expert: Complete VA form with veteran identification

🚨 MISSING MANDATORY DOCUMENTS:
❌ Medical Record
❌ Service Record
```