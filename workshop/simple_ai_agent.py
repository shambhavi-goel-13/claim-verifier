#!/usr/bin/env python3
"""
AI-Only Veterans Claim Agent - Pure AI Analysis
Uses ONLY Groq AI via OpenAI API - No Fallbacks
Fails if AI is unavailable
"""

from openai import OpenAI
import json
import zipfile
import os
import tempfile
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Enhanced file processing imports
try:
    import pytesseract
    from PIL import Image, ImageEnhance, ImageFilter
    from pdf2image import convert_from_path
    import PyPDF2
    OCR_AVAILABLE = True
    PDF_TEXT_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    PDF_TEXT_AVAILABLE = False
    print("⚠️ OCR capabilities not available. Install pytesseract, Pillow, and pdf2image for full functionality.")

class DocumentType(Enum):
    MEDICAL_RECORD = "medical_record"
    SERVICE_RECORD = "service_record"
    DISABILITY_RATING = "disability_rating"
    NEXUS_LETTER = "nexus_letter"
    BUDDY_STATEMENT = "buddy_statement"
    VA_FORM_21_526EZ = "va_form_21_526ez"
    UNKNOWN = "unknown"

@dataclass
class Document:
    filename: str
    doc_type: DocumentType
    quality_score: float
    is_complete: bool
    missing_elements: List[str]
    ai_analysis: str = ""

@dataclass
class ClaimPacket:
    veteran_id: str
    documents: List[Document]
    claim_type: str
    submission_date: str

class AIOnlyVeteransClaimAgent:
    """AI-Only Veterans Claim Agent - No fallbacks, pure AI analysis"""
    def __init__(self, api_key: str = None):
        # Load API key from environment variable if not provided
        if api_key is None:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY not found. Please set it in .env file or pass it as argument.\n"
                    "Get your API key from: https://console.groq.com/keys"
                )
        
        self.client = OpenAI(
            api_key=api_key,  
            base_url="https://api.groq.com/openai/v1"
        )
        self.model_id = "llama-3.3-70b-versatile"  # Groq's powerful model
        
        self.expert_requirements = {
            "disability_compensation": {
                "mandatory": [
                    DocumentType.VA_FORM_21_526EZ,
                    DocumentType.MEDICAL_RECORD,
                    DocumentType.SERVICE_RECORD
                ],
                "recommended": [
                    DocumentType.NEXUS_LETTER,
                    DocumentType.BUDDY_STATEMENT
                ]
            }
        }

    def _call_groq_ai(self, prompt: str, max_tokens: int = 1000) -> str:
        """Call Groq AI via OpenAI API - AI ONLY MODE"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=0.1  # Lower temperature for more consistent analysis
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"❌ Groq AI Error: {e}")
            print("🚫 AI-ONLY MODE: Cannot proceed without AI")
            raise Exception(f"AI service unavailable: {e}")

    def classify_document_ai(self, filename: str, content: str) -> DocumentType:
        """AI-powered document classification - CONTENT-FIRST ANALYSIS"""
        
        # Extended content preview for better analysis
        content_preview = content[:2000] if len(content) > 2000 else content
        
        prompt = f"""You are a senior Veterans Affairs claims specialist with 15+ years of experience. Analyze this document PRIMARILY based on its CONTENT, not the filename.

DOCUMENT CONTENT (Primary Analysis Source):
{content_preview}

Filename (Secondary Reference Only): {filename}

CLASSIFICATION GUIDELINES - Identify by CONTENT PATTERNS:

1. va_form_21_526ez - VA Disability Compensation Form:
   Key Content Indicators: "VA Form 21-526EZ", "Application for Disability Compensation", "Department of Veterans Affairs", 
   veteran personal info sections, condition descriptions, service connection claims, signature blocks for veteran

2. medical_record - Medical Documentation:
   Key Content Indicators: patient identification, medical record numbers, diagnoses (ICD codes), treatment notes, 
   vital signs, lab results, physician signatures, medical terminology (diagnosis, prognosis, symptoms), 
   dates of examination/treatment, provider credentials (MD, DO, NP)

3. service_record - Military Service Documentation:
   Key Content Indicators: "DD Form 214", "Certificate of Release or Discharge", dates of service, 
   military branch, rank/grade, MOS (Military Occupational Specialty), service dates (entry/separation), 
   character of service/discharge, awards and decorations, service number or SSN

4. nexus_letter - Medical Nexus Opinion:
   Key Content Indicators: physician opinion linking condition to military service, phrases like "more likely than not", 
   "as likely as not", "service-connected", "causally related to military service", medical rationale for connection,
   review of service records and medical history, provider credentials and specialty

5. buddy_statement - Witness Statement:
   Key Content Indicators: first-person narrative, witness relationship to veteran, specific incident descriptions,
   observations of veteran's symptoms/limitations, timeline of events, phrases like "I witnessed", "I observed",
   personal testimony format, contact information of witness

6. disability_rating - VA Rating Decision:
   Key Content Indicators: percentage ratings (e.g., "30%", "50%", "100%"), diagnostic codes (e.g., "5010", "8520"),
   "Rating Decision", "Board of Veterans Appeals", effective dates, schedular ratings, combined rating calculations

7. unknown - Cannot determine from content

CRITICAL ANALYSIS INSTRUCTIONS:
1. READ THE CONTENT CAREFULLY - Look for specific terminology, phrases, and document structure
2. PRIORITIZE CONTENT OVER FILENAME - The filename may be generic or incorrect
3. Look for form numbers, headers, and official document identifiers in the text
4. Identify professional language patterns (medical, legal, military)
5. Check for signatures, dates, and official formatting cues in the content
6. If content contains "DD214" or "DD Form 214" → service_record (regardless of filename)
7. If content discusses medical opinions linking to service → nexus_letter
8. If content contains VA form numbers or disability application language → va_form_21_526ez

IMPORTANT: Base your classification 90% on content analysis and only 10% on filename hints.

Respond with ONLY the document type from the list above (no explanation, no extra text):"""
        
        ai_response = self._call_groq_ai(prompt, 200)
        
        # AI ONLY MODE - Parse response
        response_lower = ai_response.strip().lower()
        
        # Match document types - be flexible with response format
        for doc_type in DocumentType:
            if doc_type.value in response_lower:
                print(f"   🎯 Classified as: {doc_type.value}")
                return doc_type
        
        # If no exact match, try partial matching
        if "va_form" in response_lower or "21-526" in response_lower or "526ez" in response_lower:
            print(f"   🎯 Classified as: va_form_21_526ez (partial match)")
            return DocumentType.VA_FORM_21_526EZ
        elif "medical" in response_lower and "record" in response_lower:
            print(f"   🎯 Classified as: medical_record (partial match)")
            return DocumentType.MEDICAL_RECORD
        elif "service" in response_lower and "record" in response_lower:
            print(f"   🎯 Classified as: service_record (partial match)")
            return DocumentType.SERVICE_RECORD
        elif "nexus" in response_lower:
            print(f"   🎯 Classified as: nexus_letter (partial match)")
            return DocumentType.NEXUS_LETTER
        elif "buddy" in response_lower or "statement" in response_lower:
            print(f"   🎯 Classified as: buddy_statement (partial match)")
            return DocumentType.BUDDY_STATEMENT
        elif "rating" in response_lower or "disability" in response_lower:
            print(f"   🎯 Classified as: disability_rating (partial match)")
            return DocumentType.DISABILITY_RATING
        
        print(f"   ⚠️ Could not classify - marked as: unknown")
        return DocumentType.UNKNOWN

    def assess_document_quality_ai(self, document: Document, content: str) -> tuple:
        """AI quality assessment - AI ONLY"""
        
        # Document-specific quality criteria
        quality_criteria = {
            "va_form_21_526ez": [
                "Veteran identification information (SSN, VA file number)",
                "Complete contact information", 
                "Detailed condition descriptions",
                "Service connection claims",
                "Signature and date",
                "Supporting evidence references"
            ],
            "medical_record": [
                "Patient identification",
                "Provider credentials and contact info",
                "Date of service/examination",
                "Clinical findings and diagnoses", 
                "Treatment recommendations",
                "Provider signature"
            ],
            "service_record": [
                "Service member identification",
                "Dates of service (entry/discharge)",
                "Military occupation specialty",
                "Service-connected incidents/injuries",
                "Character of discharge",
                "Awards and commendations"
            ],
            "nexus_letter": [
                "Medical provider credentials",
                "Clear opinion on service connection",
                "Medical rationale and evidence review",
                "Degree of certainty statement",
                "Reference to military service",
                "Provider signature and date"
            ],
            "buddy_statement": [
                "Witness identification and relationship",
                "Specific incident descriptions",
                "Timeline of events",
                "Observable symptoms/limitations",
                "Witness signature and date",
                "Contact information"
            ],
            "disability_rating": [
                "Veteran identification",
                "Condition being rated",
                "Percentage rating assigned",
                "Effective date of rating",
                "Diagnostic code reference",
                "Examiner information"
            ]
        }
        
        doc_criteria = quality_criteria.get(document.doc_type.value, [
            "Basic document identification",
            "Readable content",
            "Relevant information present"
        ])
        
        prompt = f"""You are a senior VA claims adjudicator with expertise in document evaluation. Conduct a comprehensive quality assessment:

DOCUMENT TYPE: {document.doc_type.value.replace('_', ' ').title()}
DOCUMENT CONTENT: {content[:1200]}

QUALITY ASSESSMENT CRITERIA:
{chr(10).join([f"- {criteria}" for criteria in doc_criteria])}

EVALUATION INSTRUCTIONS:
1. COMPLETENESS: Are all essential elements present?
2. CLARITY: Is the information clear and readable?
3. CREDIBILITY: Does the document appear authentic and professionally prepared?
4. RELEVANCE: Is the content directly relevant to the disability claim?
5. SUFFICIENCY: Is there enough detail to support claim adjudication?

SCORING GUIDELINES:
- 0.9-1.0: Excellent - Comprehensive, clear, all criteria met
- 0.7-0.89: Good - Most criteria met, minor gaps
- 0.5-0.69: Fair - Some criteria met, notable deficiencies  
- 0.3-0.49: Poor - Major gaps, limited usability
- 0.0-0.29: Inadequate - Insufficient for claim processing
x
Provide detailed analysis in JSON format:
{{
  "quality_score": 0.85,
  "missing_elements": ["specific element 1", "specific element 2"],
  "analysis": "Detailed assessment explaining quality score, strengths, and weaknesses",
  "strengths": ["strength 1", "strength 2"],
  "recommendations": ["improvement 1", "improvement 2"],
  "usability": "high/medium/low"
}}"""
        
        ai_response = self._call_groq_ai(prompt, 800)
        
        # AI ONLY MODE - Parse JSON or fail
        try:
            # Find JSON in response
            start = ai_response.find('{')
            end = ai_response.rfind('}') + 1
            if start != -1 and end > start:
                json_str = ai_response[start:end]
                result = json.loads(json_str)
                
                # Enhanced analysis with more details
                analysis_text = result.get('analysis', 'AI analysis completed')
                if result.get('strengths'):
                    analysis_text += f"\n\nStrengths: {', '.join(result['strengths'])}"
                if result.get('recommendations'):
                    analysis_text += f"\nRecommendations: {', '.join(result['recommendations'])}"
                if result.get('usability'):
                    analysis_text += f"\nUsability: {result['usability']}"
                
                return (
                    result.get('quality_score', 0.7),
                    result.get('missing_elements', []),
                    analysis_text
                )
        except Exception as e:
            print(f"❌ AI JSON parsing failed: {e}")
            raise Exception(f"AI response parsing failed: {e}")
        
        raise Exception("AI did not return valid JSON response")

    def process_zip_packet_ai(self, zip_path: str, veteran_id: str, claim_type: str = "disability_compensation") -> ClaimPacket:
        """Process ZIP packet with AI"""
        print(f"🤖 AI PROCESSING: {os.path.basename(zip_path)}")
        print("-" * 50)
        
        documents = []
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            with tempfile.TemporaryDirectory() as temp_dir:
                zip_ref.extractall(temp_dir)
                
                for root, dirs, files in os.walk(temp_dir):
                    for file in files:
                        if not file.startswith('.'):
                            file_path = os.path.join(root, file)
                            doc = self._process_single_file_ai(file_path)
                            if doc:
                                documents.append(doc)
                                print(f"✅ {file} ({doc.doc_type.value}) - Quality: {doc.quality_score:.1%}")
        
        return ClaimPacket(
            veteran_id=veteran_id,
            documents=documents,
            claim_type=claim_type,
            submission_date="2024-01-15"
        )

    def _process_single_file_ai(self, file_path: str) -> Document:
        """Process individual file with AI - Enhanced with OCR support"""
        filename = os.path.basename(file_path)
        file_ext = os.path.splitext(filename)[1].lower()
        
        print(f"📄 Processing: {filename} ({file_ext})")
        
        # Extract content based on file type
        content = self._extract_file_content(file_path, file_ext)
        
        # AI classification and assessment
        doc_type = self.classify_document_ai(filename, content)
        quality_score, missing_elements, ai_analysis = self.assess_document_quality_ai(
            Document(filename, doc_type, 0.0, True, []), content
        )
        
        return Document(
            filename=filename,
            doc_type=doc_type,
            quality_score=quality_score,
            is_complete=len(missing_elements) <= 2,
            missing_elements=missing_elements,
            ai_analysis=ai_analysis
        )
    
    def _extract_file_content(self, file_path: str, file_ext: str) -> str:
        """Extract content from various file types"""
        filename = os.path.basename(file_path)
        
        try:
            # PDF files
            if file_ext == '.pdf':
                return self._extract_pdf_content(file_path)
            
            # Image files
            elif file_ext in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
                return self._extract_image_content(file_path)
            
            # Text files
            elif file_ext in ['.txt', '.doc', '.docx', '.rtf'] or file_ext == '':
                return self._extract_text_content(file_path)
            
            # Unknown file types
            else:
                return f"[Unsupported file type: {file_ext} for {filename}]"
                
        except Exception as e:
            return f"[Error reading {filename}: {str(e)}]"
    
    def _extract_pdf_content(self, file_path: str) -> str:
        """Extract text from PDF using OCR and direct extraction"""
        if not (OCR_AVAILABLE or PDF_TEXT_AVAILABLE):
            return "[PDF file detected but OCR and direct text extraction not available. Install pytesseract, Pillow, pdf2image, and PyPDF2.]"
        
        try:
            # Try direct text extraction first
            if PDF_TEXT_AVAILABLE:
                with open(file_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    text_content = []
                    for page in reader.pages:
                        text = page.extract_text()
                        if text:
                            text_content.append(text)
                
                if text_content:
                    full_text = "\n\n".join(text_content)
                    print(f"   ✅ Extracted {len(full_text)} characters from PDF (direct extraction)")
                    return full_text
            
            # If direct extraction fails or is insufficient, fall back to OCR
            if OCR_AVAILABLE:
                pages = convert_from_path(file_path, dpi=200)
                text_content = []
                
                print(f"   📖 Processing {len(pages)} PDF pages with OCR...")
                
                for i, page in enumerate(pages, 1):
                    # OCR each page
                    page_text = pytesseract.image_to_string(page, config='--psm 6')
                    if page_text.strip():
                        text_content.append(f"[Page {i}]\n{page_text}")
                        
                if text_content:
                    full_text = "\n\n".join(text_content)
                    print(f"   ✅ Extracted {len(full_text)} characters from PDF (OCR)")
                    return full_text
                else:
                    return "[PDF processed but no readable text found]"
            
        except Exception as e:
            return f"[PDF processing error: {str(e)}]"
    
    def _extract_image_content(self, file_path: str) -> str:
        """Extract text from image using OCR"""
        if not OCR_AVAILABLE:
            return "[Image file detected but OCR not available. Install pytesseract and Pillow.]"
        
        try:
            # Open and process image
            with Image.open(file_path) as img:
                # Enhance image quality for better OCR results
                img = img.convert('L')  # Convert to grayscale
                img = img.filter(ImageFilter.MedianFilter(size=3))  # Apply median filter
                img = ImageEnhance.Contrast(img).enhance(2)  # Increase contrast
                
                # OCR the image
                text = pytesseract.image_to_string(img, config='--psm 6')
                
                if text.strip():
                    print(f"   ✅ Extracted {len(text)} characters from image")
                    return text
                else:
                    return "[Image processed but no readable text found]"
                    
        except Exception as e:
            return f"[Image processing error: {str(e)}]"
    
    def _extract_text_content(self, file_path: str) -> str:
        """Extract content from text files"""
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'ascii']
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        content = f.read()
                        print(f"   ✅ Read text file with {encoding} encoding")
                        return content
                except UnicodeDecodeError:
                    continue
            
            # If all encodings fail, try with error handling
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                print(f"   ⚠️ Read text file with error handling")
                return content
                
        except Exception as e:
            return f"[Text file reading error: {str(e)}]"

    def ai_expert_analysis(self, packet: ClaimPacket) -> Dict:
        """AI expert analysis - AI ONLY"""
        
        requirements = self.expert_requirements.get(packet.claim_type, {})
        mandatory = requirements.get("mandatory", [])
        recommended = requirements.get("recommended", [])
        
        # Check what's present vs missing
        present_types = [doc.doc_type for doc in packet.documents]
        mandatory_missing = [req.value for req in mandatory if req not in present_types]
        recommended_missing = [req.value for req in recommended if req not in present_types]
        
        # Prepare detailed document analysis
        doc_summary = []
        total_quality = 0
        for doc in packet.documents:
            total_quality += doc.quality_score
            doc_summary.append(f"- {doc.filename} ({doc.doc_type.value}): Quality {doc.quality_score:.1%}\n  Analysis: {doc.ai_analysis[:200]}...")
        
        avg_quality = total_quality / len(packet.documents) if packet.documents else 0
        
        prompt = f"""You are a senior VA claims adjudicator with 20+ years of experience evaluating disability compensation claims. Conduct a comprehensive analysis of this claim packet:

CLAIM OVERVIEW:
- Veteran ID: {packet.veteran_id}
- Claim Type: {packet.claim_type.replace('_', ' ').title()}
- Documents Submitted: {len(packet.documents)}
- Average Document Quality: {avg_quality:.1%}

DOCUMENT INVENTORY:
{chr(10).join(doc_summary)}

COMPLIANCE ASSESSMENT:
- Mandatory Documents Missing: {mandatory_missing}
- Recommended Documents Missing: {recommended_missing}
- Total Documents Present: {len(packet.documents)}

EVALUATION CRITERIA:
1. COMPLETENESS: Are all required documents present?
2. QUALITY: Is each document sufficient for adjudication?
3. COHERENCE: Do documents tell a consistent story?
4. SERVICE CONNECTION: Is military service clearly linked to claimed condition?
5. MEDICAL EVIDENCE: Is medical evidence current and comprehensive?
6. LEGAL SUFFICIENCY: Does evidence meet VA rating criteria?

ANALYSIS INSTRUCTIONS:
- Consider 38 CFR regulations and VA M21-1 guidelines
- Evaluate evidence under "benefit of the doubt" standard
- Assess for potential development requirements
- Consider secondary service connection possibilities
- Review for Clear and Unmistakable Error opportunities

Provide comprehensive expert analysis in JSON format:
{{
  "completeness_score": 85,
  "mandatory_missing": {json.dumps(mandatory_missing)},
  "expert_recommendations": [
    "Specific actionable recommendation 1",
    "Specific actionable recommendation 2"
  ],
  "decision_rationale": "Detailed expert reasoning explaining the assessment, strengths, weaknesses, and basis for approval likelihood",
  "approval_likelihood": "high/medium/low",
  "evidence_strengths": ["strength 1", "strength 2"],
  "evidence_gaps": ["gap 1", "gap 2"],
  "development_actions": ["action 1", "action 2"],
  "legal_considerations": "Relevant legal or regulatory considerations",
  "risk_factors": ["risk 1", "risk 2"],
  "timeline_estimate": "estimated processing time",
  "confidence_level": "high/medium/low"
}}"""
        
        ai_response = self._call_groq_ai(prompt, 1200)
        
        # AI ONLY MODE - Parse JSON or fail
        try:
            start = ai_response.find('{')
            end = ai_response.rfind('}') + 1
            if start != -1 and end > start:
                json_str = ai_response[start:end]
                analysis = json.loads(json_str)
                
                # Add enhanced document details
                analysis["documents_found"] = [
                    {
                        "filename": doc.filename,
                        "type": doc.doc_type.value,
                        "quality": f"{doc.quality_score:.1%}",
                        "analysis": doc.ai_analysis,
                        "missing_elements": doc.missing_elements,
                        "is_complete": doc.is_complete
                    }
                    for doc in packet.documents
                ]
                
                # Add packet metadata
                analysis["packet_metadata"] = {
                    "veteran_id": packet.veteran_id,
                    "claim_type": packet.claim_type,
                    "total_documents": len(packet.documents),
                    "average_quality": sum(doc.quality_score for doc in packet.documents) / len(packet.documents) if packet.documents else 0,
                    "submission_date": packet.submission_date
                }
                
                return analysis
        except Exception as e:
            print(f"❌ AI expert analysis JSON parsing failed: {e}")
            raise Exception(f"AI expert analysis failed: {e}")
        
        raise Exception("AI did not return valid expert analysis")



    def generate_ai_report(self, packet: ClaimPacket, analysis: Dict) -> str:
        """Generate comprehensive enhanced report"""
        
        completeness = analysis.get('completeness_score', 0)
        approval = analysis.get('approval_likelihood', 'unknown')
        confidence = analysis.get('confidence_level', 'unknown')
        avg_quality = analysis.get('packet_metadata', {}).get('average_quality', 0)
        
        # Approval likelihood emoji
        approval_emoji = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(approval.lower(), "⚪")
        
        report = f"""🤖 AI-POWERED VETERANS CLAIM VERIFICATION
{'='*80}
Veteran ID: {packet.veteran_id}
Claim Type: {packet.claim_type.replace('_', ' ').title()}
Submission Date: {packet.submission_date}
Analysis Date: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
AI Model: Groq Llama 3.3 70B Versatile

📊 EXECUTIVE SUMMARY:
Completeness Score: {completeness:.0f}%
Average Document Quality: {avg_quality:.1%}
Approval Likelihood: {approval_emoji} {approval.upper()}
Expert Confidence: {confidence.upper()}
Timeline Estimate: {analysis.get('timeline_estimate', 'Not specified')}

📋 DETAILED DOCUMENT ANALYSIS ({len(analysis.get('documents_found', []))}):
{'='*50}"""
        
        for doc in analysis.get('documents_found', []):
            status_emoji = "✅" if doc.get('is_complete', True) else "⚠️"
            report += f"""
{status_emoji} {doc['filename']} ({doc['type'].replace('_', ' ').title()})
   Quality Score: {doc['quality']}
   Status: {'Complete' if doc.get('is_complete', True) else 'Incomplete'}"""
            
            if doc.get('missing_elements'):
                report += f"\n   Missing: {', '.join(doc['missing_elements'])}"
            
            # Include detailed AI analysis
            if doc.get('analysis'):
                report += f"\n   Analysis: {doc['analysis'][:150]}..."
            report += "\n"
        
        # Missing documents section
        if analysis.get('mandatory_missing'):
            report += f"\n🚨 MISSING MANDATORY DOCUMENTS:\n"
            for missing in analysis['mandatory_missing']:
                report += f"   ❌ {missing.replace('_', ' ').title()}\n"
        else:
            report += f"\n✅ ALL MANDATORY DOCUMENTS PRESENT\n"
        
        # Evidence assessment
        if analysis.get('evidence_strengths'):
            report += f"\n💪 EVIDENCE STRENGTHS:\n"
            for strength in analysis['evidence_strengths']:
                report += f"   ✅ {strength}\n"
        
        if analysis.get('evidence_gaps'):
            report += f"\n🔍 EVIDENCE GAPS:\n"
            for gap in analysis['evidence_gaps']:
                report += f"   ⚠️ {gap}\n"
        
        # Expert recommendations
        if analysis.get('expert_recommendations'):
            report += f"\n🎯 EXPERT RECOMMENDATIONS:\n"
            for i, rec in enumerate(analysis['expert_recommendations'], 1):
                report += f"   {i}. {rec}\n"
        
        # Development actions
        if analysis.get('development_actions'):
            report += f"\n🔨 REQUIRED DEVELOPMENT ACTIONS:\n"
            for i, action in enumerate(analysis['development_actions'], 1):
                report += f"   {i}. {action}\n"
        
        # Risk factors
        if analysis.get('risk_factors'):
            report += f"\n⚠️ RISK FACTORS:\n"
            for risk in analysis['risk_factors']:
                report += f"   • {risk}\n"
        
        # Legal considerations
        if analysis.get('legal_considerations'):
            report += f"\n⚖️ LEGAL CONSIDERATIONS:\n{analysis['legal_considerations']}\n"
        
        # Detailed reasoning
        report += f"\n🧠 EXPERT DECISION RATIONALE:\n"
        report += f"{analysis.get('decision_rationale', 'AI analysis completed')}\n"
        
        # Final metrics
        report += f"\n📊 COMPREHENSIVE METRICS:\n"
        report += f"{'='*40}\n"
        report += f"Overall Completeness: {completeness:.0f}%\n"
        report += f"Average Document Quality: {avg_quality:.1%}\n"
        report += f"Approval Likelihood: {approval.upper()}\n"
        report += f"Expert Confidence: {confidence.upper()}\n"
        report += f"Documents Analyzed: {len(analysis.get('documents_found', []))}\n"
        report += f"Missing Mandatory: {len(analysis.get('mandatory_missing', []))}\n"
        
        # Final recommendation
        report += f"\n🎯 FINAL RECOMMENDATION:\n"
        report += f"{'='*40}\n"
        if approval.lower() == 'high' and completeness >= 80:
            report += "🟢 RECOMMEND APPROVAL - Strong evidence package with high probability of success\n"
        elif approval.lower() == 'medium' or completeness >= 60:
            report += "🟡 RECOMMEND DEVELOPMENT - Additional evidence needed before decision\n"
        else:
            report += "🔴 RECOMMEND DENIAL/RETURN - Insufficient evidence for favorable outcome\n"
        
        return report

# Test function
def test_ai_only_agent():
    """Test the AI-only agent"""
    try:
        print("🤖 Testing AI-Only Veterans Claim Agent")
        print("="*50)
        print("⚠️  This agent requires Groq AI access")
        print("🚫 No fallbacks - AI or fail")
        print()
        
        agent = AIOnlyVeteransClaimAgent()
        
        # Test with a scenario file
        zip_path = "scenario1_missing_docs.zip"
        if os.path.exists(zip_path):
            packet = agent.process_zip_packet_ai(zip_path, "V123456789")
            analysis = agent.ai_expert_analysis(packet)
            report = agent.generate_ai_report(packet, analysis)
            
            print("\n" + "="*60)
            print("🎯 AI-ONLY ANALYSIS RESULTS")
            print("="*60)
            print(report)
            
            # Save report
            with open(f"groq_ai_analysis_V123456789.txt", 'w') as f:
                f.write(report)
            print(f"\n💾 Report saved: groq_ai_analysis_V123456789.txt")
        else:
            print("❌ Test file not found: scenario1_missing_docs.zip")
    
    except Exception as e:
        print(f"❌ AI-Only Test Error: {e}")
        print("💡 This is expected if Groq AI access is not available")

if __name__ == "__main__":
    test_ai_only_agent()
