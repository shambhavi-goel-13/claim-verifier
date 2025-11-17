#!/usr/bin/env python3
"""
AI-Powered Veterans Claim Verification UI
Simple Streamlit interface for document package analysis
"""

import streamlit as st
import os
import tempfile
import datetime
from simple_ai_agent import AIOnlyVeteransClaimAgent
import zipfile
import json

# Configure page
st.set_page_config(
    page_title="🎯 AI Veterans Claim Verifier",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1f4e79, #2d5aa0);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 30px;
    }
    .status-box {
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
    }
    .error-box {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
    }
</style>
""", unsafe_allow_html=True)

def initialize_agent():
    """Initialize the AI agent with error handling"""
    try:
        agent = AIOnlyVeteransClaimAgent()
        return agent, None
    except Exception as e:
        return None, str(e)

def display_header():
    """Display the main application header"""
    st.markdown("""
    <div class="main-header">
        <h1>🎯 Veterans Claim Verifier</h1>
        <p>Expert Document Analysis </p>
    </div>
    """, unsafe_allow_html=True)

def display_document_analysis(documents):
    """Display enhanced document analysis results"""
    st.subheader("📋 Detailed Document Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        for doc in documents:
            # Enhanced status indicators
            if doc.quality_score > 0.8:
                quality_color = "🟢"
                quality_status = "Excellent"
            elif doc.quality_score > 0.6:
                quality_color = "🟡"  
                quality_status = "Good"
            elif doc.quality_score > 0.4:
                quality_color = "🟠"
                quality_status = "Fair"
            else:
                quality_color = "🔴"
                quality_status = "Poor"
            
            complete_indicator = "✅" if doc.is_complete else "⚠️"
            
            with st.expander(f"{quality_color} {complete_indicator} {doc.filename} ({doc.doc_type.value.replace('_', ' ').title()})"):
                # Quality metrics
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Quality Score", f"{doc.quality_score:.1%}", help="AI-assessed document quality")
                    st.write(f"**Status:** {quality_status}")
                with col_b:
                    st.metric("Completeness", "Complete" if doc.is_complete else "Incomplete")
                    st.write(f"**Type:** {doc.doc_type.value.replace('_', ' ').title()}")
                
                # Missing elements with better formatting
                if doc.missing_elements:
                    st.write("**⚠️ Missing Elements:**")
                    for element in doc.missing_elements:
                        st.write(f"   • {element}")
                else:
                    st.success("✅ All required elements present")
                
                # Enhanced AI analysis display
                if doc.ai_analysis:
                    st.write("**🧠 AI Analysis:**")
                    # Better text formatting for analysis
                    analysis_parts = doc.ai_analysis.split('\n')
                    for part in analysis_parts:
                        if part.strip():
                            if 'Strengths:' in part:
                                st.write(f"**💪 {part}**")
                            elif 'Recommendations:' in part:
                                st.write(f"**🎯 {part}**")
                            elif 'Usability:' in part:
                                st.write(f"**📊 {part}**")
                            else:
                                st.write(part)
    
    with col2:
        # Enhanced summary stats
        total_docs = len(documents)
        excellent_docs = sum(1 for doc in documents if doc.quality_score > 0.8)
        good_docs = sum(1 for doc in documents if doc.quality_score > 0.6)
        complete_docs = sum(1 for doc in documents if doc.is_complete)
        avg_quality = sum(doc.quality_score for doc in documents) / total_docs if total_docs > 0 else 0
        
        st.metric("Total Documents", total_docs)
        st.metric("Average Quality", f"{avg_quality:.1%}")
        st.metric("Excellent Quality", f"{excellent_docs}/{total_docs}")
        st.metric("Complete Documents", f"{complete_docs}/{total_docs}")
        
        # Quality distribution chart
        quality_data = {
            "Excellent (>80%)": excellent_docs,
            "Good (60-80%)": good_docs - excellent_docs,
            "Fair (40-60%)": sum(1 for doc in documents if 0.4 <= doc.quality_score <= 0.6),
            "Poor (<40%)": sum(1 for doc in documents if doc.quality_score < 0.4)
        }
        
        if total_docs > 0:
            st.write("**Quality Distribution:**")
            for category, count in quality_data.items():
                if count > 0:
                    percentage = (count / total_docs) * 100
                    st.write(f"{category}: {count} ({percentage:.0f}%)")

def display_analysis_results(analysis):
    """Display the enhanced AI analysis results"""
    st.subheader("🧠 Comprehensive AI Expert Analysis")
    
    # Enhanced main metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        completeness = analysis.get('completeness_score', 0)
        st.metric("Completeness", f"{completeness}%", 
                 help="Overall claim package completeness assessment")
    
    with col2:
        approval = analysis.get('approval_likelihood', 'unknown').upper()
        color = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}.get(approval, "⚪")
        st.metric("Approval Likelihood", f"{color} {approval}",
                 help="AI-predicted probability of claim approval")
    
    with col3:
        confidence = analysis.get('confidence_level', 'unknown').upper()
        conf_color = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}.get(confidence, "⚪")
        st.metric("Expert Confidence", f"{conf_color} {confidence}",
                 help="AI confidence in the analysis")
    
    with col4:
        missing_count = len(analysis.get('mandatory_missing', []))
        st.metric("Missing Mandatory", missing_count,
                 help="Number of required documents not provided")
    
    # Timeline and metadata
    if analysis.get('timeline_estimate'):
        st.info(f"⏱️ **Estimated Timeline:** {analysis['timeline_estimate']}")
    
    # Missing documents with enhanced display
    if analysis.get('mandatory_missing'):
        st.markdown('<div class="error-box">', unsafe_allow_html=True)
        st.write("🚨 **Missing Mandatory Documents:**")
        for missing in analysis['mandatory_missing']:
            st.write(f"   ❌ {missing.replace('_', ' ').title()}")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="success-box">', unsafe_allow_html=True)
        st.write("✅ **All mandatory documents are present**")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Evidence assessment with tabs
    if any([analysis.get('evidence_strengths'), analysis.get('evidence_gaps'), 
           analysis.get('expert_recommendations'), analysis.get('development_actions')]):
        
        tab1, tab2, tab3, tab4 = st.tabs(["💪 Strengths", "🔍 Gaps", "🎯 Recommendations", "🔨 Actions"])
        
        with tab1:
            if analysis.get('evidence_strengths'):
                st.write("**Evidence Strengths:**")
                for strength in analysis['evidence_strengths']:
                    st.write(f"✅ {strength}")
            else:
                st.info("No specific strengths identified")
        
        with tab2:
            if analysis.get('evidence_gaps'):
                st.write("**Evidence Gaps:**")
                for gap in analysis['evidence_gaps']:
                    st.write(f"⚠️ {gap}")
            else:
                st.success("No significant evidence gaps identified")
        
        with tab3:
            if analysis.get('expert_recommendations'):
                st.write("**Expert Recommendations:**")
                for i, rec in enumerate(analysis['expert_recommendations'], 1):
                    st.write(f"{i}. {rec}")
            else:
                st.info("No specific recommendations at this time")
        
        with tab4:
            if analysis.get('development_actions'):
                st.write("**Required Development Actions:**")
                for i, action in enumerate(analysis['development_actions'], 1):
                    st.write(f"{i}. {action}")
            else:
                st.success("No development actions required")
    
    # Risk factors and legal considerations
    col_left, col_right = st.columns(2)
    
    with col_left:
        if analysis.get('risk_factors'):
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.write("⚠️ **Risk Factors:**")
            for risk in analysis['risk_factors']:
                st.write(f"• {risk}")
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col_right:
        if analysis.get('legal_considerations'):
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.write("⚖️ **Legal Considerations:**")
            st.write(analysis['legal_considerations'])
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Decision rationale with enhanced formatting
    if analysis.get('decision_rationale'):
        st.write("🔍 **Expert Decision Rationale:**")
        st.markdown(f"*{analysis['decision_rationale']}*")
    
    # Final recommendation with visual emphasis
    if approval.lower() == 'high' and completeness >= 80:
        st.success("🎉 **RECOMMENDED ACTION: APPROVE FOR PROCESSING**")
        st.balloons()
    elif approval.lower() == 'medium' or completeness >= 60:
        st.warning("⚠️ **RECOMMENDED ACTION: DEVELOP ADDITIONAL EVIDENCE**")
    else:
        st.error("❌ **RECOMMENDED ACTION: RETURN FOR ADDITIONAL DOCUMENTATION**")

def save_analysis_report(packet, analysis, report_text):
    """Save the analysis report to file"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"ai_claim_analysis_{packet.veteran_id}_{timestamp}.txt"
    filepath = os.path.join(os.getcwd(), filename)
    
    with open(filepath, 'w') as f:
        f.write(report_text)
    
    return filepath

def main():
    """Main Streamlit application"""
    display_header()
    
    # Initialize agent
    with st.spinner("🔧 Initializing AI Agent..."):
        agent, error = initialize_agent()
    
    if error:
        st.error(f"❌ Failed to initialize AI agent: {error}")
        st.info("💡 Please ensure Groq API access is available and API key is valid")
        return
    
    # st.success("✅ AI Agent Ready (Groq Llama 3.3 70B)")
    
    # Set default values for veteran ID and claim type
    veteran_id = "V" + datetime.datetime.now().strftime("%Y%m%d%H%M")
    claim_type = "disability_compensation"
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.markdown("### 📋 Expected Documents")
        st.markdown("""
        **Mandatory:**
        - VA Form 21-526EZ
        - Medical Records
        - Service Records
        
        **Recommended:**
        - Nexus Letter
        - Buddy Statements
        """)
    
    # Main content area
    st.header("📁 Upload Claim Package")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a ZIP file containing claim documents",
        type=['zip'],
        help="Upload a ZIP file containing all claim documents for analysis"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Display file info
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"📦 **File:** {uploaded_file.name}")
                st.info(f"📏 **Size:** {len(uploaded_file.getvalue())/1024:.1f} KB")
            
            with col2:
                # Peek into ZIP contents
                with zipfile.ZipFile(tmp_path, 'r') as zip_ref:
                    file_list = zip_ref.namelist()
                    st.info(f"📄 veverve**Files:** {len(file_list)} documents")
                    
                    with st.expander("View file list"):
                        for file in file_list:
                            if not file.startswith('.'):
                                st.write(f"• {file}")
            
            # Process button
            if st.button("🚀 Analyze Claim Package", type="primary"):
                with st.spinner("🤖 AI is analyzing your claim package..."):
                    try:
                        # Process the package
                        packet = agent.process_zip_packet_ai(tmp_path, veteran_id, claim_type)
                        
                        # Get AI analysis
                        analysis = agent.ai_expert_analysis(packet)
                        
                        # Generate report
                        report = agent.generate_ai_report(packet, analysis)
                        
                        # Display results
                        st.success("✅ Analysis Complete!")
                        
                        # Create tabs for different views
                        tab1, tab2, tab3 = st.tabs(["📊 Summary", "📋 Documents", "📄 Full Report"])
                        
                        with tab1:
                            display_analysis_results(analysis)
                        
                        with tab2:
                            display_document_analysis(packet.documents)
                        
                        with tab3:
                            st.text_area("Full AI Report", report, height=400)
                            
                            # Save report button
                            if st.button("💾 Save Report"):
                                filepath = save_analysis_report(packet, analysis, report)
                                st.success(f"Report saved to: {os.path.basename(filepath)}")
                        
                        # Final recommendation
                        approval = analysis.get('approval_likelihood', 'unknown').lower()
                        completeness = analysis.get('completeness_score', 0)
                        
                        if approval == 'high' and completeness >= 80:
                            st.balloons()
                            st.success("🎉 **RECOMMENDATION: APPROVE FOR PROCESSING**")
                        elif approval == 'medium' or completeness >= 60:
                            st.warning("⚠️ **RECOMMENDATION: REVIEW REQUIRED**")
                        else:
                            st.error("❌ **RECOMMENDATION: RETURN FOR ADDITIONAL DOCUMENTATION**")
                    
                    except Exception as e:
                        st.error(f"❌ Analysis failed: {str(e)}")
                        st.info("💡 This is expected if Groq AI access is not available")
        
        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    else:
        # Show example or demo
        st.info("👆 Upload a ZIP file to begin analysis")
 
if __name__ == "__main__":
    main()
