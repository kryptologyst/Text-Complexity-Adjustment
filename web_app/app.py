"""
Streamlit web interface for Text Complexity Adjustment.

This module provides a user-friendly web interface for adjusting text complexity
using the TextComplexityAdjuster class.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from typing import List, Dict
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from text_complexity_adjuster import TextComplexityAdjuster, ComplexityLevel, TextComplexityMetrics
from data_generator import SyntheticDataGenerator, TextSample, save_dataset, load_dataset


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'adjuster' not in st.session_state:
        st.session_state.adjuster = None
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'dataset' not in st.session_state:
        st.session_state.dataset = []


def load_model():
    """Load the text complexity adjuster model."""
    if st.session_state.adjuster is None:
        with st.spinner("Loading model..."):
            try:
                st.session_state.adjuster = TextComplexityAdjuster()
                st.success("Model loaded successfully!")
            except Exception as e:
                st.error(f"Error loading model: {e}")
                return False
    return True


def display_complexity_metrics(metrics: TextComplexityMetrics):
    """Display text complexity metrics in a nice format."""
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Readability Score", f"{metrics.readability_score:.1f}")
        st.metric("Avg Sentence Length", f"{metrics.avg_sentence_length:.1f}")
    
    with col2:
        st.metric("Avg Word Length", f"{metrics.avg_word_length:.1f}")
        st.metric("Lexical Diversity", f"{metrics.lexical_diversity:.3f}")
    
    with col3:
        st.metric("Technical Terms", metrics.technical_term_count)
        st.metric("Complex Sentences", f"{metrics.complex_sentence_ratio:.1%}")


def create_complexity_comparison_chart(original_metrics: TextComplexityMetrics, 
                                     adjusted_metrics: TextComplexityMetrics):
    """Create a comparison chart of complexity metrics."""
    metrics = ['Readability', 'Avg Sentence Length', 'Avg Word Length', 
              'Lexical Diversity', 'Technical Terms', 'Complex Sentences']
    
    original_values = [
        original_metrics.readability_score,
        original_metrics.avg_sentence_length,
        original_metrics.avg_word_length,
        original_metrics.lexical_diversity,
        original_metrics.technical_term_count,
        original_metrics.complex_sentence_ratio
    ]
    
    adjusted_values = [
        adjusted_metrics.readability_score,
        adjusted_metrics.avg_sentence_length,
        adjusted_metrics.avg_word_length,
        adjusted_metrics.lexical_diversity,
        adjusted_metrics.technical_term_count,
        adjusted_metrics.complex_sentence_ratio
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=metrics,
        y=original_values,
        mode='lines+markers',
        name='Original',
        line=dict(color='blue', width=3),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=metrics,
        y=adjusted_values,
        mode='lines+markers',
        name='Adjusted',
        line=dict(color='red', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title="Complexity Metrics Comparison",
        xaxis_title="Metrics",
        yaxis_title="Values",
        hovermode='x unified',
        height=500
    )
    
    return fig


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Text Complexity Adjustment",
        page_icon="📝",
        layout="wide"
    )
    
    initialize_session_state()
    
    st.title("📝 Text Complexity Adjustment")
    st.markdown("Adjust the complexity of your text using AI-powered transformer models.")
    
    # Sidebar for model loading
    with st.sidebar:
        st.header("Model Configuration")
        
        if st.button("Load Model", type="primary"):
            load_model()
        
        if st.session_state.adjuster:
            st.success("✅ Model Ready")
            
            # Model info
            st.subheader("Model Info")
            st.text(f"Model: {st.session_state.adjuster.model_name}")
            st.text(f"Device: {st.session_state.adjuster.device}")
        else:
            st.warning("⚠️ Model not loaded")
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Text Adjustment", "Batch Processing", "Dataset Generator", "History & Analytics"])
    
    with tab1:
        st.header("Single Text Adjustment")
        
        if not st.session_state.adjuster:
            st.warning("Please load the model first using the sidebar.")
        else:
            # Text input
            text_input = st.text_area(
                "Enter your text:",
                height=150,
                placeholder="Enter the text you want to adjust..."
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                target_level = st.selectbox(
                    "Target Complexity Level:",
                    options=list(ComplexityLevel),
                    format_func=lambda x: x.value.replace('_', ' ').title()
                )
            
            with col2:
                max_length = st.slider("Maximum Length:", 50, 300, 120)
            
            if st.button("Adjust Complexity", type="primary"):
                if text_input.strip():
                    with st.spinner("Processing..."):
                        # Analyze original text
                        original_metrics = st.session_state.adjuster.analyzer.analyze_complexity(text_input)
                        
                        # Adjust text
                        results = st.session_state.adjuster.adjust_complexity(
                            text_input, target_level, max_length
                        )
                        
                        if results and 'error' not in results[0]:
                            adjusted_text = results[0]['text']
                            adjusted_metrics = st.session_state.adjuster.analyzer.analyze_complexity(adjusted_text)
                            
                            # Display results
                            st.subheader("Results")
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.subheader("Original Text")
                                st.text_area("", text_input, height=100, disabled=True)
                                st.subheader("Original Complexity")
                                display_complexity_metrics(original_metrics)
                            
                            with col2:
                                st.subheader("Adjusted Text")
                                st.text_area("", adjusted_text, height=100, disabled=True)
                                st.subheader("Adjusted Complexity")
                                display_complexity_metrics(adjusted_metrics)
                            
                            # Comparison chart
                            st.subheader("Complexity Comparison")
                            fig = create_complexity_comparison_chart(original_metrics, adjusted_metrics)
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Save to history
                            st.session_state.history.append({
                                'original': text_input,
                                'adjusted': adjusted_text,
                                'target_level': target_level.value,
                                'original_metrics': original_metrics.__dict__,
                                'adjusted_metrics': adjusted_metrics.__dict__
                            })
                            
                        else:
                            st.error("Error processing text. Please try again.")
                else:
                    st.warning("Please enter some text to adjust.")
    
    with tab2:
        st.header("Batch Text Processing")
        
        if not st.session_state.adjuster:
            st.warning("Please load the model first using the sidebar.")
        else:
            st.subheader("Upload Text File")
            
            uploaded_file = st.file_uploader(
                "Choose a text file",
                type=['txt', 'csv'],
                help="Upload a text file or CSV with text data"
            )
            
            if uploaded_file:
                if uploaded_file.type == "text/plain":
                    texts = uploaded_file.read().decode('utf-8').split('\n')
                    texts = [t.strip() for t in texts if t.strip()]
                else:  # CSV
                    df = pd.read_csv(uploaded_file)
                    if 'text' in df.columns:
                        texts = df['text'].tolist()
                    else:
                        st.error("CSV file must have a 'text' column")
                        texts = []
                
                if texts:
                    st.success(f"Loaded {len(texts)} texts")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        batch_target_level = st.selectbox(
                            "Target Complexity Level:",
                            options=list(ComplexityLevel),
                            format_func=lambda x: x.value.replace('_', ' ').title(),
                            key="batch_level"
                        )
                    
                    with col2:
                        batch_max_length = st.slider("Maximum Length:", 50, 300, 120, key="batch_length")
                    
                    if st.button("Process Batch", type="primary"):
                        with st.spinner("Processing batch..."):
                            results = st.session_state.adjuster.batch_adjust(
                                texts, batch_target_level, batch_max_length
                            )
                            
                            # Create results DataFrame
                            processed_texts = []
                            for i, result in enumerate(results):
                                if result and 'error' not in result[0]:
                                    processed_texts.append({
                                        'original': texts[i],
                                        'adjusted': result[0]['text'],
                                        'target_level': batch_target_level.value
                                    })
                            
                            if processed_texts:
                                df_results = pd.DataFrame(processed_texts)
                                st.subheader("Batch Results")
                                st.dataframe(df_results, use_container_width=True)
                                
                                # Download button
                                csv = df_results.to_csv(index=False)
                                st.download_button(
                                    label="Download Results as CSV",
                                    data=csv,
                                    file_name="batch_results.csv",
                                    mime="text/csv"
                                )
    
    with tab3:
        st.header("Synthetic Dataset Generator")
        
        st.subheader("Generate Synthetic Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            samples_per_level = st.number_input(
                "Samples per complexity level:",
                min_value=1,
                max_value=100,
                value=10
            )
        
        with col2:
            categories = st.multiselect(
                "Categories:",
                options=["general", "technology", "science", "business", "education"],
                default=["general", "technology"]
            )
        
        if st.button("Generate Dataset", type="primary"):
            with st.spinner("Generating synthetic dataset..."):
                generator = SyntheticDataGenerator()
                dataset = generator.generate_dataset(samples_per_level, categories)
                
                st.session_state.dataset = dataset
                st.success(f"Generated {len(dataset)} samples")
                
                # Display sample
                st.subheader("Sample Data")
                sample_df = pd.DataFrame([{
                    'text': sample.text,
                    'complexity_level': sample.complexity_level.value,
                    'category': sample.category,
                    'word_count': sample.word_count,
                    'sentence_count': sample.sentence_count
                } for sample in dataset[:10]])
                
                st.dataframe(sample_df, use_container_width=True)
                
                # Download dataset
                dataset_json = json.dumps([{
                    'text': sample.text,
                    'complexity_level': sample.complexity_level.value,
                    'category': sample.category,
                    'word_count': sample.word_count,
                    'sentence_count': sample.sentence_count,
                    'metadata': sample.metadata
                } for sample in dataset], indent=2)
                
                st.download_button(
                    label="Download Dataset as JSON",
                    data=dataset_json,
                    file_name="synthetic_dataset.json",
                    mime="application/json"
                )
    
    with tab4:
        st.header("History & Analytics")
        
        if st.session_state.history:
            st.subheader("Processing History")
            
            # Create history DataFrame
            history_data = []
            for i, item in enumerate(st.session_state.history):
                history_data.append({
                    'ID': i + 1,
                    'Original Text': item['original'][:100] + "..." if len(item['original']) > 100 else item['original'],
                    'Target Level': item['target_level'],
                    'Original Readability': f"{item['original_metrics']['readability_score']:.1f}",
                    'Adjusted Readability': f"{item['adjusted_metrics']['readability_score']:.1f}",
                    'Readability Change': f"{item['adjusted_metrics']['readability_score'] - item['original_metrics']['readability_score']:+.1f}"
                })
            
            history_df = pd.DataFrame(history_data)
            st.dataframe(history_df, use_container_width=True)
            
            # Analytics
            st.subheader("Analytics")
            
            if len(st.session_state.history) > 1:
                readability_changes = [
                    item['adjusted_metrics']['readability_score'] - item['original_metrics']['readability_score']
                    for item in st.session_state.history
                ]
                
                fig = px.histogram(
                    x=readability_changes,
                    title="Distribution of Readability Changes",
                    labels={'x': 'Readability Change', 'y': 'Count'}
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Summary statistics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Processings", len(st.session_state.history))
                
                with col2:
                    avg_change = sum(readability_changes) / len(readability_changes)
                    st.metric("Avg Readability Change", f"{avg_change:+.1f}")
                
                with col3:
                    st.metric("Most Common Target", 
                            max(set([item['target_level'] for item in st.session_state.history]), 
                                key=[item['target_level'] for item in st.session_state.history].count))
        else:
            st.info("No processing history available. Process some texts to see analytics here.")


if __name__ == "__main__":
    main()
