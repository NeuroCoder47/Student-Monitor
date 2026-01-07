# app.py
import streamlit as st
import cv2
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
from engagement_pipeline import EngagementPipeline

st.set_page_config(page_title="SmartSession", layout="wide", initial_sidebar_state="collapsed")

def init_session_state():
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = EngagementPipeline(history_window_seconds=5)
    if 'session_active' not in st.session_state:
        st.session_state.session_active = False
    if 'student_name' not in st.session_state:
        st.session_state.student_name = "Student"

init_session_state()

tab1, tab2 = st.tabs([" Student View", " Teacher View"])

with tab1:
    st.title("SmartSession – Student")
    st.markdown("---")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("Live Feed")
        video_placeholder = st.empty()
    
    with col2:
        st.subheader("Status")
        status_placeholder = st.empty()
        session_placeholder = st.empty()
    
    start_col, stop_col = st.columns(2)
    
    with start_col:
        if st.button(" Start Session", key="start_btn", use_container_width=True):
            st.session_state.session_active = True
            st.rerun()
    
    with stop_col:
        if st.button(" Stop Session", key="stop_btn", use_container_width=True):
            st.session_state.session_active = False
            st.rerun()
    
    if st.session_state.session_active:
        try:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            if not cap.isOpened():
                st.error("Cannot access webcam. Check permissions and try again.")
                st.session_state.session_active = False
            else:
                frame_container = st.container()
                status_container = st.container()
                
                max_frames = 300
                frame_count = 0
                
                while st.session_state.session_active and frame_count < max_frames:
                    ret, frame = cap.read()
                    
                    if not ret:
                        st.warning(" Lost camera feed. Reconnecting...")
                        st.session_state.session_active = False
                        break
                    
                    frame = cv2.flip(frame, 1)
                    result = st.session_state.pipeline.process_frame(frame)
                    
                    with frame_container:
                        annotated_rgb = cv2.cvtColor(result['frame_annotated'], cv2.COLOR_BGR2RGB)
                        video_placeholder.image(annotated_rgb, width=640)
                    
                    with status_container:
                        state_colors = {
                            'focused': '',
                            'happy': '',
                            'confused': '',
                            'no_face': '',
                            'multiple_faces': ''
                        }
                        state_emoji = state_colors.get(result['state'], '')
                        
                        status_placeholder.markdown(
                            f"**State:** {state_emoji} {result['state'].upper()}\n\n"
                            f"**Gaze:** {result['gaze']}\n\n"
                            f"**Off-Screen:** {result['gaze_off_screen_duration']:.1f}s"
                        )
                        
                        if result['proctor_alert']:
                            session_placeholder.error("PROCTOR ALERT: Gaze off-screen >4s")
                        else:
                            session_placeholder.success(" Session Running")
                    
                    frame_count += 1
                
                cap.release()
        
        except Exception as e:
            st.error(f" Error: {str(e)}")
            st.session_state.session_active = False
    else:
        st.info("Click **Start Session** to begin monitoring.")

with tab2:
    st.title("SmartSession – Teacher Dashboard")
    st.markdown("---")
    
    history = st.session_state.pipeline.get_state_history()
    
    if not history:
        st.info("No student session data yet. Start a student session to see telemetry.")
    else:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            current_state = history[-1]['state']
            state_emoji = {
                'focused': '',
                'happy': '',
                'confused': '',
                'no_face': '',
                'multiple_faces': ''
            }.get(current_state, '')
            
            st.metric("Current State", f"{state_emoji} {current_state.upper()}")
        
        with col2:
            current_gaze = history[-1]['gaze']
            st.metric("Current Gaze", current_gaze.upper())
        
        with col3:
            off_screen_duration = history[-1]['gaze_off_screen_duration']
            color = "" if off_screen_duration > 4.0 else ""
            st.metric("Off-Screen Duration", f"{color} {off_screen_duration:.1f}s")
        
        st.markdown("---")
        
        st.subheader("Engagement Timeline (Last 50 seconds)")
        
        state_counts = defaultdict(int)
        state_times = defaultdict(float)
        
        for entry in history:
            state_counts[entry['state']] += 1
            time_diff = 0.1
            state_times[entry['state']] += time_diff
        
        total_time = sum(state_times.values())
        percentages = {k: (v / total_time * 100) if total_time > 0 else 0 for k, v in state_times.items()}
        
        timeline_data = []
        for entry in history:
            timestamp = entry['timestamp'].strftime("%H:%M:%S")
            timeline_data.append({
                'time': timestamp,
                'state': entry['state'],
                'gaze': entry['gaze'],
                'off_screen': f"{entry['gaze_off_screen_duration']:.1f}s",
                'alert': '' if entry['proctor_alert'] else '✓'
            })
        
        st.dataframe(
            timeline_data[-20:],
            use_container_width=True,
            hide_index=True
        )
        
        st.markdown("---")
        st.subheader("Session Summary")
        
        summary_cols = st.columns(len(percentages))
        for (state, pct), col in zip(sorted(percentages.items()), summary_cols):
            with col:
                emoji = {'focused': '', 'happy': '', 'confused': '', 'no_face': '', 'multiple_faces': ''}.get(state, '')
                st.metric(f"{emoji} {state.title()}", f"{pct:.1f}%")
        
        if st.button(" Reset Session"):
            st.session_state.pipeline.reset_session()
            st.rerun()
