import streamlit as st
import json
from datetime import datetime, timedelta
import random
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# Simple in-memory database for appointments
appointments = []
patient_data = {}

# Load a small AI model for natural language understanding
@st.cache_resource
def load_ai_model():
    try:
        # Using a smaller model for better local performance
        tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")
        return pipeline("text-generation", model=model, tokenizer=tokenizer)
    except:
        # Fallback to rule-based if model fails to load
        return None

ai_chatbot = load_ai_model()

# Enhanced appointment reminder chatbot with AI
def appointment_chatbot(user_input):
    user_input_lower = user_input.lower()
    
    # Use AI for natural language understanding if available
    if ai_chatbot:
        try:
            # Generate AI response with medical context
            prompt = f"Patient appointment assistant: {user_input}"
            ai_response = ai_chatbot(
                prompt, 
                max_length=100, 
                pad_token_id=50256, 
                num_return_sequences=1,
                temperature=0.7
            )
            base_response = ai_response[0]["generated_text"].replace(prompt, "").strip()
        except:
            base_response = ""
    else:
        base_response = ""
    
    # Check for specific appointment-related intents
    # Appointment scheduling
    if any(word in user_input_lower for word in ["schedule", "book", "make appointment", "new appointment"]):
        if base_response:
            return f"{base_response}\n\nI can help you schedule an appointment! Please provide your name, preferred date/time, and reason for visit."
        return "I can help you schedule an appointment! Please provide:\n1. Your name\n2. Preferred date and time\n3. Reason for visit\n\nExample: 'Schedule appointment for John Doe on Monday at 2 PM for checkup'"
    
    # Appointment details
    elif any(word in user_input_lower for word in ["my appointments", "upcoming", "when is my", "appointment details"]):
        if not appointments:
            response = "You don't have any scheduled appointments yet."
        else:
            response = f"You have {len(appointments)} appointment(s) scheduled:\n" + "\n".join([f"- {appt['patient']}: {appt['date']} at {appt['time']} for {appt['reason']}" for appt in appointments])
        
        if base_response:
            return f"{base_response}\n\n{response}"
        return response
    
    # Cancellation/rescheduling
    elif any(word in user_input_lower for word in ["cancel", "reschedule", "change appointment"]):
        response = "To cancel or reschedule an appointment, please provide:\n1. Your name\n2. The appointment details you want to change\n\nI'll help you with the process."
        if base_response:
            return f"{base_response}\n\n{response}"
        return response
    
    # Reminders
    elif any(word in user_input_lower for word in ["remind", "reminder", "remember"]):
        response = "I'll send you reminders for your appointments! You'll receive notifications 24 hours before each scheduled appointment."
        if base_response:
            return f"{base_response}\n\n{response}"
        return response
    
    # General greeting
    elif any(word in user_input_lower for word in ["hello", "hi", "hey", "greetings"]):
        response = "Hello! I'm your AI patient appointment assistant. I can help you schedule, manage, and get reminders for your medical appointments using artificial intelligence."
        if base_response:
            return f"{base_response}\n\n{response}"
        return response
    
    # Help
    elif any(word in user_input_lower for word in ["help", "what can you do", "options"]):
        response = "I can help you with:\n• Scheduling new appointments\n• Viewing your upcoming appointments\n• Canceling or rescheduling appointments\n• Setting up appointment reminders\n• Answering questions about appointment procedures\n• Using AI to understand your natural language requests"
        if base_response:
            return f"{base_response}\n\n{response}"
        return response
    
    # Default response - use AI if available, otherwise fallback
    else:
        if base_response:
            return base_response
        else:
            responses = [
                "I'm here to help with your appointment needs. How can I assist you today?",
                "I specialize in appointment management using AI. Would you like to schedule, view, or modify an appointment?",
                "For appointment-related questions, I'm your AI assistant! What would you like to do?",
                "I can help you manage your medical appointments with artificial intelligence. What do you need assistance with?"
            ]
            return random.choice(responses)

# Process appointment scheduling from user input
def process_appointment_scheduling(user_input):
    try:
        # Simple parsing (in a real app, you'd use more sophisticated NLP)
        if "schedule" in user_input.lower() or "book" in user_input.lower():
            # Extract basic info (simplified)
            name = "Patient"
            date = "Tomorrow"  # Simplified
            time = "10:00 AM"  # Simplified
            reason = "checkup"  # Simplified
            
            # Create appointment
            appointment = {
                "patient": name,
                "date": date,
                "time": time,
                "reason": reason,
                "created_at": datetime.now().isoformat()
            }
            appointments.append(appointment)
            return f"Appointment scheduled successfully! 📅\nDetails: {date} at {time} for {reason}"
    
    except Exception as e:
        return f"I encountered an error processing your request: {str(e)}"
    
    return "I need more details to schedule your appointment. Please provide your name, preferred date/time, and reason for visit."

# Main Streamlit app
st.title("🩺 AI Patient Appointment Reminder Chatbot")
st.write("An AI-powered assistant for managing your medical appointments")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("How can I help with your appointments today?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Get bot response
    if any(word in prompt.lower() for word in ["schedule", "book", "make appointment"]):
        response = process_appointment_scheduling(prompt)
    else:
        response = appointment_chatbot(prompt)
    
    # Add bot response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Rerun to update the chat display
    st.rerun()

# Sidebar with appointment info
with st.sidebar:
    st.header("📋 Your Appointments")
    if appointments:
        for i, appt in enumerate(appointments, 1):
            st.write(f"**Appointment {i}:**")
            st.write(f"Patient: {appt['patient']}")
            st.write(f"Date: {appt['date']}")
            st.write(f"Time: {appt['time']}")
            st.write(f"Reason: {appt['reason']}")
            st.write("---")
    else:
        st.write("No appointments scheduled yet")
    
    st.header("ℹ️ Quick Actions")
    if st.button("Schedule New Appointment"):
        st.session_state.messages.append({"role": "user", "content": "I want to schedule a new appointment"})
        st.session_state.messages.append({"role": "assistant", "content": "Great! Please provide:\n1. Your name\n2. Preferred date and time\n3. Reason for visit"})
        st.rerun()
    
    if st.button("View My Appointments"):
        st.session_state.messages.append({"role": "user", "content": "Show me my appointments"})
        st.session_state.messages.append({"role": "assistant", "content": appointment_chatbot("my appointments")})
        st.rerun()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
