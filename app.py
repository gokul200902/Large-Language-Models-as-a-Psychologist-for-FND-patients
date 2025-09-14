from flask import Flask, render_template, request, jsonify, session
import os
import uuid
from datetime import datetime
import threading
# Import your RAG-enabled chatbot class
from testingchatbot import FNDChatbotWithRAG  # Updated import

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this'

# Global chatbot instance
chatbot = None
is_loading = False
loading_error = None

def load_model():
    """Load the model in a separate thread"""
    global chatbot, is_loading, loading_error
    
    if is_loading or chatbot is not None:
        return
    
    is_loading = True
    loading_error = None
    
    try:
        MODEL_PATH = r"D:\MMU\Dissertation\LLM PROJECT\Development\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
        print("Loading your LLaMA model with RAG capabilities...")
        chatbot = FNDChatbotWithRAG(model_path=MODEL_PATH)  # Updated class
        print("Model and RAG system loaded successfully!")
    except Exception as e:
        loading_error = str(e)
        print(f"Failed to load model: {e}")
    finally:
        is_loading = False

@app.route('/')
def index():
    """Main page with the chat interface"""
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    
    if chatbot is None and not is_loading:
        thread = threading.Thread(target=load_model)
        thread.daemon = True
        thread.start()
    
    return render_template('chat.html', session_id=session['session_id'])

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages with RAG support"""
    global chatbot
    
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'error': 'Empty message'}), 400
        
        if chatbot is None:
            if is_loading:
                return jsonify({'error': 'Model and RAG system are still loading, please wait...'}), 503
            else:
                return jsonify({'error': 'Model failed to load. Please refresh and try again.'}), 500
        
        # Generate response using RAG-enabled chatbot
        response = chatbot.generate_response(user_message)
        
        # Check if it's a crisis response
        is_crisis = chatbot.detect_crisis(user_message)
        
        return jsonify({
            'response': response,
            'is_crisis': is_crisis,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'error': f'Error: {str(e)}',
            'is_crisis': False
        }), 500

@app.route('/api/health')
def health_check():
    """Check if the chatbot and RAG system are ready"""
    global chatbot, is_loading, loading_error
    
    if loading_error:
        return jsonify({
            'status': 'error',
            'error': loading_error,
            'model_loaded': False,
            'rag_enabled': False
        })
    elif is_loading:
        return jsonify({
            'status': 'loading',
            'model_loaded': False,
            'rag_enabled': False
        })
    elif chatbot is not None:
        # Get RAG system insights
        insights = chatbot.get_conversation_insights()
        return jsonify({
            'status': 'ready',
            'model_loaded': True,
            'rag_enabled': True,
            'rag_insights': insights
        })
    else:
        return jsonify({
            'status': 'not_started',
            'model_loaded': False,
            'rag_enabled': False
        })

@app.route('/api/insights')
def get_insights():
    """Get conversation insights from RAG system"""
    global chatbot
    
    if chatbot is None:
        return jsonify({'error': 'Chatbot not loaded'}), 503
    
    try:
        insights = chatbot.get_conversation_insights()
        return jsonify(insights)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting your FND Chatbot with RAG capabilities...")
    print("Features: Semantic memory, therapeutic knowledge retrieval")
    print("Open http://localhost:5000 in your browser")
    print("Your LLaMA model and RAG system will start loading automatically...")
    
    app.run(debug=True, host='127.0.0.1', port=5000)