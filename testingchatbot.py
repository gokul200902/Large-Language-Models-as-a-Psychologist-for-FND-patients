import os
import json
import datetime
import numpy as np
from pathlib import Path
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
import faiss
from typing import List, Dict, Tuple
import pickle

class RAGMemorySystem:
    """RAG-based memory system for therapeutic conversations"""
    
    def __init__(self, embedding_model_name="all-MiniLM-L6-v2", vector_dim=384):
        # Initialize sentence transformer for embeddings
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.vector_dim = vector_dim
        
        # Initialize FAISS index for semantic search
        self.index = faiss.IndexFlatIP(vector_dim)  # Inner product for similarity
        
        # Storage for conversations and metadata
        self.conversations = []
        self.conversation_metadata = []
        
        # Therapeutic knowledge base paths
        self.knowledge_base_path = "therapeutic_knowledge.json"
        self.memory_index_path = "memory_index.faiss"
        self.conversations_path = "conversations.pkl"
        
        # Load existing data
        self.load_therapeutic_knowledge()
        self.load_memory_index()
    
    def load_therapeutic_knowledge(self):
        """Load CBT and FND-specific therapeutic knowledge"""
        # Create therapeutic knowledge base if it doesn't exist
        if not os.path.exists(self.knowledge_base_path):
            therapeutic_knowledge = {
                "cbt_techniques": [
                    "Cognitive restructuring helps identify and challenge negative thought patterns",
                    "Behavioral activation involves engaging in meaningful activities to improve mood",
                    "Thought records help track the connection between thoughts, feelings, and behaviors",
                    "Grounding techniques can help manage anxiety and panic symptoms",
                    "Progressive muscle relaxation reduces physical tension and stress"
                ],
                "fnd_specific": [
                    "FND symptoms are real and not 'all in your head'",
                    "Stress reduction techniques can help manage FND symptoms",
                    "Pacing activities can prevent symptom flare-ups",
                    "Understanding triggers helps in symptom management",
                    "Recovery from FND is possible with proper support and techniques"
                ],
                "validation_responses": [
                    "Your feelings are completely valid and understandable",
                    "It's normal to feel overwhelmed when dealing with these challenges",
                    "You're showing strength by seeking support and talking about this",
                    "Many people with FND experience similar thoughts and feelings"
                ],
                "coping_strategies": [
                    "Deep breathing exercises can help manage immediate anxiety",
                    "Setting small, achievable daily goals builds confidence",
                    "Mindfulness meditation helps stay present and reduce worry",
                    "Gentle exercise like walking can improve both mood and symptoms"
                ]
            }
            
            with open(self.knowledge_base_path, 'w') as f:
                json.dump(therapeutic_knowledge, f, indent=2)
        
        # Load and index therapeutic knowledge
        with open(self.knowledge_base_path, 'r') as f:
            self.therapeutic_knowledge = json.load(f)
        
        # Create embeddings for therapeutic knowledge
        self.index_therapeutic_knowledge()
    
    def index_therapeutic_knowledge(self):
        """Create embeddings for therapeutic knowledge base"""
        all_knowledge = []
        knowledge_categories = []
        
        for category, items in self.therapeutic_knowledge.items():
            for item in items:
                all_knowledge.append(item)
                knowledge_categories.append(category)
        
        # Generate embeddings
        if all_knowledge:
            knowledge_embeddings = self.embedding_model.encode(all_knowledge)
            knowledge_embeddings = knowledge_embeddings.astype('float32')
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(knowledge_embeddings)
            
            # Add to index
            self.index.add(knowledge_embeddings)
            
            # Store metadata
            for i, (knowledge, category) in enumerate(zip(all_knowledge, knowledge_categories)):
                self.conversations.append(knowledge)
                self.conversation_metadata.append({
                    'type': 'therapeutic_knowledge',
                    'category': category,
                    'timestamp': datetime.datetime.now().isoformat(),
                    'index_id': i
                })
    
    def add_conversation_exchange(self, user_input: str, bot_response: str, session_id: str):
        """Add a conversation exchange to the RAG memory"""
        # Create conversation context
        conversation_text = f"User: {user_input}\nAssistant: {bot_response}"
        
        # Generate embedding
        embedding = self.embedding_model.encode([conversation_text])
        embedding = embedding.astype('float32')
        faiss.normalize_L2(embedding)
        
        # Add to index
        current_index = len(self.conversations)
        self.index.add(embedding)
        
        # Store conversation and metadata
        self.conversations.append(conversation_text)
        self.conversation_metadata.append({
            'type': 'conversation',
            'user_input': user_input,
            'bot_response': bot_response,
            'session_id': session_id,
            'timestamp': datetime.datetime.now().isoformat(),
            'index_id': current_index
        })
        
        # Save periodically
        if len(self.conversations) % 5 == 0:
            self.save_memory_index()
    
    def retrieve_relevant_context(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve most relevant conversations and knowledge for a query"""
        if len(self.conversations) == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        query_embedding = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding)
        
        # Search for similar content
        similarities, indices = self.index.search(query_embedding, min(top_k, len(self.conversations)))
        
        relevant_contexts = []
        for similarity, idx in zip(similarities[0], indices[0]):
            if idx < len(self.conversation_metadata) and similarity > 0.3:  # Similarity threshold
                metadata = self.conversation_metadata[idx].copy()
                metadata['content'] = self.conversations[idx]
                metadata['similarity'] = float(similarity)
                relevant_contexts.append(metadata)
        
        # Sort by similarity and recency
        relevant_contexts.sort(key=lambda x: (x['similarity'], x['timestamp']), reverse=True)
        
        return relevant_contexts
    
    def save_memory_index(self):
        """Save the memory index and conversations to disk"""
        try:
            # Save FAISS index
            faiss.write_index(self.index, self.memory_index_path)
            
            # Save conversations and metadata
            with open(self.conversations_path, 'wb') as f:
                pickle.dump({
                    'conversations': self.conversations,
                    'metadata': self.conversation_metadata
                }, f)
        except Exception as e:
            print(f"Warning: Could not save memory index - {e}")
    
    def load_memory_index(self):
        """Load existing memory index and conversations"""
        try:
            if os.path.exists(self.memory_index_path) and os.path.exists(self.conversations_path):
                # Load FAISS index
                self.index = faiss.read_index(self.memory_index_path)
                
                # Load conversations and metadata
                with open(self.conversations_path, 'rb') as f:
                    data = pickle.load(f)
                    self.conversations = data['conversations']
                    self.conversation_metadata = data['metadata']
        except Exception as e:
            print(f"Warning: Could not load existing memory index - {e}")


class FNDChatbotWithRAG:
    def __init__(self, model_path, memory_file="chat_memory.json"):
        self.model_path = model_path
        self.memory_file = memory_file
        self.session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Initialize RAG memory system
        print("🔍 Initializing RAG memory system...")
        self.rag_memory = RAGMemorySystem()
        
        # Validate model path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Initialize LLM with optimized settings
        try:
            print("📄 Loading LLaMA model... This may take a moment.")
            self.llm = Llama(
                model_path=model_path,
                n_ctx=3072,  # Increased for RAG context
                n_threads=4,
                verbose=False
            )
            print("✅ Model loaded successfully!")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
        
        # Enhanced system prompt for RAG
        self.system_prompt = """### System:
You are a supportive psychological assistant specialized in helping individuals with Functional Neurological Disorder (FND). You use evidence-based techniques from Cognitive Behavioral Therapy (CBT) and have access to relevant therapeutic knowledge and conversation history.

Your responses should:
- Draw from relevant therapeutic knowledge and previous conversations when appropriate
- Use CBT techniques like cognitive restructuring, behavioral activation, and thought challenging
- Validate the user's experiences and feelings
- Provide practical coping strategies
- Always be empathetic, non-judgmental, and encouraging

IMPORTANT SAFETY GUIDELINES:
- You are NOT a licensed therapist and do NOT provide medical advice
- Always encourage users to seek professional support when needed
- If someone mentions self-harm or crisis, immediately provide emergency resources

CRISIS RESOURCES:
- Emergency: Call 999 (UK) or your local emergency number
- Samaritans: 116 123 (free, 24/7)
- Crisis Text Line: Text SHOUT to 85258

When using retrieved context, integrate it naturally into your responses rather than explicitly mentioning "based on previous conversations" unless it adds therapeutic value.
"""

        # Crisis keywords for safety monitoring
        self.crisis_keywords = [
            'suicide', 'kill myself', 'end it all', 'can\'t go on', 
            'self harm', 'hurt myself', 'die', 'hopeless', 'no point'
        ]
    
    def detect_crisis(self, text):
        """Enhanced crisis detection"""
        text_lower = text.lower()
        return any(keyword in text_lower for keyword in self.crisis_keywords)
    
    def get_crisis_response(self):
        return """I'm very concerned about what you've shared. Your safety is the most important thing right now.

🚨 IMMEDIATE SUPPORT:
EMERGENCY: 999
Samaritans: 116 123 (free, 24/7)
Text SHOUT to 85258

Please reach out to one of these services right now. You don't have to go through this alone.

Would you like to talk about what's making you feel this way, or would you prefer I help you find local professional support?"""
    
    def build_rag_context(self, user_input: str, max_context_length: int = 1000) -> str:
        """Build context from RAG retrieval for the current query"""
        # Retrieve relevant context
        relevant_contexts = self.rag_memory.retrieve_relevant_context(user_input, top_k=3)
        
        if not relevant_contexts:
            return ""
        
        context_parts = []
        current_length = 0
        
        for context in relevant_contexts:
            content = context['content']
            context_type = context['type']
            
            # Format context based on type
            if context_type == 'therapeutic_knowledge':
                context_text = f"Therapeutic insight: {content}"
            else:
                context_text = f"Previous conversation: {content}"
            
            # Check length limit
            if current_length + len(context_text) > max_context_length:
                break
            
            context_parts.append(context_text)
            current_length += len(context_text)
        
        if context_parts:
            return "Relevant context:\n" + "\n".join(context_parts) + "\n\n"
        return ""
    
    def generate_response(self, user_input):
        try:
            # Check for crisis indicators
            if self.detect_crisis(user_input):
                response = self.get_crisis_response()
                # Still save to memory for continuity
                self.save_to_memory(user_input, response)
                self.rag_memory.add_conversation_exchange(user_input, response, self.session_id)
                return response
            
            # Build RAG context
            rag_context = self.build_rag_context(user_input)
            
            # Create full prompt with RAG context
            full_prompt = (
                f"{self.system_prompt}\n\n"
                f"{rag_context}"
                f"### User:\n{user_input}\n### Assistant:\n"
            )
            
            # Generate response with improved parameters
            response = self.llm(
                full_prompt,
                max_tokens=500,
                stop=["### User:", "### System:", "###", "User:", "Assistant:"],
                temperature=0.7,
                top_p=0.9,
                repeat_penalty=1.1
            )
            
            reply = response["choices"][0]["text"].strip()
            
            # Validate response quality
            if len(reply) < 10:
                reply = "I'm here to listen and support you. Could you tell me more about what's on your mind today?"
            
            # Save to both memory systems
            self.save_to_memory(user_input, reply)
            self.rag_memory.add_conversation_exchange(user_input, reply, self.session_id)
            
            return reply
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return "I apologize, but I'm having trouble processing your message right now. Could you please try rephrasing?"
    
    def save_to_memory(self, user_text, bot_text):
        """Keep the original JSON memory system for compatibility"""
        try:
            if os.path.exists(self.memory_file):
                with open(self.memory_file, 'r', encoding='utf-8') as file:
                    data = json.load(file)
            else:
                data = {'exchanges': [], 'sessions': {}}
            
            exchange = {
                'timestamp': datetime.datetime.now().isoformat(),
                'session_id': self.session_id,
                'user': user_text,
                'assistant': bot_text
            }
            
            data['exchanges'].append(exchange)
            
            # Keep only last 50 exchanges
            if len(data['exchanges']) > 50:
                data['exchanges'] = data['exchanges'][-50:]
            
            with open(self.memory_file, 'w', encoding='utf-8') as file:
                json.dump(data, file, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"Warning: Could not save to JSON memory - {e}")
    
    def get_conversation_insights(self) -> Dict:
        """Get insights about the conversation for evaluation"""
        if not self.rag_memory.conversation_metadata:
            return {"total_exchanges": 0}
        
        # Filter conversation exchanges (not therapeutic knowledge)
        conversations = [m for m in self.rag_memory.conversation_metadata if m['type'] == 'conversation']
        
        insights = {
            "total_exchanges": len(conversations),
            "session_id": self.session_id,
            "therapeutic_knowledge_available": len([m for m in self.rag_memory.conversation_metadata if m['type'] == 'therapeutic_knowledge']),
            "memory_index_size": len(self.rag_memory.conversations)
        }
        
        return insights
    
    def run_chat(self):
        print("FND Psychological Support Chatbot with RAG")
        print("Enhanced with semantic memory and therapeutic knowledge")
        print("I'm here to listen and provide support using evidence-based techniques.")
        print("Remember: I'm not a replacement for professional therapy.")
        print("Type 'exit', 'quit', or 'bye' to end our conversation.")
        print("In crisis? Call 999 or Samaritans: 116 123")
        print("-"*60 + "\n")
        
        conversation_count = 0
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
                    insights = self.get_conversation_insights()
                    print(f"\nChatbot: Thank you for sharing with me today.")
                    print(f"   We had {insights['total_exchanges']} meaningful exchanges.")
                    print("   Remember, seeking support is a sign of strength.")
                    print("   Take care of yourself. You're not alone in this journey.")
                    
                    # Save final state
                    self.rag_memory.save_memory_index()
                    break
                
                if not user_input:
                    print("Chatbot: I'm here when you're ready to talk.")
                    continue
                
                print("\nChatbot: ", end="")
                response = self.generate_response(user_input)
                print(f"{response}\n")
                
                conversation_count += 1
                
                # Periodic insights
                if conversation_count % 5 == 0:
                    insights = self.get_conversation_insights()
                    print(f"[System: Memory contains {insights['memory_index_size']} indexed items]")
                
            except KeyboardInterrupt:
                print("\n\nGoodbye! Your conversation has been saved for continuity.")
                self.rag_memory.save_memory_index()
                break
            except Exception as e:
                print(f"\nAn unexpected error occurred: {e}")
                print("Let's try to continue our conversation...")

def main():
    MODEL_PATH = r"D:\MMU\Dissertation\LLM PROJECT\Development\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    
    try:
        chatbot = FNDChatbotWithRAG(model_path=MODEL_PATH)
        chatbot.run_chat()
    except FileNotFoundError as e:
        print(f"{e}")
        print("💡 Please check your model path and ensure the file exists.")
    except Exception as e:
        print(f"Failed to start chatbot: {e}")
        print("Please check your setup and try again.")

if __name__ == "__main__":
    main()