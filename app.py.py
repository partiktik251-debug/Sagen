import streamlit as st
import os
import json
import requests
import tempfile
import base64
import time
import uuid
import glob
import streamlit.components.v1 as components
from openai import OpenAI
from duckduckgo_search import DDGS
from moviepy.editor import ImageClip, AudioFileClip, concatenate_videoclips
from dotenv import load_dotenv
from audio_recorder_streamlit import audio_recorder

# Load Env
load_dotenv()

# --- CONFIG ---
st.set_page_config(page_title="SAgent: Unified AI", page_icon="🤖", layout="wide")

# --- STYLING ---
def local_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
            background-size: 400% 400%;
            animation: gradient 15s ease infinite;
        }
        @keyframes gradient {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        
        div.stChatMessage {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            padding: 1rem;
            margin-bottom: 0.5rem;
        }

        .stChatInputContainer {
            padding-bottom: 1rem;
        }
        .stTextInput, .stFileUploader {
            background: rgba(255, 255, 255, 0.8) !important;
            border-radius: 8px;
        }
        
        section[data-testid="stSidebar"] {
            background: rgba(0, 0, 0, 0.2);
            backdrop-filter: blur(20px);
        }
        
        h1, h2, h3 {
            color: white;
            text-shadow: 0 2px 4px rgba(0,0,0,0.3);
        }
        p, .stMarkdown {
            color: #f0f0f0;
        }

        /* Darker Button */
        div.stButton > button {
            background-color: rgba(0, 0, 0, 0.5);
            color: white;
            border: 1px solid rgba(255, 255, 255, 0.2);
            transition: background 0.3s;
        }
        div.stButton > button:hover {
            background-color: rgba(0, 0, 0, 0.7);
            border-color: rgba(255, 255, 255, 0.5);
            color: white;
        }
        
    </style>
    """, unsafe_allow_html=True)

local_css()

# --- SESSION MANAGEMENT ---
SESSION_DIR = "sessions"
if not os.path.exists(SESSION_DIR):
    os.makedirs(SESSION_DIR)

def get_all_sessions():
    """Returns list of (id, title, timestamp) sorted new to old"""
    files = glob.glob(os.path.join(SESSION_DIR, "*.json"))
    sessions = []
    for f in files:
        try:
            with open(f, "r") as json_file:
                data = json.load(json_file)
                # Use filename as ID, get title
                sid = os.path.basename(f).replace(".json", "")
                sessions.append({
                    "id": sid,
                    "title": data.get("title", "Untitled Chat"),
                    "timestamp": data.get("timestamp", 0)
                })
        except:
            pass
    return sorted(sessions, key=lambda x: x["timestamp"], reverse=True)

def load_session(session_id):
    """Loads a specific session"""
    path = os.path.join(SESSION_DIR, f"{session_id}.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
            return data.get("messages", [])
    return []

def save_session(session_id, messages):
    """Saves session. Generates title if new."""
    path = os.path.join(SESSION_DIR, f"{session_id}.json")
    
    # Determine title
    title = "New Chat"
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), list):
             # Try to find text content
             for part in m["content"]:
                 if part.get("type") == "text":
                     title = part["text"][:30] + "..."
                     break
        if title != "New Chat": break
        
    data = {
        "id": session_id,
        "title": title,
        "timestamp": time.time(),
        "messages": messages
    }
    with open(path, "w") as f:
        json.dump(data, f)

def new_session():
    new_id = str(uuid.uuid4())
    st.session_state.current_session_id = new_id
    st.session_state.messages = []
    # Force rerun to update UI
    st.rerun()

# --- TOOLS & LOGIC ---

class SAgent:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.system_prompt = """You are SAgent, a highly capable multi-modal AI assistant.
        You can:
        1. Chat normally.
        2. Generate Images (use 'generate_image' tool).
        3. Create Explainer Videos (use 'create_video' tool).
        4. Create 360-degree immersive scenes (use 'generate_360' tool).
        5. Analyze images (if user provides one).
        6. Speak.
        
        Always use the appropriate tool for the user's request.
        """
        
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "generate_image",
                    "description": "Generate a standard 2D image.",
                    "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_360",
                    "description": "Generate 360-degree panorama.",
                    "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "create_video",
                    "description": "Create a video about a topic.",
                    "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}
                }
            }
        ]

    def run_tool(self, tool_name, args, context_messages=None):
        if tool_name == "generate_image": return self._tool_generate_image(args["prompt"])
        elif tool_name == "generate_360": return self._tool_generate_360(args["prompt"])
        elif tool_name == "create_video": return self._tool_create_video(args["topic"], context_messages)
        return "Unknown tool"

    def _tool_generate_image(self, prompt):
        try:
            res = self.client.images.generate(model="dall-e-3", prompt=prompt, size="1024x1024", n=1)
            return res.data[0].url
        except Exception as e: return str(e)

    def _tool_generate_360(self, prompt):
        full_p = f"360 degree equirectangular panorama of {prompt}. High resolution, seamless, VR ready."
        try:
            res = self.client.images.generate(model="dall-e-3", prompt=full_p, size="1024x1024", n=1)
            return res.data[0].url
        except Exception as e: return str(e)

    def _tool_create_video(self, topic, context_messages):
        status_box = st.status(f"Creating video: {topic}...", expanded=True)
        try:
            user_image_path = None
            if context_messages:
                for msg in reversed(context_messages):
                    if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                        for part in msg["content"]:
                            if part.get("type") == "image_url":
                                d_url = part["image_url"]["url"]
                                if d_url.startswith("data:image"):
                                    _, encoded = d_url.split(",", 1)
                                    img_data = base64.b64decode(encoded)
                                    t_dir = tempfile.mkdtemp()
                                    user_image_path = os.path.join(t_dir, "ctx_img.jpg")
                                    with open(user_image_path, "wb") as f: f.write(img_data)
                                    break
                    if user_image_path: break

            status_box.write("Searching...")
            res = DDGS().text(keywords=topic, max_results=3)
            summary = "\n".join([f"{r['title']}: {r['body']}" for r in res])
            
            status_box.write("Scripting...")
            prompt = f"Topic: {topic}\nContext: {summary}\nUser Img: {bool(user_image_path)}\nJson: {{'scenes': [{{'narration': 'txt', 'image_prompt': 'desc', 'use_user_image': bool}}]}}"
            
            c_res = self.client.chat.completions.create(model="gpt-4o", messages=[{"role":"user","content":prompt}], response_format={"type":"json_object"})
            scenes = json.loads(c_res.choices[0].message.content)["scenes"]
            
            status_box.write("Generating...")
            clips = []
            temp_dir = tempfile.mkdtemp() if not user_image_path else os.path.dirname(user_image_path)
            
            for i, s in enumerate(scenes):
                a_path = os.path.join(temp_dir, f"audio_{i}.mp3")
                self.client.audio.speech.create(model="tts-1", voice="alloy", input=s["narration"]).stream_to_file(a_path)
                
                f_img = ""
                if s.get("use_user_image") and user_image_path: f_img = user_image_path
                else:
                    i_res = self.client.images.generate(model="dall-e-3", prompt=s["image_prompt"], size="1024x1024")
                    i_dat = requests.get(i_res.data[0].url).content
                    f_img = os.path.join(temp_dir, f"gen_{i}.jpg")
                    with open(f_img, "wb") as f: f.write(i_dat)
                
                aud = AudioFileClip(a_path)
                clips.append(ImageClip(f_img).set_duration(aud.duration).set_audio(aud))
            
            status_box.write("Assembling...")
            out = os.path.join(temp_dir, "out.mp4")
            concatenate_videoclips(clips, method="compose").write_videofile(out, fps=24, codec="libx264", audio_codec="aac", verbose=False, logger=None)
            
            status_box.update(label="Done!", state="complete", expanded=False)
            return out
        except Exception as e:
            status_box.update(label="Failed", state="error")
            return str(e)

    def chat(self, messages):
        if not messages or messages[0]["role"]!="system": messages.insert(0, {"role":"system", "content":self.system_prompt})
        try:
            res = self.client.chat.completions.create(model="gpt-4o", messages=messages, tools=self.tools, tool_choice="auto")
            msg = res.choices[0].message
            
            if msg.tool_calls:
                messages.append(msg.model_dump())
                for tc in msg.tool_calls:
                    fn = tc.function.name
                    args = json.loads(tc.function.arguments)
                    res_t = self.run_tool(fn, args, messages) if fn=="create_video" else self.run_tool(fn, args)
                    messages.append({"role":"tool", "tool_call_id":tc.id, "name":fn, "content":str(res_t)})
                
                fin = self.client.chat.completions.create(model="gpt-4o", messages=messages)
                return fin.choices[0].message.content
            return msg.content
        except Exception as e: return str(e)

# --- HELPERS ---
def render_360(url):
    code = f"""<!DOCTYPE html><html><head><link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/pannellum@2.5.6/build/pannellum.css"/><script type="text/javascript" src="https://cdn.jsdelivr.net/npm/pannellum@2.5.6/build/pannellum.js"></script><style>#p {{width:100%;height:400px;}}</style></head><body><div id="p"></div><script>pannellum.viewer('p', {{"type":"equirectangular","panorama":"{url}","autoLoad":true,"compass":true,"hfov":110}});</script></body></html>"""
    components.html(code, height=400)

def transcribe(path):
    with open(path, "rb") as f: return OpenAI(api_key=os.getenv("OPENAI_API_KEY")).audio.transcriptions.create(model="whisper-1", file=f).text

def tts(text):
    path = "res.mp3"
    OpenAI(api_key=os.getenv("OPENAI_API_KEY")).audio.speech.create(model="tts-1", voice="alloy", input=text).stream_to_file(path)
    return path

# --- INIT STATE ---
if "agent" not in st.session_state: st.session_state.agent = SAgent()
if "current_session_id" not in st.session_state: new_session()

# Load Check
if "messages" not in st.session_state:
    st.session_state.messages = load_session(st.session_state.current_session_id)

st.title("🤖 SAgent: Unified")

# --- SIDEBAR (Sessions) ---
with st.sidebar:
    st.header("Chats")
    if st.button("➕ New Chat", use_container_width=True):
        new_session()
    
    st.divider()
    
    sessions = get_all_sessions()
    for sess in sessions:
        label = f"{sess['title']}"
        # Highlight current
        if sess['id'] == st.session_state.current_session_id:
            label = f"🟢 {label}"
            
        if st.button(label, key=sess['id'], use_container_width=True):
            st.session_state.current_session_id = sess['id']
            st.session_state.messages = load_session(sess['id'])
            st.rerun()

# --- MAIN UI ---
with st.container():
    c1, c2 = st.columns([0.8, 0.2])
    with c1: txt = st.chat_input("Ask me anything...")
    with c2: aud = audio_recorder(text="", icon_size="2x", key="rec")
    with st.expander("Upload Image"): img = st.file_uploader("Img", type=["jpg","png"])

inp_tx = ""
voc = False
if aud:
    with open("tmp.wav", "wb") as f: f.write(aud)
    inp_tx = transcribe("tmp.wav")
    voc = True
if txt: inp_tx = txt

if inp_tx:
    u_msg = {"role":"user", "content":[{"type":"text", "text":inp_tx}]}
    if img:
        b64 = base64.b64encode(img.getvalue()).decode()
        u_msg["content"].append({"type":"image_url", "image_url":{"url":f"data:image/jpeg;base64,{b64}"}})
    
    st.session_state.messages.append(u_msg)
    save_session(st.session_state.current_session_id, st.session_state.messages) # Autosave
    
    with st.spinner("Think..."):
        r_tx = st.session_state.agent.chat(st.session_state.messages)
        st.session_state.messages.append({"role":"assistant", "content":r_tx})
        save_session(st.session_state.current_session_id, st.session_state.messages) # Autosave
        
        if voc:
            sp = tts(r_tx)
            st.audio(sp, autoplay=True)
    st.rerun()

# Render
for m in st.session_state.messages:
    r = m.get("role")
    c = m.get("content")
    if r=="user":
        with st.chat_message("user"):
            if isinstance(c, list):
                for i in c:
                    if i["type"]=="text": st.write(i["text"])
                    if i["type"]=="image_url": st.write("[Img]")
            else: st.write(c)
    elif r=="assistant":
        with st.chat_message("assistant"): st.write(c)
    elif r=="tool":
        nm = m.get("name")
        if nm=="generate_image":
            with st.chat_message("assistant"): st.image(c, caption="Art")
        elif nm=="create_video":
            with st.chat_message("assistant"):
                if os.path.exists(c): st.video(c)
                else: st.error("Video missing")
        elif nm=="generate_360":
            with st.chat_message("assistant"): render_360(c)
