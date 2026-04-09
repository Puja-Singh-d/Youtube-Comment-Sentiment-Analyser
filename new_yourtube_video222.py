
# Import Libraries
import requests
import google.generativeai as genai
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
import re
import gradio as gr

#  API Keys Configuration

YOUTUBE_KEY = "AIzaSyDCO8pJ8yJzdEe7T0qwoiGc9_BDditgBFI" 
GEMINI_KEY = "AIzaSyAHB5855gxmwy1tiDQy61oltogk0aonmok"  

# Gemini API setup
genai.configure(api_key=GEMINI_KEY)
gemini_model = genai.GenerativeModel(model_name="models/gemini-1.5-flash")

# Extract Video ID from Link
def extract_video_id(link):
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11})", link)
    return match.group(1) if match else None

# Fetch Comments from YouTube
def fetch_comments(video_id, max_comments=100):
    comments = []
    url = f"https://www.googleapis.com/youtube/v3/commentThreads?key={YOUTUBE_KEY}&textFormat=plainText&part=snippet&videoId={video_id}&maxResults={max_comments}"
    response = requests.get(url)
    data = response.json()
    for item in data.get("items", []):
        comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
        comments.append(comment)
    return comments

#  Analyze Sentiment using VADER
def analyze_sentiment(comments):
    sia = SentimentIntensityAnalyzer()
    total = len(comments)
    pos, neu, neg = 0, 0, 0
    for comment in comments:
        score = sia.polarity_scores(comment)
        pos += score["pos"]
        neu += score["neu"]
        neg += score["neg"]
    avg_pos = round((pos / total) * 100, 2)
    avg_neu = round((neu / total) * 100, 2)
    avg_neg = round((neg / total) * 100, 2)

    if avg_pos > avg_neg and avg_pos > avg_neu:
        overall = "Positive"
    elif avg_neg > avg_pos and avg_neg > avg_neu:
        overall = "Negative"
    else:
        overall = "Neutral"

    return overall, avg_pos, avg_neu, avg_neg

# Gemini Summary Generation
def generate_summary_with_gemini(comments):
    try:
        prompt = "Here are some YouTube comments:\n\n"
        prompt += "\n".join(f"- {c}" for c in comments[:30])  
        prompt += "\n\nGive a one-liner summary about the overall tone of this video based on the comments."
        response = gemini_model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Gemini Error: {e}"

# Gradio Interface Function
def process_video_link(video_url):
    video_id = extract_video_id(video_url)

    if not video_id:
        return "❌ Invalid YouTube link.", "", "", "", "", ""

    comments = fetch_comments(video_id)
    if not comments:
        return "❌ No comments found or invalid video ID.", "", "", "", "", ""

    sentiment, pos, neu, neg = analyze_sentiment(comments)
    summary = generate_summary_with_gemini(comments)

    return (
        f"✅ Successfully analyzed {len(comments)} comments.",
        f"Overall Sentiment: {sentiment}",
        f"Positive: {pos}%",
        f"Neutral: {neu}%",
        f"Negative: {neg}%",
        f"Gemini Summary: {summary}"
    )

# Launch Gradio App
iface = gr.Interface(
    fn=process_video_link,
    inputs=gr.Textbox(label="Enter YouTube Video Link"),
    outputs=[
        gr.Textbox(label="Status"),
        gr.Textbox(label="Sentiment"),
        gr.Textbox(label="Positive %"),
        gr.Textbox(label="Neutral %"),
        gr.Textbox(label="Negative %"),
        gr.Textbox(label="Gemini Summary"),
    ],
    title="🎬 YouTube Comment Analyzer",
    description="Paste a YouTube video URL to analyze comment sentiment and get a smart Gemini summary.",
    allow_flagging="never",
)

if __name__ == "__main__":
    iface.launch()
