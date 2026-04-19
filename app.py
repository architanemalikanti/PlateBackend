import os
import json
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from google import genai
from sklearn.metrics.pairwise import cosine_similarity
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)
app.config["JWT_SECRET_KEY"] = os.getenv("JWT_SECRET_KEY", "change-me")
jwt = JWTManager(app)

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
PLACES_KEY = os.getenv("PLACES_API_KEY")

gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def embed(text):
    res = gemini.models.embed_content(model="text-embedding-004", contents=text)
    return res.embeddings[0].values


@app.route("/signup", methods=["POST"])
def signup():
    data = request.json

    # Step 1: turn their prefs into a sentence and embed it
    pref_text = f"{data['dietary_restrictions']}, loves {data['cuisine_preferences']}, budget level {data['budget']}"
    vec = embed(pref_text)

    # Step 2: store in Supabase
    result = supabase.table("users").insert({
        "name": data["name"],
        "dietary_restrictions": data["dietary_restrictions"],
        "cuisine_preferences": data["cuisine_preferences"],
        "budget": data["budget"],
        "dinner_time": data["dinner_time"],
        "preference_embedding": vec
    }).execute()

    return jsonify({"user_id": result.data[0]["id"]})


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.json

    # Step 1: pull user + their embedding from Supabase
    user = supabase.table("users").select("*").eq("id", data["user_id"]).single().execute().data
    user_vec = user["preference_embedding"]

    # Step 2: call Google Places — nearby open restaurants
    places_res = requests.get("https://maps.googleapis.com/maps/api/place/nearbysearch/json", params={
        "location": f"{data['latitude']},{data['longitude']}",
        "radius": 1500,
        "type": "restaurant",
        "opennow": True,
        "maxprice": user["budget"],
        "key": PLACES_KEY
    }).json()
    restaurants = places_res["results"]

    # Step 3: embed each restaurant and find best match
    restaurant_vecs = []
    for r in restaurants:
        text = f"{r['name']}, {' '.join(r.get('types', []))}, price level {r.get('price_level', 2)}"
        restaurant_vecs.append(embed(text))

    scores = cosine_similarity([user_vec], restaurant_vecs)[0]
    best = restaurants[scores.argmax()]

    # Step 4: ask Gemini for dish + keywords
    prompt = f"""
    Restaurant: {best['name']}
    Types: {best.get('types')}
    Price level: {best.get('price_level')}
    User dietary needs: {user['dietary_restrictions']}

    Return JSON only, no markdown:
    {{
        "dish": "one suggested dish",
        "price": "estimated price range for that dish e.g. $12-16",
        "keywords": ["2-4 short phrases for why this fits the user"]
    }}
    """
    gemini_res = gemini.models.generate_content(model="gemini-2.0-flash", contents=prompt)
    card = json.loads(gemini_res.text)

    # Step 5: build maps URL
    address = best.get("vicinity", "")
    maps_url = f"https://maps.apple.com/?daddr={address.replace(' ', '+')}"

    return jsonify({
        "restaurant_name": best["name"],
        "dish": card["dish"],
        "price": card["price"],
        "keywords": card["keywords"],
        "address": address,
        "maps_url": maps_url
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
