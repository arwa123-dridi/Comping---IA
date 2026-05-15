# ============================================
# API FASTAPI - PRÉDICTION CHECKLIST CAMPING
# ============================================
# Remplacement performant de Flask par FastAPI
# Endpoints : POST /predict , GET /health , GET /
# ============================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
import numpy as np
import os
import traceback

# -------------------------
# 1. Définition des modèles de données (Pydantic)
# -------------------------

class ChecklistRequest(BaseModel):
    temperature: float = Field(..., example=25.5)
    precipitation: float = Field(..., example=2.3)
    wind_speed: float = Field(..., example=15.0)
    humidity: float = Field(..., example=65.0)
    difficulte: int = Field(..., ge=1, le=5, example=3)

class ChecklistResponse(BaseModel):
    success: bool
    checklist_item: Optional[str] = None
    confidence: Optional[float] = None
    details: Optional[str] = None
    alert_level: Optional[str] = None
    recommendations: Optional[List[str]] = None
    error: Optional[str] = None

# -------------------------
# 2. Initialisation de l'application FastAPI
# -------------------------

app = FastAPI(
    title="IA Checklist Camping API",
    description="Prédiction de la checklist de randonnée/camping basée sur les conditions météo et la difficulté.",
    version="1.0"
)

# CORS : autoriser Angular (4200) et Spring Boot (8087)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://localhost:8087"],
    allow_credentials=True,
    allow_methods=["*"],

    allow_headers=["*"],
)

# -------------------------
# 3. Chargement des modèles (identique à Flask)
# -------------------------

current_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(current_dir, 'model')

print("=" * 60)
print("🤖 DÉMARRAGE DE L'API IA CHECKLIST (FASTAPI)")
print("=" * 60)
print(f"\n📁 Chargement des modèles depuis: {model_dir}")

try:
    model = joblib.load(os.path.join(model_dir, 'checklist_model.pkl'))
    print("✅ Modèle RandomForest chargé")
    scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
    print("✅ Normaliseur (Scaler) chargé")
    label_encoder = joblib.load(os.path.join(model_dir, 'label_encoder.pkl'))
    print("✅ Encodeur (LabelEncoder) chargé")
    print("\n📊 Classes disponibles:")
    for i, classe in enumerate(label_encoder.classes_):
        print(f"   {i} → {classe}")
except Exception as e:
    print(f"\n❌ ERREUR lors du chargement des modèles: {e}")
    print("💡 Vérifiez que les fichiers .pkl sont bien dans le dossier 'model/'")
    raise RuntimeError("Impossible de démarrer l'API sans les modèles")

print("\n" + "=" * 60)
print("🚀 API FastAPI prête à recevoir des requêtes")
print("📡 Endpoint: POST http://localhost:5000/predict")
print("📚 Documentation interactive: http://localhost:5000/docs")
print("💚 Health check: GET http://localhost:5000/health")
print("=" * 60)

# -------------------------
# 4. Fonctions auxiliaires (inchangées)
# -------------------------

def get_details(item: str, data: dict) -> str:
    temp = data['temperature']
    pluie = data['precipitation']
    vent = data['wind_speed']
    details_map = {
        'vetement_chaud': f"🧥 Veste polaire épaisse, 🧤 Gants, 🧢 Bonnet (température {temp}°C)",
        'veste_chaude_imperm': f"🧥 Veste chaude imperméable (temp {temp}°C, pluie {pluie}mm)",
        'impermable_complet': f"☔ K-way + pantalon imperméable + guêtres (pluie: {pluie}mm)",
        'impermable_light': f"🌂 K-way léger (pluie modérée: {pluie}mm)",
        'alerte_vent_rouge': "🔴 ALERTE ROUGE - Vent extrême (>55km/h), reportez votre sortie !",
        'alerte_canicule': "🌡️ ALERTE CANICULE - Sortie déconseillée avant 18h. Eau: 4L minimum",
        'coupe_vent_renforce': f"💨 Veste coupe-vent renforcée (vent: {vent}km/h)",
        'coupe_vent': f"💨 Veste coupe-vent simple (vent: {vent}km/h)",
        'protection_solaire_extreme': "🧴 SPF50 toutes les 2h, 🧢 Chapeau large, 🕶️ Lunettes, 💧 3L eau",
        'protection_solaire': "🧴 Crème solaire SPF30, 🧢 Casquette, 💧 1.5L eau minimum",
        'equipement_securite': "🆘 Trousse secours complète, 📡 GPS/Balise, 🔦 Lampe frontale, 🧭 Boussole",
        'standard': "🎒 Sac à dos, 🥾 Chaussures de randonnée, 💧 1.5L eau, 🍎 Snacks"
    }
    return details_map.get(item, "Équipement standard recommandé")

def get_alert_level(data: dict) -> str:
    vent = data['wind_speed']
    temp = data['temperature']
    pluie = data['precipitation']
    if vent > 55 or temp > 40 or pluie > 30:
        return "🔴 ROUGE - Sortie déconseillée"
    elif vent > 40 or temp > 35 or pluie > 15:
        return "🟠 ORANGE - Prudence recommandée"
    elif vent > 25 or temp > 30 or pluie > 5:
        return "🟡 JAUNE - Vérifier équipement"
    return "🟢 VERT - Conditions favorables"

def get_recommendations(item: str, data: dict) -> List[str]:
    recommendations = []
    temp = data['temperature']
    pluie = data['precipitation']
    vent = data['wind_speed']
    diff = data['difficulte']

    if temp < 10:
        recommendations.append("❄️ Habillez-vous en plusieurs couches (technique de l'oignon)")
    if temp > 30:
        recommendations.append("💧 Buvez régulièrement (toutes les 30 minutes)")
    if temp > 35:
        recommendations.append("🌡️ Évitez l'effort entre 12h et 16h")
    if pluie > 5:
        recommendations.append("☔ Protégez votre sac avec une housse imperméable")
    if pluie > 15:
        recommendations.append("🌧️ Prévoyez des vêtements de rechange dans un sac étanche")
    if vent > 30:
        recommendations.append("🏔️ Évitez les zones exposées (crêtes, falaises)")
    if vent > 45:
        recommendations.append("⚠️ Tenez-vous éloigné des arbres et structures fragiles")
    if diff >= 4:
        recommendations.append("📱 Informez quelqu'un de votre itinéraire et de votre heure de retour")
        recommendations.append("📡 Emportez une batterie externe pour votre téléphone")
    if diff >= 5:
        recommendations.append("🧗‍♂️ Randonnée très difficile - Guide recommandé")
    if item == 'equipement_securite':
        recommendations.append("🩹 Vérifiez le contenu de votre trousse de secours")
        recommendations.append("🔋 Testez votre lampe frontale avant le départ")
    if item == 'protection_solaire_extreme':
        recommendations.append("🕶️ Portez des lunettes de soleil catégorie 3 ou 4")
        recommendations.append("🧴 Appliquez la crème solaire 30 minutes avant l'exposition")
    if len(recommendations) == 0:
        recommendations.append("✅ Bonne randonnée ! Conditions favorables")
    return recommendations

# -------------------------
# 5. Endpoints FastAPI
# -------------------------

@app.post("/predict", response_model=ChecklistResponse)
async def predict(request: ChecklistRequest):
    """
    Reçoit les données météo + difficulté, retourne la checklist recommandée.
    """
    try:
        data = request.dict()  # conversion en dict pour les fonctions auxiliaires

        # Préparer les features
        features = np.array([[
            data['temperature'],
            data['precipitation'],
            data['wind_speed'],
            data['humidity'],
            data['difficulte']
        ]])
        features_scaled = scaler.transform(features)
        prediction_encoded = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        confidence = float(max(probabilities))
        checklist_item = label_encoder.inverse_transform([prediction_encoded])[0]

        details = get_details(checklist_item, data)
        alert_level = get_alert_level(data)
        recommendations = get_recommendations(checklist_item, data)

        return ChecklistResponse(
            success=True,
            checklist_item=checklist_item,
            confidence=round(confidence, 3),
            details=details,
            alert_level=alert_level,
            recommendations=recommendations
        )
    except Exception as e:
        # FastAPI gère les erreurs proprement, mais on peut renvoyer une réponse structurée
        return ChecklistResponse(
            success=False,
            error=f"Erreur lors de la prédiction: {str(e)}"
        )

@app.get("/health")
async def health():
    """Vérification de l'état du service."""
    return {
        "status": "healthy",
        "model_loaded": True,
        "classes_available": list(label_encoder.classes_)
    }

@app.get("/")
async def root():
    """Page d'accueil informative."""
    return {
        "service": "IA Checklist Camping API (FastAPI)",
        "version": "1.0",
        "status": "running",
        "endpoints": {
            "POST /predict": "Faire une prédiction de checklist",
            "GET /health": "Vérifier l'état du service",
            "GET /": "Cette page d'information",
            "GET /docs": "Documentation interactive Swagger"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)