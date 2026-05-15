from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Charger le modèle et les encoders
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

# ─────────────────────────────────────────
# Encoder une valeur texte
# ─────────────────────────────────────────
def encode_value(col, value):
    try:
        if value is None or value == "":
            return 0
        return encoders[col].transform([value])[0]
    except:
        return 0

# ─────────────────────────────────────────
# Calculer tranche_age depuis l'age
# ─────────────────────────────────────────
def get_tranche_age(age):
    if age < 13:
        return "enfant"
    elif age < 18:
        return "ado"
    elif age < 60:
        return "adulte"
    else:
        return "senior"

# ─────────────────────────────────────────
# Endpoint de recommandation
# ─────────────────────────────────────────
@app.route('/api/recommend', methods=['POST'])
def recommend():
    data = request.json
    user = data['user']
    events = data['events']
    results = []

    for event in events:
        features = {
            'user_age'          : user['age'],
            'user_budget'       : user['budget'],
            'user_localisation' : encode_value('user_localisation', user['localisation']),
            'user_saison'       : encode_value('user_saison', user['saison']),
            'user_meteo'        : encode_value('user_meteo', user['meteo']),
            'user_niveau'       : encode_value('user_niveau', user['niveauExperience']),
            'user_tranche_age'  : encode_value('user_tranche_age', get_tranche_age(user['age'])),
            'event_prix'        : event['prix'],
            'event_lieu'        : encode_value('event_lieu', event['lieu']),
            'event_categorie'   : encode_value('event_categorie', event['categorie']),
            'event_niveau'      : encode_value('event_niveau', event.get('niveauDifficulte', 'debutant')),
            'event_tranche_age' : encode_value('event_tranche_age', event.get('trancheAge', 'tous')),
            'event_saison'      : encode_value('event_saison', event.get('saison', 'ete')),
            'event_duree_heures': event.get('dureeEnHeures', 2),
            'event_meteo'       : encode_value('event_meteo', event.get('meteoRecommandee', 'ensoleille')),
        }

        df_features = pd.DataFrame([features])
        score = model.predict_proba(df_features)[0][1]
        label = model.predict(df_features)[0]

        if label == 1:
            results.append({
                'idEvent'   : event['idEvent'],
                'titre'     : event['titre'],
                'lieu'      : event['lieu'],
                'prix'      : event['prix'],
                'scoreMatch': round(float(score), 2),
                'raison'    : f"Compatible à {round(score*100)}% avec votre profil"
            })

    results.sort(key=lambda x: x['scoreMatch'], reverse=True)
    return jsonify({'recommendations': results})

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)