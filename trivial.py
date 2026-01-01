# trivial.py
import os
import json
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from openai import OpenAI

# -----------------------------
# 1️⃣ API Key OpenAI
# -----------------------------
api_key = os.getenv("OPENAI_API_KEY")
if api_key is None:
    raise ValueError("L'API Key OpenAI n'est pas définie. Utilise setx OPENAI_API_KEY ...")

client = OpenAI(api_key=api_key)

# -----------------------------
# 2️⃣ Charger le corpus JSON
# -----------------------------
with open("corpus_agri.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)
print(f"Corpus chargé avec {len(corpus)} documents.")

# -----------------------------
# 3️⃣ Définition du modèle MultiTaskResNet50
# -----------------------------
class MultiTaskResNet50(nn.Module):
    def __init__(self, num_plants, num_diseases, pretrained=True):
        super().__init__()
        from torchvision.models import resnet50
        self.backbone = resnet50(weights=None if not pretrained else "DEFAULT")
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.plant_head = nn.Linear(in_features, num_plants)
        self.disease_head = nn.Linear(in_features, num_diseases)

    def forward(self, x):
        features = self.backbone(x)
        plant_logits = self.plant_head(features)
        disease_logits = self.disease_head(features)
        return plant_logits, disease_logits

# -----------------------------
# 4️⃣ Initialiser le modèle
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_PLANTS_CHECKPOINT = 5
NUM_DISEASES_CHECKPOINT = 7

print("=== Chargement du modèle MultiTaskResNet50 ===")
classifier = MultiTaskResNet50(
    num_plants=NUM_PLANTS_CHECKPOINT,
    num_diseases=NUM_DISEASES_CHECKPOINT,
    pretrained=False
).to(device)

state = torch.load("plant-disease-model.pth", map_location=device)

# Charger seulement le backbone pour éviter mismatch têtes
filtered_state = {k.replace("backbone.", ""): v for k, v in state.items() if k.startswith("backbone")}
missing, unexpected = classifier.backbone.load_state_dict(filtered_state, strict=False)
print("✅ Backbone chargé")
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

classifier.eval()

# -----------------------------
# 5️⃣ Préparation des transformations d'image
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -----------------------------
# 6️⃣ Fonctions RAG
# -----------------------------
def search_corpus(label_pred):
    """Cherche le document correspondant dans le corpus."""
    matches = [doc for doc in corpus if doc["id"] == label_pred]
    if not matches:
        print("Aucun document correspondant trouvé dans le corpus.")
        return None
    return matches[0]

def generate_recommendation(label_pred):
    """Génère une recommandation agronomique via l'API OpenAI."""
    doc = search_corpus(label_pred)
    if doc is None:
        return "Aucune recommandation disponible pour ce label."
    
    prompt = f"""
    Tu es un expert en agronomie.
    Donne des recommandations agronomiques détaillées pour la plante '{doc['plante']}' et la maladie '{doc['maladie']}'.
    Utilise toutes les informations suivantes : {doc['content']}
    """
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500
    )
    
    return response.choices[0].message.content

# -----------------------------
# 7️⃣ Fonction de prédiction
# -----------------------------
def predict_image(image_path):
    """Prédit le label final correspondant au corpus."""
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        plant_logits, disease_logits = classifier(img_tensor)
    
    plant_idx = torch.argmax(plant_logits, dim=1).item()
    disease_idx = torch.argmax(disease_logits, dim=1).item()
    
    # Ici on crée directement le label au format attendu par le JSON
    # Exemple: "apple_cedar_apple_rust"
    # On définit un mapping adapté à ton JSON
    plant_names = ["apple", "corn", "grape", "peach", "cherry", "orange", "blueberry", "tomato", "potato"]
    disease_names = [
        "apple_scab", "black_rot", "cedar_apple_rust", "healthy",
        "common_rust", "northern_leaf_blight", "cercospora_leaf_spot",
        "powdery_mildew", "leaf_blight", "bacterial_spot", "esca",
        "haunglongbing"
    ]
    
    # Faire attention aux indices supérieurs au mapping
    plant_name = plant_names[plant_idx] if plant_idx < len(plant_names) else f"plant{plant_idx}"
    disease_name = disease_names[disease_idx] if disease_idx < len(disease_names) else f"disease{disease_idx}"
    
    label_pred = f"{plant_name}_{disease_name}"
    return label_pred

# -----------------------------
# 8️⃣ Exemple d'utilisation
# -----------------------------
if __name__ == "__main__":
    image_path = "test_leaf.jpg"
    label_pred = predict_image(image_path)
    print("Label prédit :", label_pred)

    recommendation = generate_recommendation(label_pred)
    print("\n--- Recommandation Agronomique ---")
    print(recommendation)
