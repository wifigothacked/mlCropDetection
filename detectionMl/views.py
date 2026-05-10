from django.shortcuts import render
from django.http import HttpResponse
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet import preprocess_input
from tensorflow.keras.preprocessing import image
import numpy as np

import random
# Create your views here.
PLANT_DISEASE_DATA = {
    0: {
        "crop": "Apple",
        "condition": "Apple scab",
        "solution": "Apply sulfur or copper-based fungicides in early spring. Prune trees to improve air circulation and rake up fallen leaves to prevent the fungus from overwintering and reinfecting the tree next season."
    },
    1: {
        "crop": "Apple",
        "condition": "Black rot",
        "solution": "Prune out dead wood and cankers during dormancy. Apply fungicides like Captan or Myclobutanil from silver tip through harvest. Ensure all mummified fruit is removed from the tree and the ground."
    },
    2: {
        "crop": "Apple",
        "condition": "Cedar apple rust",
        "solution": "Remove nearby Junipers if possible. Treat with preventative fungicides containing Myclobutanil or Mancozeb during the spring when orange galls on Junipers are wet and active."
    },
    3: {
        "crop": "Apple",
        "condition": "Healthy",
        "solution": "No treatment required. Maintain consistent watering at the base, provide balanced fertilization, and monitor regularly for pests. Proper pruning will ensure sunlight reaches the inner branches."
    },
    4: {
        "crop": "Blueberry",
        "condition": "Healthy",
        "solution": "No treatment required. Blueberries thrive in acidic soil (pH 4.5–5.5). Maintain a thick layer of organic mulch to conserve moisture and protect the shallow root systems from heat."
    },
    5: {
        "crop": "Cherry",
        "condition": "Powdery mildew",
        "solution": "Apply neem oil or potassium bicarbonate at the first sign of white spots. Improve air circulation through pruning and avoid nitrogen-heavy fertilizers, which promote succulent new growth."
    },
    6: {
        "crop": "Cherry",
        "condition": "Healthy",
        "solution": "No treatment required. Ensure the tree is planted in well-draining soil to prevent root rot. Provide adequate water during dry spells and prune annually to maintain a strong structure."
    },
    7: {
        "crop": "Corn (Maize)",
        "condition": "Cercospora leaf spot / Gray leaf spot",
        "solution": "Rotate crops annually and use resistant hybrids. Manage debris through tilling. Apply foliar fungicides like strobilurins if symptoms appear early in the season to protect the grain-filling process."
    },
    8: {
        "crop": "Corn (Maize)",
        "condition": "Common rust",
        "solution": "Use rust-resistant corn varieties. If infection is severe on high-value crops, apply fungicides early. Generally, rust doesn't require chemical treatment unless it appears before the silking stage."
    },
    9: {
        "crop": "Corn (Maize)",
        "condition": "Northern Leaf Blight",
        "solution": "Use resistant hybrids and practice crop rotation with non-grass species. Manage residue through deep plowing. Apply fungicides if lesions appear on the ear leaf before the tasseling stage."
    },
    10: {
        "crop": "Corn (Maize)",
        "condition": "Healthy",
        "solution": "No treatment required. Monitor for soil nutrient deficiencies and ensure proper drainage. Consistent moisture during silking and pollination stages is critical for achieving a maximum grain yield."
    },
    11: {
        "crop": "Grape",
        "condition": "Black rot",
        "solution": "Remove all mummified fruit and infected canes. Apply fungicides containing Mancozeb or Myclobutanil beginning at bud break. Keep vines well-spaced to ensure maximum sunlight and rapid leaf drying."
    },
    12: {
        "crop": "Grape",
        "condition": "Esca (Black Measles)",
        "solution": "No cure exists; manage by pruning infected wood back to healthy tissue and protecting pruning wounds with sealants. Maintain vine vigor through proper irrigation and balanced soil nutrition."
    },
    13: {
        "crop": "Grape",
        "condition": "Leaf blight (Isariopsis Leaf Spot)",
        "solution": "Apply copper-based fungicides after harvest to reduce inoculum. Prune vines to improve airflow and remove infected leaf litter from the vineyard floor to prevent re-infection next season."
    },
    14: {
        "crop": "Grape",
        "condition": "Healthy",
        "solution": "No treatment required. Prune annually during the dormant season to manage growth. Ensure vines receive full sun and are supported by a strong trellis system for optimal airflow."
    },
    15: {
        "crop": "Orange",
        "condition": "Haunglongbing (Citrus greening)",
        "solution": "There is no cure; control the Asian citrus psyllid vector using insecticides or neem oil. Remove and destroy infected trees immediately to prevent the disease from spreading to healthy trees."
    },
    16: {
        "crop": "Peach",
        "condition": "Bacterial spot",
        "solution": "Avoid high-nitrogen fertilizers that cause rapid growth. Apply copper-based sprays during the dormant season and early spring. Choose resistant varieties if planting in regions with high humidity."
    },
    17: {
        "crop": "Peach",
        "condition": "Healthy",
        "solution": "No treatment required. Thin the fruit in early summer to prevent branch breakage and improve size. Apply dormant oil in late winter to control overwintering pests like scale."
    },
    18: {
        "crop": "Pepper, Bell",
        "condition": "Bacterial spot",
        "solution": "Use pathogen-free seeds and rotate crops every three years. Apply copper-based bactericides early. Avoid working in the garden when plants are wet to prevent spreading bacteria between plants."
    },
    19: {
        "crop": "Pepper, Bell",
        "condition": "Healthy",
        "solution": "No treatment required. Peppers love heat and consistent moisture. Use mulch to regulate soil temperature and provide a balanced fertilizer once the first flowers appear for healthy fruit."
    },
    20: {
        "crop": "Potato",
        "condition": "Early blight",
        "solution": "Rotate crops and maintain plant vigor with nitrogen. Apply fungicides like Chlorothalonil or copper when spots appear. Avoid overhead irrigation to keep the foliage as dry as possible."
    },
    21: {
        "crop": "Potato",
        "condition": "Late blight",
        "solution": "Destroy volunteer potatoes and infected tubers. Use certified seeds. Apply preventative fungicides during cool, wet weather. Remove and bag infected plants immediately to prevent rapid, widespread garden loss."
    },
    22: {
        "crop": "Potato",
        "condition": "Healthy",
        "solution": "No treatment required. Hill the soil around the base of the plants to protect developing tubers from sunlight. Ensure consistent watering to prevent hollow heart or misshapen potatoes."
    },
    23: {
        "crop": "Raspberry",
        "condition": "Healthy",
        "solution": "No treatment required. Prune out old floricanes after they finish fruiting to make room for new growth. Ensure plants are spaced widely to allow for airflow and easy harvesting."
    },
    24: {
        "crop": "Soybean",
        "condition": "Healthy",
        "solution": "No treatment required. Practice crop rotation to maintain soil health. Monitor for pests like aphids during the growing season and ensure the soil has adequate phosphorus and potassium."
    },
    25: {
        "crop": "Squash",
        "condition": "Powdery mildew",
        "solution": "Mix 1 part milk with 9 parts water and spray on leaves, or use neem oil. Choose resistant varieties and ensure plants are in full sun with increased spacing."
    },
    26: {
        "crop": "Strawberry",
        "condition": "Leaf scorch",
        "solution": "Plant resistant varieties and remove old leaves in autumn. Avoid excess nitrogen in spring. Use drip irrigation instead of sprinklers to keep leaves dry and prevent fungal spread."
    },
    27: {
        "crop": "Strawberry",
        "condition": "Healthy",
        "solution": "No treatment required. Mulch with straw to keep fruit off the soil. Renovate strawberry beds after harvest by thinning old plants to allow younger runners to take over the bed."
    },
    28: {
        "crop": "Tomato",
        "condition": "Bacterial spot",
        "solution": "Use copper-based sprays every 7–10 days during wet weather. Remove lower leaves to prevent soil-borne bacteria splashing. Avoid handling plants when wet and rotate crops to new locations."
    },
    29: {
        "crop": "Tomato",
        "condition": "Early blight",
        "solution": "Remove infected lower leaves immediately. Apply mulch to prevent soil spores from splashing. Use fungicides containing Chlorothalonil or copper. Ensure 2–3 years of crop rotation between planting nightshades."
    },
    30: {
        "crop": "Tomato",
        "condition": "Late blight",
        "solution": "Apply copper fungicides preventatively in humid weather. If found, pull and destroy the entire plant immediately (do not compost). Monitor local blight alerts to know when to start protective spraying."
    },
    31: {
        "crop": "Tomato",
        "condition": "Leaf Mold",
        "solution": "Increase ventilation in greenhouses or space outdoor plants widely. Avoid overhead watering. Use preventative fungicides if humidity stays high. Prune internal sucker branches to improve airflow through the canopy."
    },
    32: {
        "crop": "Tomato",
        "condition": "Septoria leaf spot",
        "solution": "Remove infected leaves and keep foliage dry. Apply copper or sulfur fungicides. Mulching is essential to prevent spores in soil from splashing. Clean all garden tools and stakes regularly."
    },
    33: {
        "crop": "Tomato",
        "condition": "Spider mites (Two-spotted spider mite)",
        "solution": "Spray the undersides of leaves with a strong stream of water. Use insecticidal soap or neem oil for heavier infestations. Avoid dusty conditions and keep the plants well-hydrated."
    },
    34: {
        "crop": "Tomato",
        "condition": "Target Spot",
        "solution": "Apply protective fungicides like Chlorothalonil. Improve air circulation and reduce leaf wetness. Remove infected crop debris after harvest, as the fungus survives in the soil on old plant material."
    },
    35: {
        "crop": "Tomato",
        "condition": "Tomato Yellow Leaf Curl Virus",
        "solution": "Spread by whiteflies. Use reflective mulches to repel insects and cover young plants with fine mesh. Remove infected plants immediately. Control weeds that may host whitefly populations around the garden."
    },
    36: {
        "crop": "Tomato",
        "condition": "Tomato mosaic virus",
        "solution": "No cure exists. Remove and destroy infected plants. Avoid handling plants after using tobacco products, as the virus spreads via touch. Always disinfect gardening tools after use to prevent transmission."
    },
    37: {
        "crop": "Tomato",
        "condition": "Healthy",
        "solution": "No treatment required. Provide a sturdy cage or stake for support. Water deeply at the base once or twice a week, and apply balanced organic fertilizer to support fruit production."
    }
}


def ml(request):
    CROP_NAME=''
    CONDITION=''
    HEALTH_STATUS=''
    CONFIDENCE=''
    SOLUTION={}
    if request.method == 'POST' and request.FILES.get('image_file'):
        uploaded_file = request.FILES['image_file']
        
        # Save the file to the 'media' folder
        new_name = f'{random.randint(1000, 9999)}.jpeg'
        fs = FileSystemStorage()
        filename = fs.save(str(new_name), uploaded_file)
        file_url = fs.url(filename)

        CROP_NAME,CONDITION,HEALTH_STATUS,CONFIDENCE,SOLUTION=predict(file_url)

        if SOLUTION=={}:
            SOLUTION={"solution":"No Insights Founds."}

        return render(request, 'index.html', {
            'file_url': file_url,
            "cropName":CROP_NAME,'condition':CONDITION,'health_status':HEALTH_STATUS,"confidence":CONFIDENCE*100,"solution":SOLUTION
        })
        
        # Here is where you would pass 'file_url' to your ML model
        # prediction = model.predict(file_url)
    return render(request,"index.html",{"cropName":CROP_NAME,'condition':CONDITION,'health_status':HEALTH_STATUS,"confidence":CONFIDENCE*100,"solution":SOLUTION})
    
def predict(imageName):
    custom_dict = {"preprocess_input": preprocess_input}

    model = keras.models.load_model(
    "./models/MOBILENET_CROP_DISEASE.keras", 
    custom_objects=custom_dict,
    compile=False,
    safe_mode=False
    )

    print("Model loaded successfully!")

    img = image.load_img(f'./{imageName}', target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    class_names=['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']

    preds = model.predict(img_array)
    pred_idx = np.argmax(preds[0])
    pred_class = class_names[pred_idx]
    confidence = preds[0][pred_idx]

    if "healthy" in pred_class.lower():
        health_status = "HEALTHY ✅"
    else:
        health_status = "DISEASED ⚠️"

    # Optional: split crop and condition (if label like 'Apple___Black_rot')
    if "___" in pred_class:
        crop_name, condition = pred_class.split("___", 1)
    else:
        crop_name, condition = pred_class, "Unknown/Not formatted"
    
    print("\nPrediction Summary:")
    print(f"Crop        : {crop_name}")
    print(f"Condition   : {condition}")
    print(f"Status      : {health_status}")
    print(f"Confidence  : {confidence*100:.2f}%")

    solution=PLANT_DISEASE_DATA.get(pred_idx, "No data found")

    return crop_name,condition,health_status,confidence,solution
