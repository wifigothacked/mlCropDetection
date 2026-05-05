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

def ml(request):
    CROP_NAME=''
    CONDITION=''
    HEALTH_STATUS=''
    CONFIDENCE=''
    if request.method == 'POST' and request.FILES.get('image_file'):
        uploaded_file = request.FILES['image_file']
        
        # Save the file to the 'media' folder
        new_name = f'{random.randint(1000, 9999)}.jpeg'
        fs = FileSystemStorage()
        filename = fs.save(str(new_name), uploaded_file)
        file_url = fs.url(filename)

        CROP_NAME,CONDITION,HEALTH_STATUS,CONFIDENCE=predict(file_url)

        return render(request, 'index.html', {
            'file_url': file_url,
            "cropName":CROP_NAME,'condition':CONDITION,'health_status':HEALTH_STATUS,"confidence":CONFIDENCE*100
        })
        
        # Here is where you would pass 'file_url' to your ML model
        # prediction = model.predict(file_url)
    return render(request,"index.html",{"cropName":CROP_NAME,'condition':CONDITION,'health_status':HEALTH_STATUS,"confidence":CONFIDENCE*100})
    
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

    return crop_name,condition,health_status,confidence
