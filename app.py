import streamlit as st
from PIL import Image
from transformers import pipeline

st.set_page_config(
    page_title="Protein Scanner AI",
    page_icon="🥗",
    layout="wide"
)

# Approximate nutrition values per 100 grams:
# (protein_g, calories_kcal, carbohydrates_g, fat_g)
NUTRITION = {
    "chicken": (27, 165, 0, 3.6),
    "egg": (13, 155, 1.1, 11),
    "rice": (2.7, 130, 28, 0.3),
    "dal": (7, 116, 20, 0.4),
    "lentil": (9, 116, 20, 0.4),
    "paneer": (18, 265, 3.5, 20),
    "milk": (3.4, 61, 4.8, 3.3),
    "curd": (3.5, 61, 4.7, 3.3),
    "yogurt": (3.5, 61, 4.7, 3.3),
    "chapati": (8, 297, 46, 7),
    "roti": (8, 297, 46, 7),
    "bread": (9, 265, 49, 3.2),
    "banana": (1.1, 89, 23, 0.3),
    "apple": (0.3, 52, 14, 0.2),
    "potato": (2, 87, 20, 0.1),
    "broccoli": (2.8, 34, 7, 0.4),
    "almond": (21, 579, 22, 50),
    "peanut": (26, 567, 16, 49),
    "tofu": (17, 144, 3, 9),
    "fish": (20, 130, 0, 3),
    "salad": (1.5, 35, 7, 0.3),
    "pizza": (11, 266, 33, 10),
    "burger": (17, 295, 30, 14),
    "pasta": (5, 131, 25, 1.1),
    "oatmeal": (2.5, 68, 12, 1.4),
}

@st.cache_resource
def load_model():
    # The model downloads the first time it is used.
    return pipeline(
        "image-classification",
        model="nateraw/food",
        device=-1
    )

st.title("🥗 Protein Scanner AI")
st.write("Upload or take a photo of food to estimate its nutritional value.")

st.info(
    "The AI suggests a food category. For a mixed plate, select each food "
    "separately and calculate its nutrition individually."
)

uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"]
)
camera_file = st.camera_input("Or take a food photo")
food_image = camera_file if camera_file is not None else uploaded_file

if food_image is not None:
    image = Image.open(food_image).convert("RGB")
    st.image(image, caption="Selected food", use_container_width=True)

    if st.button("🔍 Scan Food", type="primary"):
        with st.spinner("Loading AI model and identifying food..."):
            try:
                model = load_model()
                predictions = model(image, top_k=5)
                st.session_state["predictions"] = predictions
            except Exception as error:
                st.error(f"Could not run the AI model: {error}")

if "predictions" in st.session_state:
    st.subheader("AI food predictions")
    predictions = st.session_state["predictions"]

    labels = [
        item["label"].replace("_", " ").lower()
        for item in predictions
    ]
    selected_label = st.selectbox("Choose the best match", labels)

    matching_key = next(
        (key for key in NUTRITION if key in selected_label),
        None
    )

    if matching_key is None:
        st.warning(
            "This prediction is not in the built-in nutrition list. "
            "Choose a supported food manually."
        )
        food_key = st.selectbox("Choose food", list(NUTRITION.keys()))
    else:
        food_key = matching_key
        st.caption(f"Using nutrition data for: {food_key.title()}")

    quantity = st.number_input(
        "Estimated quantity (grams)",
        min_value=1,
        max_value=2000,
        value=100,
        step=10
    )

    protein, calories, carbs, fat = NUTRITION[food_key]
    factor = quantity / 100

    st.divider()
    st.subheader("Estimated nutrition report")

    col1, col2 = st.columns(2)
    col1.metric("Protein", f"{protein * factor:.1f} g")
    col2.metric("Calories", f"{calories * factor:.1f} kcal")

    col3, col4 = st.columns(2)
    col3.metric("Carbohydrates", f"{carbs * factor:.1f} g")
    col4.metric("Fat", f"{fat * factor:.1f} g")

    st.caption(
        "Values are approximate. The app does not measure portion size "
        "from the image. AI classification may be incorrect, so verify "
        "the selected food and enter a realistic portion size."
    )
else:
    st.caption("Select an image and tap Scan Food to begin.")
