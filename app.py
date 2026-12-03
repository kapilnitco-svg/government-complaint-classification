
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# -------------------------------------------------
# DEMONSTRATION DATA
# Replace this with a properly collected dataset
# before using this system in real-world situations.
# -------------------------------------------------

complaints = [
    "There is no water supply in our area",
    "Water pipeline is leaking",
    "Drinking water is dirty",
    "Our street has no water for three days",
    "Water tank is overflowing",

    "There are many potholes on the road",
    "The road is damaged and needs repair",
    "Street road is full of cracks",
    "Road construction is incomplete",
    "There is a large hole on the road",

    "There is no electricity in our house",
    "Power supply is interrupted",
    "Electricity poles are damaged",
    "Frequent power cuts in our area",
    "Street lights are not working",

    "Garbage is not collected",
    "Waste is dumped on the street",
    "Drainage is overflowing",
    "The area is very dirty",
    "Sewage water is flowing on the road",
]

departments = [
    "Water Department",
    "Water Department",
    "Water Department",
    "Water Department",
    "Water Department",

    "Roads and Infrastructure Department",
    "Roads and Infrastructure Department",
    "Roads and Infrastructure Department",
    "Roads and Infrastructure Department",
    "Roads and Infrastructure Department",

    "Electricity Department",
    "Electricity Department",
    "Electricity Department",
    "Electricity Department",
    "Electricity Department",

    "Sanitation Department",
    "Sanitation Department",
    "Sanitation Department",
    "Sanitation Department",
    "Sanitation Department",
]

# Build the NLP classification pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(complaints, departments)

# -------------------------------------------------
# STREAMLIT USER INTERFACE
# -------------------------------------------------

st.set_page_config(
    page_title="Government Complaint Classifier",
    page_icon="🏛️",
    layout="centered"
)

st.title("🏛️ Government Complaint Classification")
st.write(
    "Enter a citizen complaint to predict the "
    "responsible government department."
)

st.info(
    "This is an educational prototype trained on "
    "20 illustrative examples, not an operational "
    "government complaint system."
)

complaint = st.text_area(
    "Enter your complaint",
    placeholder="Example: There is no water supply in my area..."
)

if st.button("Classify Complaint"):
    if complaint.strip():
        prediction = model.predict([complaint])[0]
        probabilities = model.predict_proba([complaint])[0]
        confidence = max(probabilities) * 100

        st.success("Classification completed!")

        st.subheader("Predicted Department")
        st.write(f"🏢 {prediction}")

        st.metric(
            "Model confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "Confidence is the model's predicted probability, "
            "not verified classification accuracy."
        )
    else:
        st.warning("Please enter a complaint first.")

st.divider()
st.caption("Developed by Sai Raghava Kapil Nandagiri")
