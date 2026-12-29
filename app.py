
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="ChurnGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# Load saved model
model = pickle.load(open('churn_model.pkl', 'rb'))
sc = pickle.load(open('scaler.pkl', 'rb'))
columns = pickle.load(open('columns.pkl', 'rb'))

st.title("🛡️ ChurnGuard AI")
st.subheader("Customer Churn Prediction")

st.write(
    "Find out whether a customer is likely to stop "
    "using the company's telecom services."
)

st.info(
    "Churn means a customer leaving the company "
    "or discontinuing its services."
)

st.divider()

# Section 1: Customer Details
st.subheader("1. Customer Details")

c1, c2, c3 = st.columns(3)

with c1:
    gender = st.selectbox("Gender", ["Male", "Female"])

    senior = st.selectbox(
        "Senior Citizen", [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
        help="Is the customer classified as a senior citizen?"
    )

with c2:
    partner = st.selectbox(
        "Has a Partner", ["Yes", "No"],
        help="Does the customer have a spouse or partner?"
    )

    dependents = st.selectbox(
        "Has Dependents", ["Yes", "No"],
        help="Does anyone financially depend on the customer?"
    )

with c3:
    tenure = st.slider(
        "Customer Tenure (Months)", 0, 72, 12,
        help="Number of months the customer has been "
             "using the company's services."
    )

st.divider()

# Section 2: Phone and Internet Services
st.subheader("2. Phone and Internet Services")

c1, c2, c3 = st.columns(3)

with c1:
    phone = st.selectbox(
        "Phone Service", ["Yes", "No"],
        help="Does the customer use the company's phone service?"
    )

    multiple = st.selectbox(
        "Multiple Phone Lines",
        ["Yes", "No"] if phone == "Yes"
        else ["No phone service"],
        help="Does the customer have more than one phone line?"
    )

    internet = st.selectbox(
        "Internet Connection",
        ["DSL", "Fiber optic", "No"],
        help="DSL uses telephone lines, while fiber optic "
             "uses optical fiber cables."
    )

options = (
    ["No internet service"] if internet == "No"
    else ["Yes", "No"]
)

with c2:
    security = st.selectbox(
        "Online Security", options,
        help="Protection against online threats."
    )

    backup = st.selectbox(
        "Online Backup", options,
        help="Service for storing and backing up files online."
    )

    protection = st.selectbox(
        "Device Protection", options,
        help="Protection service for customer devices."
    )

with c3:
    tech = st.selectbox(
        "Technical Support", options,
        help="Access to assistance for technical problems."
    )

    tv = st.selectbox(
        "Streaming TV", options,
        help="Does the customer use online television services?"
    )

    movies = st.selectbox(
        "Streaming Movies", options,
        help="Does the customer use online movie services?"
    )

st.divider()

# Section 3: Billing Details
st.subheader("3. Billing and Payment Details")

c1, c2, c3 = st.columns(3)

with c1:
    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0,
        help="Amount charged to the customer each month."
    )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0,
        help="Total amount charged since the customer joined."
    )

with c2:
    contract = st.selectbox(
        "Contract Duration",
        ["Month-to-month", "One year", "Two year"],
        help="Duration of the customer's service agreement."
    )

    paperless = st.selectbox(
        "Paperless Billing", ["Yes", "No"],
        help="Does the customer receive digital bills "
             "instead of printed bills?"
    )

with c3:
    payment = st.selectbox(
        "Payment Method",
        [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check"
        ],
        help="How the customer pays their service bills."
    )

st.divider()

# Prediction
if st.button("Predict Customer Churn",
             type="primary", use_container_width=True):

    if tenure == 0 and total != 0:
        st.warning(
            "For a new customer with zero tenure, "
            "total charges should be zero."
        )
        st.stop()

    data = pd.DataFrame([{
        'gender': gender,
        'SeniorCitizen': senior,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'MonthlyCharges': monthly,
        'TotalCharges': total,
        'PhoneService': phone,
        'MultipleLines': multiple,
        'InternetService': internet,
        'OnlineSecurity': security,
        'OnlineBackup': backup,
        'DeviceProtection': protection,
        'TechSupport': tech,
        'StreamingTV': tv,
        'StreamingMovies': movies,
        'Contract': contract,
        'PaperlessBilling': paperless,
        'PaymentMethod': payment
    }])

    # Feature Engineering
    data['AverageCharges'] = total / max(tenure, 1)

    data['TenureGroup'] = pd.cut(
        data['tenure'],
        bins=[-1, 12, 24, 48, 72],
        labels=['New', 'Regular', 'Established', 'Loyal']
    )

    # Encoding
    data = pd.get_dummies(data, dtype=int)
    data = data.reindex(columns=columns, fill_value=0)

    # Feature Scaling
    cols = ['tenure', 'MonthlyCharges',
            'TotalCharges', 'AverageCharges']

    data[cols] = sc.transform(data[cols])

    # Model Prediction
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Customer is likely to leave the company.")
    else:
        st.success("Customer is likely to continue using the services.")

    st.metric("Churn Score", f"{probability * 100:.2f}%")

    st.progress(float(probability))

    st.caption(
        "A higher score indicates greater estimated churn risk. "
        "This is a machine learning estimate, not a guarantee."
    )

st.divider()
st.caption("ChurnGuard AI | Developed by Raghav Maheshwari")
