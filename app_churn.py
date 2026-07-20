import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col
import pandas as pd
import joblib
import time

# Configuration de la page
st.set_page_config(page_title="ChurnCheck Predictor", page_icon="📊", layout="wide")

# --- CHARGEMENT DES RESSOURCES ---

@st.cache_resource
def get_spark():
    # Utilisation de la version spécifiée dans vos instructions
    return SparkSession.builder \
        .appName("ChurnApp") \
        .getOrCreate()

@st.cache_resource
def load_spark_model():
    # Chemin vers votre modèle sur HDFS
    model_path = "hdfs:///projects/churn_check/models/final_gbt_model"
    return PipelineModel.load(model_path)

@st.cache_resource
def load_local_model():
    # Chargement du modèle Scikit-Learn sauvegardé précédemment
    return joblib.load("model_churn_simple.joblib")

# Initialisation des moteurs
spark = get_spark()
model_spark = load_spark_model()
model_local = load_local_model()

# --- INTERFACE ---

st.title("🚀 ChurnCheck : Prédicteur de Résiliation")
st.markdown("Comparez les prédictions entre l'architecture **Big Data (Spark)** et le modèle **Local (Scikit-Learn)**.")

# Choix du modèle dans l'interface principale
moteur = st.radio("Sélectionnez le moteur d'exécution :", 
                  ("Moteur Local (Scikit-Learn)", "Moteur Distribué (Apache Spark)"))

# Formulaire de saisie
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        tenure = st.number_input("Ancienneté (mois)", min_value=0, max_value=100, value=12)
        monthly_charges = st.number_input("Charges Mensuelles ($)", min_value=0.0, value=50.0)
        contract = st.selectbox("Type de Contrat", ["Month-to-month", "One year", "Two year"])
        
    with col2:
        internet = st.selectbox("Service Internet", ["DSL", "Fiber optic", "No"])
        # Attention : Assurez-vous que ces noms correspondent EXACTEMENT à ceux du CSV utilisé pour l'entraînement
        payment = st.selectbox("Mode de Paiement", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
    
    submit = st.form_submit_button("Lancer la prédiction")

if submit:
    start_time = time.time() # Début du chrono
    
    # --- LOGIQUE DE PRÉDICTION ---
    
    if moteur == "Moteur Local (Scikit-Learn)":
        # Préparation des données pour Pandas
        input_dict = {
            "tenure": [float(tenure)],
            "MonthlyCharges": [float(monthly_charges)],
            "Contract": [contract],
            "InternetService": [internet],
            "PaymentMethod": [payment]
        }
        df_local = pd.DataFrame(input_dict)
        
        # Prédiction
        pred_val = model_local.predict(df_local)[0]
        prob_val = model_local.predict_proba(df_local)[0][1]
        exec_time = time.time() - start_time
        
    else:
        # Préparation des données pour Spark
        data = [(float(tenure), float(monthly_charges), contract, internet, payment)]
        columns = ["tenure", "MonthlyCharges", "Contract", "InternetService", "PaymentMethod"]
        input_spark_df = spark.createDataFrame(data, columns)
        
        # Sécurisation des types pour Spark ML
        input_spark_df = input_spark_df.withColumn("tenure", col("tenure").cast("double")) \
                                       .withColumn("MonthlyCharges", col("MonthlyCharges").cast("double"))
        
        # Prédiction
        prediction_spark = model_spark.transform(input_spark_df)
        res_spark = prediction_spark.select("prediction", "probability").collect()
        
        if len(res_spark) > 0:
            pred_val = int(res_spark[0].prediction)
            prob_val = res_spark[0].probability[1]
            exec_time = time.time() - start_time
        else:
            st.error("Erreur : Spark n'a retourné aucun résultat.")
            st.stop()

    # --- AFFICHAGE DES RÉSULTATS ---
    st.divider()
    c1, c2, c3 = st.columns(3)
    
    with c1:
        if pred_val == 1:
            st.error("⚠️ RÉSULTAT : CHURN")
        else:
            st.success("✅ RÉSULTAT : FIDÈLE")
            
    with c2:
        st.metric("Confiance", f"{prob_val:.2%}")
        
    with c3:
        st.metric("Temps d'exécution", f"{exec_time:.4f} s")
        if exec_time < 0.1:
            st.caption("⚡ Vitesse locale (Scikit-Learn)")
        else:
            st.caption("🌐 Latence Cluster (Spark/HDFS)")

    st.info(f"Moteur utilisé : **{moteur}**")