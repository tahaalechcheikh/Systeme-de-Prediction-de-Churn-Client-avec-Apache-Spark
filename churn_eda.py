from ydata_profiling import ProfileReport
import pandas as pd

# Chargement des données
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Création du rapport en désactivant WordCloud pour éviter le crash
profile = ProfileReport(
    df, 
    title="Churn Data Profiling Report",
    explorative=True,
    plot={"word_cloud": {"enable": False}} # <--- AJOUTEZ CETTE LIGNE
)

profile.to_file("churn_data_profile_report.html")
print("Rapport généré avec succès !")