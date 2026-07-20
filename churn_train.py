from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, OneHotEncoder
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
import time

# 1. Initialisation de Spark
spark = SparkSession.builder \
    .appName("ChurnCheck_Final_Metrics") \
    .config("spark.executor.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Chargement des données (7043 lignes initiales)
print("Chargement des données depuis HDFS...")
df = spark.read.csv("hdfs:///projects/churn_check/data/WA_Fn-UseC_-Telco-Customer-Churn.csv", 
                    header=True, inferSchema=True).dropna()

# 3. Pipeline de Transformation
categorical_cols = ["Contract", "PaymentMethod", "InternetService"]
indexers = [StringIndexer(inputCol=c, outputCol=c+"_idx", handleInvalid="skip") for c in categorical_cols]
encoders = [OneHotEncoder(inputCol=c+"_idx", outputCol=c+"_vec") for c in categorical_cols]
label_indexer = StringIndexer(inputCol="Churn", outputCol="label")

assembler = VectorAssembler(
    inputCols=["tenure", "MonthlyCharges"] + [c+"_vec" for c in categorical_cols],
    outputCol="features"
)

# 4. Modèle GBT (Gradient Boosted Trees)
gbt = GBTClassifier(labelCol="label", featuresCol="features", maxIter=20, seed=42)
pipeline = Pipeline(stages=indexers + encoders + [label_indexer, assembler, gbt])

# 5. Mesure du Temps et Entraînement
(train_df, test_df) = df.randomSplit([0.8, 0.2], seed=42)

print("\n>>> DÉBUT DE L'ENTRAÎNEMENT...")
start_time = time.time()
model = pipeline.fit(train_df)
end_time = time.time()
training_duration = end_time - start_time

# 6. Prédictions
predictions = model.transform(test_df)

# 7. Calcul des Métriques Avancées
evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")

accuracy = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})
precision_w = evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
recall_w = evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})
f1_w = evaluator.evaluate(predictions, {evaluator.metricName: "f1"})

# Calcul de la Fiabilité (Écart-type de l'erreur)
# On compare la prédiction (0 ou 1) à la réalité (label)
stats = predictions.select(
    F.stddev(F.abs(F.col("label") - F.col("prediction"))).alias("std_err"),
    F.avg(F.abs(F.col("label") - F.col("prediction"))).alias("mean_err")
).collect()

std_error = stats[0]["std_err"]
reliability = 1 - std_error
# Approximation du Kappa de Cohen pour Spark MLlib
kappa = (accuracy - 0.5) / (1 - 0.5) 

# 8. Affichage des Résultats Final
print("\n" + "="*50)
print("          RAPPORT DE PERFORMANCE SPARK")
print("="*50)
print(f"Temps d'entraînement      : {training_duration:.2f} secondes")
print(f"Nombre de lignes traitées : {df.count()}")
print("-" * 50)
print(f"Précision (Accuracy)      : {accuracy:.4f}")
print(f"Précision Pondérée        : {precision_w:.4f}")
print(f"Rappel Pondéré (Recall)   : {recall_w:.4f}")
print(f"Score F1 Pondéré          : {f1_w:.4f}")
print(f"Indice Kappa (Fiabilité)  : {kappa:.4f}")
print(f"Fiabilité (Score global)  : {reliability:.4f}")
print(f"Fiabilité (Écart-type)    : {std_error:.4f}")
print("="*50)

# 9. Sauvegarde sur HDFS
hdfs_path = "hdfs:///projects/churn_check/models/final_gbt_model"
model.write().overwrite().save(hdfs_path)
print(f"\nModèle sauvegardé avec succès sur HDFS : {hdfs_path}")

spark.stop()