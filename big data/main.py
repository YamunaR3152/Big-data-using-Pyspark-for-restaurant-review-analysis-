# Importing necessary libraries
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, length, when, sum as _sum
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Initialize Spark session
spark = SparkSession.builder \
    .appName("Yelp Reviews Analysis") \
    .getOrCreate()

# Load dataset
data = spark.read.csv("/home/yamuna/big data/yelp_reviews.csv", header=True, inferSchema=True)

# Display basic dataset information
print("Dataset Loaded Successfully!")
print("Shape of dataset:", (data.count(), len(data.columns)))
data.show(5)

# Display missing values
print("\nMissing values in each column:")
missing_counts = data.select([(_sum(col(column).isNull().cast("int")).alias(column)) for column in data.columns])
missing_counts.show()

# Basic Analysis: Review length
print("\nAdding a column for review length...")
data = data.withColumn('text length', length(col('text')))
data.select('text', 'text length').show(5)

# Grouping by stars and calculating mean values for numeric columns only
print("\nMean values grouped by stars:")
data.groupBy('stars').mean().show()

# Distribution of review lengths by stars
print("\nPlotting text length distributions...")
# Convert to Pandas for plotting
data_pd = data.toPandas()
g = sns.FacetGrid(data_pd, col='stars', col_wrap=3)

# Map the histogram and add grid lines
g.map(plt.hist, 'text length', bins=20)
g.map(plt.grid, axis='y')

# Set axis labels
g.set_axis_labels("Text Length", "Frequency")

# Save the plot to a file instead of showing it
plt.savefig('text_length_distribution.png')  # Save to file
plt.close()  # Close the figure

# Positive vs Negative review analysis
print("\nSeparating positive and negative reviews...")
data = data.withColumn('label', when(col('stars') > 3, 1).otherwise(0))
data.select('stars', 'label').show(5)

# WordCloud for Positive Reviews
print("\nGenerating WordCloud for Positive Reviews...")
positive_text = " ".join(review for review in data.filter(col('label') == 1).select('text').rdd.flatMap(lambda x: x).collect())
wordcloud_positive = WordCloud(background_color='white').generate(positive_text)

# Save the positive word cloud to a file
plt.imshow(wordcloud_positive, interpolation='bilinear')
plt.axis('off')
plt.title('WordCloud for Positive Reviews')
plt.savefig('positive_reviews_wordcloud.png')  # Save to file
plt.close()  # Close the figure

# WordCloud for Negative Reviews
print("\nGenerating WordCloud for Negative Reviews...")
negative_text = " ".join(review for review in data.filter(col('label') == 0).select('text').rdd.flatMap(lambda x: x).collect())
wordcloud_negative = WordCloud(background_color='black').generate(negative_text)

# Save the negative word cloud to a file
plt.imshow(wordcloud_negative, interpolation='bilinear')
plt.axis('off')
plt.title('WordCloud for Negative Reviews')
plt.savefig('negative_reviews_wordcloud.png')  # Save to file
plt.close()  # Close the figure

print("\nAnalysis Completed Successfully!")

# Stop the Spark session
spark.stop()