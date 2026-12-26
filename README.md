GAME REVIEWS ANALYSIS PROJECT:

> Python-based Google Play review analysis project

## 🛠️ Technologies:
- Python (Data collection and analysis)
- Pandas (Data processing)
- Scikit-learn (Sentiment models)
- Google Play Scraper (Review crawling)
- Matplotlib (Data visualization)
- CSV (Simple Dataset storage)
- GitHub (Project hosting)

## ▶️ How to Run:
```
pip install -r requirements.txt
python crawler.py
python topic_analyzer.py
python analysis.py
python model.py
```
Datasets are already in the repo, so crawler.py can be skipped.

## 📊 Key Analysis Process:
1 - Review Crawling 5 popular Supercell games:
100 top-liked reviews of each 2024, 2025, 2026

2 - Topic Classification:
classifying each review into 9 main gaming topics + others

3 - Rating Analysis:
ratings of 1-5, rating growth/decline

4 - Data Visualization:
generating analytical charts for each game and each year

5 - Sentiment Analysis:
1-2 stars = negative, 4-5 stars = positive, 3 stars left out.
Compared Logistic Regression, Naive Bayes and Linear SVM (TF-IDF).
Best F1-score: tuned Logistic Regression, 0.82 (accuracy 0.84)

![Model comparison](charts/model_comparison.png)

## 🔮 Future Improvements:
- More games and review sources
- Advanced NLP topic detection
