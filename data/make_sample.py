"""Create the made-up sample syllabus PDF."""
from pathlib import Path

import pymupdf

PAGES = [
"""SAMPLE SYLLABUS (fictional, for testing)
B.E. Artificial Intelligence and Machine Learning, Semester 5
Course Code: SAM501    Course: Machine Learning    Credits: 4
Hours per week: 3 lecture, 0 tutorial, 2 practical

Course Objectives
1. Understand supervised and unsupervised learning.
2. Build and evaluate models on real datasets.

Unit 1: Introduction. Types of learning, bias and variance, train-test split, cross validation.
Unit 2: Regression. Linear regression, logistic regression, gradient descent, regularization.
Unit 3: Classification. Decision trees, random forest, support vector machines, naive Bayes.
Unit 4: Clustering. K-means, hierarchical clustering, DBSCAN, principal component analysis.
Unit 5: Neural Networks. Perceptron, backpropagation, activation functions.""",
"""Course Code: SAM502    Course: Database Management Systems    Credits: 3
Hours per week: 3 lecture

Unit 1: Data models, entity relationship diagrams, relational model.
Unit 2: SQL queries, joins, views, triggers.
Unit 3: Normalization from first normal form to Boyce-Codd normal form.
Unit 4: Transactions, ACID properties, concurrency control, locking.
Unit 5: Indexing, B+ trees, hashing, query optimization.

Textbooks
A department-prepared course reader on database systems.""",
"""Assessment Scheme (applies to SAM501 and SAM502)
Internal assessment carries 40 marks and the end semester examination carries 60 marks.
Internal marks are split into two tests of 15 marks each and one assignment of 10 marks.
A minimum of 75 percent attendance is required to write the end semester examination.
A student must score at least 50 marks in total to pass a course.

Machine Learning Laboratory
1. Linear regression on a housing dataset.
2. Decision tree classifier on the Iris dataset.
3. K-means clustering on customer data.""",
]

doc = pymupdf.open()
for text in PAGES:
    page = doc.new_page()
    left = page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    assert left >= 0, "Text does not fit on the page"
out = Path(__file__).parent / "sample_syllabus.pdf"
doc.save(out)
print("Wrote", out)
