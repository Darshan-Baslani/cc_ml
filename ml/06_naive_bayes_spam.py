"""
Program 6: Implement Naive Bayes classifier on text data (e.g., spam detection).

This program demonstrates text classification using a Multinomial Naive Bayes classifier. It:
1. Defines a self-contained dataset of 30 realistic email messages labeled as Ham (0) or Spam (1).
2. Performs a train-test split.
3. Converts text data into numeric feature vectors using TfidfVectorizer.
4. Fits a Multinomial Naive Bayes classifier.
5. Evaluates model performance (accuracy, precision, recall, F1-score, confusion matrix).
6. Predicts the classification of new, unseen messages.
7. Visualizes the word frequencies for Spam vs. Ham.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn import metrics

def main():
    print("=" * 60)
    print(" PROGRAM 6: NAIVE BAYES SPAM DETECTION ".center(60, "="))
    print("=" * 60)

    # 1. Self-contained dataset of 15 Ham and 15 Spam messages
    raw_data = [
        # Ham (Legitimate: Label 0)
        ("Hey, are we still meeting for lunch today at 1 PM?", 0),
        ("Can you send me the slides for yesterday's project presentation?", 0),
        ("Please review the attached document and let me know your thoughts.", 0),
        ("Let's grab a coffee this afternoon if you have some free time.", 0),
        ("The team meeting is rescheduled to Thursday morning.", 0),
        ("Hi Mom, I will be home a bit late for dinner tonight.", 0),
        ("Don't forget to submit your weekly progress report by 5 PM.", 0),
        ("Could you help me debug this Python code when you get a chance?", 0),
        ("Thanks for the birthday wishes, I had a wonderful day!", 0),
        ("We need to confirm the venue bookings for the upcoming conference.", 0),
        ("Your appointment with Dr. Smith is confirmed for next Monday.", 0),
        ("Hi, I just finished reading the book you recommended. It was great!", 0),
        ("Let me know when the packages arrive at the front desk.", 0),
        ("Are you coming to the study group tonight? We are covering math.", 0),
        ("I'll call you back in a few minutes, currently in a meeting.", 0),
        
        # Spam (Unsolicited: Label 1)
        ("CONGRATULATIONS! You have won a free $1000 Walmart gift card! Claim now!", 1),
        ("URGENT! Your account has been suspended. Click here to verify your identity.", 1),
        ("Get cheap medication online without a prescription. Fast shipping worldwide!", 1),
        ("Double your income in just 1 week! Guaranteed return on investment. Sign up now!", 1),
        ("WINNER! You are selected for a free cruise to the Bahamas. Call now!", 1),
        ("Earn $500 a day working from home using this simple trick. Click link!", 1),
        ("Hot girls in your area are waiting for you. Meet them tonight!", 1),
        ("Free trial of our new weight loss pills! Order now while stock lasts.", 1),
        ("Congratulations! You're chosen for a cash prize. Claim code: 83920.", 1),
        ("Exclusive offer: Save 80% on Rolex watches and luxury handbags!", 1),
        ("Invest in Bitcoin today and make millions overnight! 100% risk free.", 1),
        ("Enlarge your size with our natural herbal supplement. Buy now!", 1),
        ("Dear winner, your email address won $500,000 in our international lottery.", 1),
        ("Cheap loans available with no credit check! Apply in under 2 minutes.", 1),
        ("Action required: Claim your outstanding tax refund of $450 immediately.", 1),
    ]

    # Convert to DataFrame
    df = pd.DataFrame(raw_data, columns=['message', 'label'])
    
    print(f"\n[INFO] Dataset Summary:")
    print(f"  - Total messages: {len(df)}")
    print(df['label'].value_counts().rename(index={0: 'Ham (0)', 1: 'Spam (1)'}))
    
    # 2. Train-test split (70% train, 30% test)
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'], df['label'], test_size=0.3, random_state=42, stratify=df['label']
    )
    
    print(f"\n[INFO] Split dataset into:")
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Testing samples: {len(X_test)}")
    
    # 3. Vectorize text data using TF-IDF (Term Frequency-Inverse Document Frequency)
    # Stop words are removed to eliminate common English filler words
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"\n[INFO] Vectorization Complete:")
    print(f"  - Number of unique terms/features: {X_train_vec.shape[1]}")
    
    # 4. Train the Naive Bayes Classifier (MultinomialNB)
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # 5. Evaluate on test set
    y_pred = model.predict(X_test_vec)
    
    accuracy = metrics.accuracy_score(y_test, y_pred)
    precision = metrics.precision_score(y_test, y_pred)
    recall = metrics.recall_score(y_test, y_pred)
    f1 = metrics.f1_score(y_test, y_pred)
    conf_matrix = metrics.confusion_matrix(y_test, y_pred)
    
    print("\n[INFO] Model Evaluation on Test Set:")
    print(f"  - Accuracy: {accuracy:.4f}")
    print(f"  - Precision: {precision:.4f}")
    print(f"  - Recall (Sensitivity): {recall:.4f}")
    print(f"  - F1-Score: {f1:.4f}")
    print("\n[INFO] Confusion Matrix:")
    print(conf_matrix)
    print("\n[INFO] Classification Report:")
    print(metrics.classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
    
    # 6. Test on new custom messages
    print("\n[INFO] Testing model on custom unseen messages:")
    new_messages = [
        "Hey buddy, let's catch up and talk about coding tonight.",
        "URGENT: Click here to claim your free cash prize before it expires!",
        "Can you send me the project report by tomorrow morning?",
        "Earn passive income from home with guaranteed returns. Register now!"
    ]
    new_vec = vectorizer.transform(new_messages)
    predictions = model.predict(new_vec)
    pred_probabilities = model.predict_proba(new_vec)
    
    for msg, pred, prob in zip(new_messages, predictions, pred_probabilities):
        label = "SPAM" if pred == 1 else "HAM"
        confidence = prob[pred] * 100
        print(f"  - Prediction: {label:<5} (Conf: {confidence:5.1f}%) | Message: \"{msg}\"")

    # 7. Visualization: Word Frequency Analysis in Spam vs Ham
    print("\n[INFO] Generating plots...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '06_naive_bayes.png')
    
    # Extract feature words and log probabilities
    feature_names = np.array(vectorizer.get_feature_names_out())
    # log prob differences to find most informative words
    # model.feature_log_prob_[1] is log-prob of words in Spam, model.feature_log_prob_[0] in Ham
    spam_log_prob = model.feature_log_prob_[1]
    ham_log_prob = model.feature_log_prob_[0]
    
    # Sort and pick top 10 words for Spam and Ham
    top_spam_indices = np.argsort(spam_log_prob)[-10:]
    top_ham_indices = np.argsort(ham_log_prob)[-10:]
    
    top_spam_words = feature_names[top_spam_indices]
    top_spam_probs = np.exp(spam_log_prob[top_spam_indices])
    
    top_ham_words = feature_names[top_ham_indices]
    top_ham_probs = np.exp(ham_log_prob[top_ham_indices])
    
    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Ham subplot
    sns.barplot(x=top_ham_probs, y=top_ham_words, ax=axes[0], palette="Blues_d")
    axes[0].set_title("Top 10 Most Predictive Words for HAM (Legitimate)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Term Probability")
    
    # Spam subplot
    sns.barplot(x=top_spam_probs, y=top_spam_words, ax=axes[1], palette="Reds_d")
    axes[1].set_title("Top 10 Most Predictive Words for SPAM", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Term Probability")
    
    plt.suptitle("Naive Bayes Feature Importance Analysis", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] Naive Bayes complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
