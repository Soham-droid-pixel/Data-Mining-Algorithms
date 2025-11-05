import math
from collections import defaultdict

class CategoricalNaiveBayes:
    def __init__(self, laplace_smoothing=1):
        self.k = laplace_smoothing
        self.class_priors = defaultdict(float)
        self.conditional_probs = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.classes = set()
        self.feature_values = defaultdict(set)
        self.class_counts = defaultdict(int)

    def fit(self, X_train, y_train):
        num_samples = len(y_train)
        num_features = len(X_train[0])
        
        for features in X_train:
            for i in range(num_features):
                self.feature_values[i].add(features[i])
        
        for c in y_train:
            self.class_counts[c] += 1
            self.classes.add(c)
            
        for c, count in self.class_counts.items():
            self.class_priors[c] = count / num_samples
            
        for c in self.classes:
            for i in range(num_features):
                for v in self.feature_values[i]:
                    self.conditional_probs[c][i][v] = self.k
        
        for i in range(num_samples):
            features = X_train[i]
            c = y_train[i]
            for feature_index, feature_value in enumerate(features):
                self.conditional_probs[c][feature_index][feature_value] += 1
        
        for c in self.classes:
            for i in range(num_features):
                total_class_count = self.class_counts[c]
                num_unique_values = len(self.feature_values[i])
                denominator = total_class_count + (self.k * num_unique_values)
                
                for v, count in self.conditional_probs[c][i].items():
                    self.conditional_probs[c][i][v] = count / denominator

    def predict(self, X_test):
        predictions = []
        for features in X_test:
            posteriors = {}
            for c in self.classes:
                class_prob = math.log(self.class_priors[c])
                
                for i, feature_value in enumerate(features):
                    
                    if feature_value not in self.conditional_probs[c][i]:
                        total_class_count = self.class_counts[c]
                        num_unique_values = len(self.feature_values[i])
                        denominator = total_class_count + (self.k * num_unique_values)
                        prob = self.k / denominator
                    else:
                        prob = self.conditional_probs[c][i][feature_value]
                    
                    class_prob += math.log(prob)
                
                posteriors[c] = class_prob
            
            best_class = max(posteriors, key=posteriors.get)
            predictions.append(best_class)
            
        return predictions

if __name__ == "__main__":
    X_train = [
        ['Sunny', 'Hot', 'High'],
        ['Sunny', 'Hot', 'High'],
        ['Overcast', 'Hot', 'High'],
        ['Rainy', 'Mild', 'High'],
        ['Rainy', 'Cool', 'Normal'],
        ['Rainy', 'Cool', 'Normal'],
        ['Overcast', 'Cool', 'Normal'],
        ['Sunny', 'Mild', 'High'],
        ['Sunny', 'Cool', 'Normal'],
        ['Rainy', 'Mild', 'Normal'],
        ['Sunny', 'Mild', 'Normal'],
        ['Overcast', 'Mild', 'High'],
        ['Overcast', 'Hot', 'Normal'],
        ['RainY', 'Mild', 'High']
    ]
    y_train = [
        'No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No'
    ]

    nb = CategoricalNaiveBayes(laplace_smoothing=1)
    nb.fit(X_train, y_train)

    X_test = [
        ['Sunny', 'Cool', 'High'],
        ['Rainy', 'Mild', 'Normal']
    ]

    predictions = nb.predict(X_test)
    
    print("--- Naive Bayes Classifier Results ---")
    print(f"\nTraining data: {len(X_train)} samples")
    print(f"Test data: {X_test}")
    print(f"\nPredictions: {predictions}")